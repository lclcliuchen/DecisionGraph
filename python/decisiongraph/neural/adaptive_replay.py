"""Target-adaptive replay with balanced, importance-corrected minibatches."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch

from decisiongraph.formats import decode, encode, fields
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.records import write_document
from decisiongraph.values import FormatError, integer

from ._adaptive_sampling import (
    AdaptiveReplaySettings,
    ReplayCandidate,
    ReplayProposal,
    ReplaySamplingPlan,
    select_draws,
)
from .actor import NeuralActor
from .checkpoint import MAX_CHECKPOINT_STEPS, NeuralCheckpoint, _sha256, _valid_sha256
from .replay_buffer import ReplayBuffer, ReplaySnapshot
from .replay_training import _compile_snapshot
from .specification import TrainerSpec
from .training import MAX_TRAIN_CALL_STEPS, NeuralEvaluation, PolicyTrainer

__all__ = [
    "AdaptiveReplayCheckpoint",
    "AdaptiveReplaySettings",
    "AdaptiveReplayTrainer",
]

_SCHEMA = "decisiongraph.adaptive-replay-checkpoint.v2"
_MAX_BYTES = 16 * 1024 * 1024
_MAX_RECORDED_FEATURE_CELLS = 4_000_000


@dataclass(frozen=True, slots=True)
class AdaptiveReplayCheckpoint:
    buffer_fingerprint: str
    settings: AdaptiveReplaySettings
    neural_checkpoint: NeuralCheckpoint

    @classmethod
    def from_dict(cls, raw: object) -> AdaptiveReplayCheckpoint:
        value = fields(
            raw,
            "adaptive replay checkpoint",
            required={
                "schema",
                "buffer_sha256",
                "sampler",
                "checkpoint",
                "sha256",
            },
        )
        if value["schema"] != _SCHEMA:
            raise FormatError(f"adaptive replay checkpoint schema must be {_SCHEMA!r}")
        if value["sha256"] != _sha256({
            key: item for key, item in value.items() if key != "sha256"
        }):
            raise FormatError("adaptive replay checkpoint SHA-256 differs")
        fingerprint = value["buffer_sha256"]
        if not _valid_sha256(fingerprint):
            raise FormatError("invalid adaptive replay buffer fingerprint")
        return cls(
            fingerprint,
            AdaptiveReplaySettings.from_dict(value["sampler"]),
            NeuralCheckpoint.from_dict(value["checkpoint"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> AdaptiveReplayCheckpoint:
        with Path(path).open("rb") as handle:
            payload = handle.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise FormatError(
                f"{path}: adaptive replay checkpoint exceeds {_MAX_BYTES:,} bytes"
            )
        try:
            return cls.from_dict(decode(payload))
        except FormatError as error:
            raise FormatError(f"{path}: {error}") from error

    def to_dict(self) -> dict[str, object]:
        record = {
            "schema": _SCHEMA,
            "buffer_sha256": self.buffer_fingerprint,
            "sampler": self.settings.to_dict(),
            "checkpoint": self.neural_checkpoint.to_dict(),
        }
        return {**record, "sha256": _sha256(record)}

    def save(self, path: str | Path) -> None:
        record = self.to_dict()
        if len(encode(record)) + 1 > _MAX_BYTES:
            raise FormatError(
                f"adaptive replay checkpoint exceeds {_MAX_BYTES:,} bytes"
            )
        write_document(path, record)

    def actor(self) -> NeuralActor:
        return self.neural_checkpoint.actor()

    @property
    def completed_steps(self) -> int:
        return self.neural_checkpoint.completed_steps


def _settings(
    supplied: AdaptiveReplaySettings | None,
    checkpoint: AdaptiveReplayCheckpoint | None,
    fingerprint: str,
) -> AdaptiveReplaySettings:
    if checkpoint is None:
        return supplied or AdaptiveReplaySettings()
    if checkpoint.buffer_fingerprint != fingerprint:
        raise FormatError("adaptive replay checkpoint buffer fingerprint differs")
    if supplied is not None and supplied != checkpoint.settings:
        raise FormatError("adaptive replay checkpoint sampler settings differ")
    return checkpoint.settings


def _validate_training(
    spec: TrainerSpec,
    environments: Sequence[PolicyEnvironment],
    snapshot: ReplaySnapshot,
    settings: AdaptiveReplaySettings,
) -> dict[str, PolicyEnvironment]:
    if not snapshot.experiences:
        raise FormatError("adaptive replay training requires a nonempty buffer")
    if spec.entropy_weight:
        raise FormatError("adaptive replay training requires zero entropy weight")
    by_fingerprint = {item.fingerprint: item for item in environments}
    expected = {
        record.episode.environment_fingerprint for record in snapshot.experiences
    }
    if by_fingerprint.keys() != expected or len(by_fingerprint) != len(environments):
        raise FormatError("adaptive replay environments must uniquely match the buffer")
    term_count = max(item.horizon for item in environments) * sum(
        len(outcomes)
        for item in environments
        for state in item.states.values()
        for outcomes in state.actions.values()
    )
    if term_count > settings.max_priority_terms:
        raise FormatError(
            f"adaptive replay refresh needs {term_count:,} transition terms, "
            f"exceeding its {settings.max_priority_terms:,} term limit"
        )
    encoded_cells = spec.actor.input_width * sum(
        len(item.episode.steps) for item in snapshot.experiences
    )
    if encoded_cells > _MAX_RECORDED_FEATURE_CELLS:
        raise FormatError(
            f"adaptive replay exceeds {_MAX_RECORDED_FEATURE_CELLS:,} encoded trajectory cells"
        )
    return by_fingerprint


def _candidates(
    snapshot: ReplaySnapshot,
) -> tuple[tuple[str, tuple[ReplayCandidate, ...]], ...]:
    groups: dict[str, list[ReplayCandidate]] = defaultdict(list)
    for index, row in enumerate(snapshot.experiences):
        episode = row.episode
        groups[episode.environment_fingerprint].append(
            ReplayCandidate(index, episode.id, episode.seed, episode.discounted_return)
        )
    return tuple((key, tuple(value)) for key, value in sorted(groups.items()))


class AdaptiveReplayTrainer:
    """Recompute priorities from the current actor before each optimizer step."""

    def __init__(
        self,
        spec: TrainerSpec,
        environments: Sequence[PolicyEnvironment],
        buffer: ReplayBuffer,
        *,
        settings: AdaptiveReplaySettings | None = None,
        checkpoint: AdaptiveReplayCheckpoint | None = None,
    ):
        self.spec = TrainerSpec.from_dict(spec.to_dict())
        snapshot = buffer.snapshot()
        self.buffer_fingerprint = snapshot.fingerprint
        self.settings = _settings(settings, checkpoint, self.buffer_fingerprint)
        by_fingerprint = _validate_training(
            self.spec, environments, snapshot, self.settings
        )
        self._trainer = PolicyTrainer(
            self.spec,
            environments,
            checkpoint=checkpoint.neural_checkpoint if checkpoint is not None else None,
        )
        self._trials, _ = _compile_snapshot(self.spec, by_fingerprint, snapshot, 0.0)
        self._candidates = _candidates(snapshot)

    @property
    def actor(self) -> NeuralActor:
        return self._trainer.actor

    @property
    def completed_steps(self) -> int:
        return self._trainer.completed_steps

    def evaluate(self) -> NeuralEvaluation:
        """Measure the exact environment return of the current actor."""
        return self._trainer.evaluate()

    def checkpoint(self) -> AdaptiveReplayCheckpoint:
        return AdaptiveReplayCheckpoint(
            self.buffer_fingerprint, self.settings, self._trainer.checkpoint()
        )

    def sampling_plan(self) -> ReplaySamplingPlan:
        """Reconstruct the next batch and the coefficients of its objective."""
        evaluation = self.evaluate()
        returns = dict(
            zip(evaluation.environment_fingerprints, evaluation.returns, strict=True)
        )
        proposals = tuple(
            ReplayProposal.build(key, returns[key], candidates, self.settings)
            for key, candidates in self._candidates
        )
        step = self.completed_steps
        sampler = self.settings.fingerprint
        seed = hashlib.sha256(
            f"adaptive-replay:{self.spec.seed}:{step}:{self.buffer_fingerprint}:{sampler}".encode(
                "ascii"
            )
        ).digest()
        mode, samples = select_draws(
            proposals, self.spec.batch_size, step, Random(seed)
        )
        return ReplaySamplingPlan(
            step,
            evaluation.graph_fingerprint,
            self.buffer_fingerprint,
            sampler,
            mode,
            proposals,
            samples,
        )

    def _objective(self) -> torch.Tensor:
        plan = self.sampling_plan()
        return torch.stack([
            self._trials[draw.index].return_estimate(self.actor) * draw.objective_weight
            for draw in plan.draws
        ]).sum()

    def step(self) -> float:
        """Update Adam from the sampled, corrected pre-update objective."""
        return self._trainer._train_step(self._objective)

    def fit(self, steps: int) -> tuple[float, ...]:
        maximum = min(MAX_TRAIN_CALL_STEPS, MAX_CHECKPOINT_STEPS - self.completed_steps)
        count = integer(steps, "adaptive replay training steps", 1, maximum)
        return tuple(self.step() for _ in range(count))
