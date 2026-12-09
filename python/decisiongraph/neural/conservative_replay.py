"""Verified adaptive replay with training-only conservative updates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from decisiongraph.formats import decode, encode, fields
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.records import write_document
from decisiongraph.values import FormatError, integer

from ._adaptive_sampling import AdaptiveReplaySettings, ReplaySamplingPlan
from ._replay_guard import (
    ConservativeReplaySettings,
    GuardDecision,
    RejectedReplayStepError,
    ReplayGuard,
)
from .actor import NeuralActor
from .adaptive_replay import AdaptiveReplayCheckpoint, AdaptiveReplayTrainer
from .checkpoint import MAX_CHECKPOINT_STEPS, _sha256
from .replay_buffer import ReplayBuffer
from .specification import TrainerSpec
from .training import MAX_TRAIN_CALL_STEPS, NeuralEvaluation

__all__ = [
    "ConservativeReplayCheckpoint",
    "ConservativeReplaySettings",
    "ConservativeReplayTrainer",
]

_SCHEMA = "decisiongraph.conservative-replay-checkpoint.v2"
_MAX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ConservativeReplayCheckpoint:
    settings: ConservativeReplaySettings
    replay_checkpoint: AdaptiveReplayCheckpoint

    @classmethod
    def from_dict(cls, raw: object) -> ConservativeReplayCheckpoint:
        value = fields(
            raw,
            "conservative replay checkpoint",
            required={"schema", "guard", "replay", "sha256"},
        )
        if value["schema"] != _SCHEMA:
            raise FormatError(
                f"conservative replay checkpoint schema must be {_SCHEMA!r}"
            )
        if value["sha256"] != _sha256({
            key: item for key, item in value.items() if key != "sha256"
        }):
            raise FormatError("conservative replay checkpoint SHA-256 differs")
        return cls(
            ConservativeReplaySettings.from_dict(value["guard"]),
            AdaptiveReplayCheckpoint.from_dict(value["replay"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> ConservativeReplayCheckpoint:
        with Path(path).open("rb") as handle:
            payload = handle.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise FormatError(
                f"{path}: conservative replay checkpoint exceeds {_MAX_BYTES:,} bytes"
            )
        try:
            return cls.from_dict(decode(payload))
        except FormatError as error:
            raise FormatError(f"{path}: {error}") from error

    def to_dict(self) -> dict[str, object]:
        record = {
            "schema": _SCHEMA,
            "guard": self.settings.to_dict(),
            "replay": self.replay_checkpoint.to_dict(),
        }
        return {**record, "sha256": _sha256(record)}

    def save(self, path: str | Path) -> None:
        record = self.to_dict()
        if len(encode(record)) + 1 > _MAX_BYTES:
            raise FormatError(
                f"conservative replay checkpoint exceeds {_MAX_BYTES:,} bytes"
            )
        write_document(path, record)

    def actor(self) -> NeuralActor:
        return self.replay_checkpoint.actor()

    @property
    def completed_steps(self) -> int:
        return self.replay_checkpoint.completed_steps


@dataclass(frozen=True, slots=True)
class ConservativeReplayUpdate:
    completed_steps: int
    sampled_objective: float
    accepted: GuardDecision | None
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        record: dict[str, object] = {
            "completed_steps": self.completed_steps,
            "sampled_objective": self.sampled_objective,
            "status": "updated" if self.accepted is not None else "stalled",
        }
        if self.accepted is None:
            record["reason"] = self.reason
        else:
            record.update({
                "mode": self.accepted.mode,
                "step_scale": self.accepted.step_scale,
                "max_step_kl": self.accepted.step_kl,
                "max_anchor_kl": self.accepted.anchor_kl,
                "training_return_before": list(self.accepted.before),
                "training_return_after": list(self.accepted.after),
            })
        return record


class ConservativeReplayTrainer:
    """Preserve each training return while bounding the actor's policy drift."""

    def __init__(
        self,
        spec: TrainerSpec,
        environments: Sequence[PolicyEnvironment],
        buffer: ReplayBuffer,
        *,
        sampler: AdaptiveReplaySettings | None = None,
        settings: ConservativeReplaySettings | None = None,
        checkpoint: ConservativeReplayCheckpoint | None = None,
    ):
        if (
            checkpoint is not None
            and settings is not None
            and settings != checkpoint.settings
        ):
            raise FormatError("conservative replay checkpoint guard settings differ")
        self.settings = (
            checkpoint.settings
            if checkpoint is not None
            else settings or ConservativeReplaySettings()
        )
        self._replay = AdaptiveReplayTrainer(
            spec,
            environments,
            buffer,
            settings=sampler,
            checkpoint=checkpoint.replay_checkpoint if checkpoint is not None else None,
        )
        self._batch = self._replay._trainer._full_batch
        initial = NeuralActor(spec.actor, seed=spec.seed)
        with torch.no_grad():
            self._anchor = initial(self._batch.features).log_softmax(dim=1)

    @property
    def completed_steps(self) -> int:
        return self._replay.completed_steps

    @property
    def buffer_fingerprint(self) -> str:
        return self._replay.buffer_fingerprint

    @property
    def actor(self) -> NeuralActor:
        return self._replay.actor

    def evaluate(self) -> NeuralEvaluation:
        return self._replay.evaluate()

    def sampling_plan(self) -> ReplaySamplingPlan:
        return self._replay.sampling_plan()

    def checkpoint(self) -> ConservativeReplayCheckpoint:
        return ConservativeReplayCheckpoint(self.settings, self._replay.checkpoint())

    def step(self) -> ConservativeReplayUpdate:
        guard = ReplayGuard(self.actor, self._batch, self._anchor, self.settings)
        objective_value = 0.0

        def objective() -> torch.Tensor:
            nonlocal objective_value
            evaluated = self._replay._objective()
            objective_value = evaluated.item()
            return evaluated

        try:
            self._replay._trainer._train_step(objective, select_weights=guard.select)
        except RejectedReplayStepError as error:
            return ConservativeReplayUpdate(
                self.completed_steps, objective_value, None, str(error)
            )
        assert guard.decision is not None
        return ConservativeReplayUpdate(
            self.completed_steps, objective_value, guard.decision
        )

    def fit(self, steps: int) -> tuple[ConservativeReplayUpdate, ...]:
        maximum = min(MAX_TRAIN_CALL_STEPS, MAX_CHECKPOINT_STEPS - self.completed_steps)
        count = integer(steps, "conservative replay training steps", 1, maximum)
        updates = []
        for _ in range(count):
            result = self.step()
            updates.append(result)
            if result.accepted is None:
                break
        return tuple(updates)
