"""Deterministic off-policy neural updates from verified local trajectories."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from random import Random

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.formats import decode, fields
from decisiongraph.policy import PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_records import PolicyEpisode
from decisiongraph.records import write_traces
from decisiongraph.values import FormatError, integer, number

from .actor import NeuralActor
from .checkpoint import MAX_CHECKPOINT_STEPS, NeuralCheckpoint, _sha256, _valid_sha256
from .replay_buffer import ReplayBuffer, ReplaySnapshot, verify_behavior
from .specification import TrainerSpec
from .training import (
    MAX_TRAIN_CALL_STEPS,
    NeuralEvaluation,
    PolicyTrainer,
    evaluate_actor,
)

_SCHEMA = "decisiongraph.neural-replay-checkpoint.v2"
_MAX_BYTES = 16 * 1024 * 1024
_UNIFORM_PRIORITY_MASS = 0.1


def _priority_alpha(raw: object) -> float:
    alpha = number(raw, "replay priority alpha")
    if not 0 <= alpha <= 1:
        raise FormatError("replay priority alpha must be between 0 and 1")
    return alpha


@dataclass(frozen=True, slots=True)
class ReplayCheckpoint:
    """Adam state tied to one ordered replay snapshot and its sampler."""

    buffer_fingerprint: str
    priority_alpha: float
    neural_checkpoint: NeuralCheckpoint

    @classmethod
    def from_dict(cls, raw: object) -> ReplayCheckpoint:
        row = fields(
            raw,
            "neural replay checkpoint",
            required={
                "schema",
                "buffer_sha256",
                "priority_alpha",
                "checkpoint",
                "sha256",
            },
        )
        if row["schema"] != _SCHEMA:
            raise FormatError(f"neural replay checkpoint schema must be {_SCHEMA!r}")
        if row["sha256"] != _sha256({
            key: value for key, value in row.items() if key != "sha256"
        }):
            raise FormatError("neural replay checkpoint SHA-256 differs")
        fingerprint = row["buffer_sha256"]
        if not _valid_sha256(fingerprint):
            raise FormatError("invalid neural replay buffer fingerprint")
        return cls(
            fingerprint,
            _priority_alpha(row["priority_alpha"]),
            NeuralCheckpoint.from_dict(row["checkpoint"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> ReplayCheckpoint:
        with Path(path).open("rb") as handle:
            payload = handle.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise FormatError(
                f"{path}: neural replay checkpoint exceeds {_MAX_BYTES:,} bytes"
            )
        try:
            return cls.from_dict(decode(payload))
        except FormatError as error:
            raise FormatError(f"{path}: {error}") from error

    def to_dict(self) -> dict[str, object]:
        document = {
            "schema": _SCHEMA,
            "buffer_sha256": self.buffer_fingerprint,
            "priority_alpha": self.priority_alpha,
            "checkpoint": self.neural_checkpoint.to_dict(),
        }
        return {**document, "sha256": _sha256(document)}

    def save(self, path: str | Path) -> None:
        write_traces(path, (self,))

    def actor(self) -> NeuralActor:
        return self.neural_checkpoint.actor()

    @property
    def completed_steps(self) -> int:
        return self.neural_checkpoint.completed_steps


@dataclass(frozen=True, slots=True)
class _Trial:
    states: torch.Tensor
    actions: torch.Tensor
    behavior_logs: torch.Tensor
    reward_logs: torch.Tensor
    signs: torch.Tensor

    @classmethod
    def prepare(
        cls, spec: TrainerSpec, environment: PolicyEnvironment, episode: PolicyEpisode
    ) -> _Trial:
        indices = {name: column for column, name in enumerate(spec.actor.actions)}
        states = [
            spec.actor.encode(environment.states[step.state].inputs)
            for step in episode.steps
        ]
        rewards = [step.reward for step in episode.steps]
        discount_log = (
            math.log(environment.discount) if environment.discount else -math.inf
        )
        reward_logs = [
            math.log(abs(reward)) + (index * discount_log if index else 0.0)
            if reward
            else -math.inf
            for index, reward in enumerate(rewards)
        ]
        return cls(
            torch.tensor(states, dtype=torch.float64, device="cpu"),
            torch.tensor(
                [indices[step.action] for step in episode.steps],
                dtype=torch.long,
                device="cpu",
            ),
            torch.tensor(
                [math.log(step.probability) for step in episode.steps],
                dtype=torch.float64,
                device="cpu",
            ),
            torch.tensor(reward_logs, dtype=torch.float64, device="cpu"),
            torch.tensor(
                [math.copysign(1.0, reward) for reward in rewards],
                dtype=torch.float64,
                device="cpu",
            ),
        )

    def return_estimate(self, actor: NeuralActor) -> torch.Tensor:
        logits = actor(self.states)
        target_logs = (
            logits.log_softmax(dim=-1).gather(1, self.actions[:, None]).squeeze(1)
        )
        if not torch.isfinite(target_logs).all().item():
            raise EvaluationError("replay target log probabilities are not finite")
        # Each reward is weighted by the action likelihood ratio through that
        # step. The environment transition probabilities cancel across policies.
        prefix = (target_logs - self.behavior_logs).cumsum(dim=0)
        return ((prefix + self.reward_logs).exp() * self.signs).sum()


def _log_surprise(observed: float, expected: float) -> float:
    difference = abs(observed - expected)
    if math.isfinite(difference):
        return math.log1p(difference)
    scale = max(abs(observed), abs(expected))
    return math.log(scale) + math.log(abs(observed / scale - expected / scale))


def _compile_snapshot(
    spec: TrainerSpec,
    environments: dict[str, PolicyEnvironment],
    snapshot: ReplaySnapshot,
    alpha: float,
) -> tuple[tuple[_Trial, ...], tuple[float, ...]]:
    actors: dict[str, NeuralActor] = {}
    distributions: dict[tuple[str, str], PolicyDistribution] = {}
    expected_returns: dict[tuple[str, str], float] = {}
    trials, scores = [], []
    for item in snapshot.experiences:
        episode = item.episode
        environment = environments[episode.environment_fingerprint]
        source = item.behavior_fingerprint
        key = (source, environment.fingerprint)
        if key not in distributions:
            if source not in actors:
                actors[source] = snapshot.behaviors[source].actor()
            actor = actors[source]
            distribution = actor.bind(environment)
            verify_behavior(distribution)
            distributions[key] = distribution
            if alpha:
                expected_returns[key] = evaluate_actor(actor, [environment]).mean_return
        distributions[key].verify(episode)
        trials.append(_Trial.prepare(spec, environment, episode))
        scores.append(
            alpha * _log_surprise(episode.discounted_return, expected_returns[key])
            if alpha
            else 0.0
        )
    return tuple(trials), tuple(scores)


class ReplayTrainer:
    """Use per-decision importance sampling and the local CPU Adam optimizer."""

    def __init__(
        self,
        spec: TrainerSpec,
        environments: Sequence[PolicyEnvironment],
        buffer: ReplayBuffer,
        *,
        checkpoint: ReplayCheckpoint | None = None,
        priority_alpha: float | None = None,
    ):
        spec = TrainerSpec.from_dict(spec.to_dict())
        snapshot = buffer.snapshot()
        self.buffer_fingerprint = snapshot.fingerprint
        if not snapshot.experiences:
            raise FormatError("replay training requires a nonempty buffer")
        if spec.entropy_weight:
            raise FormatError("replay training requires zero entropy weight")
        saved_alpha = checkpoint.priority_alpha if checkpoint is not None else 0.0
        alpha = _priority_alpha(
            saved_alpha if priority_alpha is None else priority_alpha
        )
        if checkpoint is not None:
            if checkpoint.buffer_fingerprint != self.buffer_fingerprint:
                raise FormatError("checkpoint replay buffer fingerprint differs")
            if checkpoint.priority_alpha != alpha:
                raise FormatError("checkpoint replay priority alpha differs")
        by_fingerprint = {
            environment.fingerprint: environment for environment in environments
        }
        expected_environments = {
            item.episode.environment_fingerprint for item in snapshot.experiences
        }
        if by_fingerprint.keys() != expected_environments:
            raise FormatError("replay training environments must match the buffer")
        self.spec = spec
        self.priority_alpha = alpha
        self._trainer = PolicyTrainer(
            spec,
            environments,
            checkpoint=checkpoint.neural_checkpoint if checkpoint is not None else None,
        )
        self._trials, log_priorities = _compile_snapshot(
            spec, by_fingerprint, snapshot, alpha
        )
        count = len(self._trials)
        peak = max(log_priorities)
        weights = [math.exp(score - peak) for score in log_priorities]
        total = math.fsum(weights)
        self._probabilities = tuple(
            (
                (1 - _UNIFORM_PRIORITY_MASS) * weight / total
                + _UNIFORM_PRIORITY_MASS / count
            )
            for weight in weights
        )
        self._cumulative = tuple(accumulate(self._probabilities))

    @property
    def actor(self) -> NeuralActor:
        return self._trainer.actor

    @property
    def completed_steps(self) -> int:
        return self._trainer.completed_steps

    def evaluate(self) -> NeuralEvaluation:
        """Measure the exact environment return of the current target actor."""
        return self._trainer.evaluate()

    def checkpoint(self) -> ReplayCheckpoint:
        return ReplayCheckpoint(
            self.buffer_fingerprint, self.priority_alpha, self._trainer.checkpoint()
        )

    def _batch(self) -> tuple[tuple[int, float], ...]:
        count = len(self._trials)
        if self.spec.batch_size >= count:
            return tuple((index, 1.0) for index in range(count))
        seed = hashlib.sha256(
            f"{self.spec.seed}:{self.completed_steps}:{self.buffer_fingerprint}".encode(
                "ascii"
            )
        ).digest()
        rng = Random(seed)
        selected = [
            min(
                bisect_right(self._cumulative, rng.random() * self._cumulative[-1]),
                count - 1,
            )
            for _ in range(self.spec.batch_size)
        ]
        return tuple(
            (index, self._cumulative[-1] / (count * self._probabilities[index]))
            for index in selected
        )

    def _objective(self) -> torch.Tensor:
        batch = self._batch()
        return torch.stack([
            self._trials[index].return_estimate(self.actor) * (correction / len(batch))
            for index, correction in batch
        ]).sum()

    def step(self) -> float:
        """Apply one update and return the sampled pre-update return estimate."""
        return self._trainer._train_step(self._objective)

    def fit(self, steps: int) -> tuple[float, ...]:
        maximum = min(MAX_TRAIN_CALL_STEPS, MAX_CHECKPOINT_STEPS - self.completed_steps)
        count = integer(steps, "replay training steps", 1, maximum)
        return tuple(self.step() for _ in range(count))
