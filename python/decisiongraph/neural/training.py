"""Deterministic minibatch training for a differentiable local actor."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.values import FormatError, integer

from .actor import NeuralActor
from .batch import EnvironmentBatch
from .checkpoint import MAX_CHECKPOINT_STEPS, NeuralCheckpoint
from .specification import MAX_ENVIRONMENTS, TrainerSpec

MAX_TRAIN_CALL_STEPS = 10_000
_BETA1 = 0.9
_BETA2 = 0.999
_EPSILON = 1e-8
_WeightSelector = Callable[[Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]]


@dataclass(frozen=True, slots=True)
class NeuralEvaluation:
    graph_fingerprint: str
    environment_fingerprints: tuple[str, ...]
    returns: tuple[float, ...]

    @property
    def mean_return(self) -> float:
        return math.fsum(value / len(self.returns) for value in self.returns)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "decisiongraph.neural-evaluation.v2",
            "graph_sha256": self.graph_fingerprint,
            "mean_return": self.mean_return,
            "environments": [
                {"environment_sha256": fingerprint, "expected_return": value}
                for fingerprint, value in zip(
                    self.environment_fingerprints, self.returns, strict=True
                )
            ],
        }


def _evaluate(actor: NeuralActor, batch: EnvironmentBatch) -> NeuralEvaluation:
    with torch.no_grad():
        results = batch.returns(actor).tolist()
    return NeuralEvaluation(
        actor.fingerprint, batch.environment_fingerprints, tuple(results)
    )


def evaluate_actor(
    actor: NeuralActor, environments: Sequence[PolicyEnvironment]
) -> NeuralEvaluation:
    """Score an actor on environments supplied independently of training."""
    return _evaluate(actor, EnvironmentBatch.compile(actor.spec, environments))


def _gradient_scale(
    gradients: Mapping[str, torch.Tensor], maximum_norm: float
) -> float:
    if any(
        not torch.isfinite(gradient).all().item() for gradient in gradients.values()
    ):
        raise EvaluationError("actor gradient is not finite")
    peak = max(gradient.abs().max().item() for gradient in gradients.values())
    if peak == 0:
        return 1.0
    # Measure the norm relative to the peak so squaring a finite gradient
    # cannot overflow before clipping the update.
    unit_norm = math.sqrt(
        math.fsum(
            (gradient / peak).square().sum().item() for gradient in gradients.values()
        )
    )
    return min(1.0, (maximum_norm / peak) / unit_norm)


class PolicyTrainer:
    """Train on a fixed set of environments using full-model Bellman returns."""

    def __init__(
        self,
        spec: TrainerSpec,
        environments: Sequence[PolicyEnvironment],
        *,
        checkpoint: NeuralCheckpoint | None = None,
    ):
        if not 1 <= len(environments) <= MAX_ENVIRONMENTS:
            raise FormatError(f"training requires 1 to {MAX_ENVIRONMENTS} environments")
        self.spec = spec
        self._environments = tuple(
            sorted(environments, key=lambda item: item.fingerprint)
        )
        identities = tuple(
            environment.fingerprint for environment in self._environments
        )
        if len(set(identities)) != len(identities):
            raise FormatError("training environment fingerprints must be unique")
        if checkpoint is not None:
            if checkpoint.spec != spec:
                raise FormatError("checkpoint trainer configuration differs")
            if checkpoint.training_fingerprints != identities:
                raise FormatError("checkpoint training environments differ")
        self._full_batch = EnvironmentBatch.compile(spec.actor, self._environments)
        if checkpoint is None:
            self.actor = NeuralActor(spec.actor, seed=spec.seed)
            self._completed_steps = 0
            self._first = {
                name: torch.zeros_like(parameter)
                for name, parameter in self.actor.named_parameters()
            }
            self._second = {
                name: torch.zeros_like(parameter)
                for name, parameter in self.actor.named_parameters()
            }
        else:
            self.actor = checkpoint.actor()
            self._completed_steps = checkpoint.completed_steps
            self._first, self._second = checkpoint.moments()

    @property
    def completed_steps(self) -> int:
        return self._completed_steps

    def evaluate(self) -> NeuralEvaluation:
        return _evaluate(self.actor, self._full_batch)

    def checkpoint(self) -> NeuralCheckpoint:
        return NeuralCheckpoint.capture(
            self.spec,
            self._full_batch.environment_fingerprints,
            self.completed_steps,
            self.actor,
            self._first,
            self._second,
        )

    def _batch(self) -> EnvironmentBatch:
        batch_size = self.spec.batch_size
        count = len(self._environments)
        if batch_size >= count:
            return self._full_batch
        per_epoch = math.ceil(count / batch_size)
        epoch, slot = divmod(self.completed_steps, per_epoch)

        # Derive a permutation from the epoch instead of serializing a mutable
        # RNG and data iterator. Resume reproduces the pending minibatch exactly.
        def key(environment: PolicyEnvironment) -> bytes:
            return hashlib.sha256(
                f"{self.spec.seed}:{epoch}:{environment.fingerprint}".encode("ascii")
            ).digest()

        order = sorted(self._environments, key=key)
        start = slot * batch_size
        return EnvironmentBatch.compile(
            self.spec.actor, order[start : start + batch_size]
        )

    @torch.no_grad()
    def _update(
        self,
        parameters: Mapping[str, torch.nn.Parameter],
        gradients: Mapping[str, torch.Tensor],
        *,
        select_weights: _WeightSelector | None = None,
    ) -> None:
        scale = _gradient_scale(gradients, self.spec.gradient_clip)
        step = self.completed_steps + 1
        correction1 = 1 - _BETA1**step
        correction2 = 1 - _BETA2**step
        weights, first, second = {}, {}, {}
        for name, parameter in parameters.items():
            gradient = gradients[name] * scale
            m = _BETA1 * self._first[name] + (1 - _BETA1) * gradient
            v = _BETA2 * self._second[name] + (1 - _BETA2) * gradient.square()
            direction = (m / correction1) / ((v / correction2).sqrt() + _EPSILON)
            proposed = parameter + self.spec.learning_rate * direction
            if any(
                not torch.isfinite(tensor).all().item() for tensor in (m, v, proposed)
            ):
                raise EvaluationError(f"Adam update for {name!r} is not finite")
            weights[name], first[name], second[name] = proposed, m, v
        accepted = weights if select_weights is None else select_weights(weights)
        for name, parameter in parameters.items():
            parameter.copy_(accepted[name])
        self._first, self._second = first, second
        self._completed_steps = step

    def _train_step(
        self,
        objective: Callable[[], torch.Tensor] | torch.Tensor,
        *,
        select_weights: _WeightSelector | None = None,
    ) -> float:
        if self.completed_steps >= MAX_CHECKPOINT_STEPS:
            raise FormatError(
                f"trainer reached the {MAX_CHECKPOINT_STEPS:,} step limit"
            )
        self.actor.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                mean = objective() if callable(objective) else objective
                value = mean.item()
                if not math.isfinite(value):
                    raise EvaluationError("minibatch objective is not finite")
                mean.backward()
            parameters = dict(self.actor.named_parameters())
            gradients = {}
            for name, parameter in parameters.items():
                if parameter.grad is None:
                    raise EvaluationError(f"actor parameter {name!r} has no gradient")
                gradients[name] = parameter.grad
            if select_weights is None:
                self._update(parameters, gradients)
            else:
                self._update(parameters, gradients, select_weights=select_weights)
            return value
        finally:
            self.actor.zero_grad(set_to_none=True)

    def _bellman_objective(self) -> torch.Tensor:
        returns = self._batch().returns(
            self.actor, entropy_weight=self.spec.entropy_weight
        )
        return (returns / returns.numel()).sum()

    def step(self) -> float:
        """Apply one gradient-ascent update and return the pre-update minibatch objective."""
        return self._train_step(self._bellman_objective)

    def fit(self, steps: int) -> tuple[float, ...]:
        maximum = min(MAX_TRAIN_CALL_STEPS, MAX_CHECKPOINT_STEPS - self.completed_steps)
        count = integer(steps, "training steps", 1, maximum)
        return tuple(self.step() for _ in range(count))
