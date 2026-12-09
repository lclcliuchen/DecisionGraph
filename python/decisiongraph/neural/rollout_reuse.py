"""Bounded clipped policy updates against a frozen rollout's behavior probabilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import log1p

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.policy_records import PolicyEpisode
from decisiongraph.values import FormatError

from .actor import NeuralActor
from .on_policy_math import _rollout_credits, _RolloutCredits, _verify_rollout_batch
from .on_policy_plan import NeuralRolloutDomain, _clip_ratio


@dataclass(frozen=True, slots=True)
class ClippedRolloutMetrics:
    decisions: int
    clipped: int
    min_log_ratio: float
    max_log_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "decisions": self.decisions,
            "clipped": self.clipped,
            "clip_fraction": self.clipped / self.decisions,
            "min_log_ratio": self.min_log_ratio,
            "max_log_ratio": self.max_log_ratio,
        }


@dataclass(frozen=True, slots=True)
class _ClippedBatch:
    credit_batches: tuple[_RolloutCredits, ...]
    old_log_probabilities: tuple[torch.Tensor, ...]
    log_weights: tuple[torch.Tensor, ...]
    lower: float
    upper: float

    @classmethod
    def freeze(
        cls,
        actor: NeuralActor,
        credit_batches: tuple[_RolloutCredits, ...],
        clip_ratio: float,
    ) -> _ClippedBatch:
        clip = _clip_ratio(clip_ratio)
        with torch.no_grad():
            logs = tuple(pack.log_probabilities(actor) for pack in credit_batches)
            log_weights = tuple(pack.weights.abs().log() for pack in credit_batches)
        return cls(credit_batches, logs, log_weights, log1p(-clip), log1p(clip))

    def objective(
        self, actor: NeuralActor
    ) -> tuple[torch.Tensor, ClippedRolloutMetrics]:
        values = []
        decisions = clipped = 0
        lowest, highest = float("inf"), float("-inf")
        for pack, old, log_weight in zip(
            self.credit_batches,
            self.old_log_probabilities,
            self.log_weights,
            strict=True,
        ):
            ratio = pack.log_probabilities(actor) - old
            above = (pack.weights > 0) & (ratio > self.upper)
            below = (pack.weights < 0) & (ratio < self.lower)
            used = torch.where(above, self.upper, torch.where(below, self.lower, ratio))
            # Compute the weighted product before exponentiating to avoid
            # overflowing an importance ratio whose weighted value is finite.
            exponent = torch.where(pack.weights != 0, log_weight + used, 0.0)
            values.append((pack.weights.sign() * exponent.exp()).sum())
            decisions += ratio.numel()
            clipped += int((above | below).sum().item())
            lowest = min(lowest, ratio.detach().amin().item())
            highest = max(highest, ratio.detach().amax().item())
        objective = torch.stack(values).sum()
        if not objective.isfinite().item():
            raise EvaluationError("clipped rollout objective is not finite")
        return objective, ClippedRolloutMetrics(decisions, clipped, lowest, highest)


def clipped_rollout_objective(
    actor: NeuralActor,
    behavior: NeuralActor,
    domain: NeuralRolloutDomain,
    episodes: Sequence[PolicyEpisode],
    *,
    clip_ratio: float,
    value_baseline: bool = False,
) -> tuple[torch.Tensor, ClippedRolloutMetrics]:
    """Differentiate a candidate using a verified batch from the frozen behavior actor."""
    _clip_ratio(clip_ratio)
    if actor.spec != behavior.spec:
        raise FormatError("clipped rollout actors must share the same specification")
    prepared, policy = _verify_rollout_batch(behavior, domain, episodes, value_baseline)
    baselines = {"domain": policy._value_table()} if value_baseline else None
    credit_batches = _rollout_credits(
        behavior,
        {"domain": prepared},
        [("domain", episode) for episode in episodes],
        baseline_values=baselines,
    )
    return _ClippedBatch.freeze(behavior, credit_batches, clip_ratio).objective(actor)
