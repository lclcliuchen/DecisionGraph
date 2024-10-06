"""Score-function updates for verified finite categorical rollouts."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

from .decision import EvaluationError
from .gradients import LiteralGradient
from .policy import CategoricalPolicy, _finite_sum
from .policy_batch import PolicyBatchObservation
from .policy_records import PolicyEpisode


def _weighted_returns(
    trace: PolicyEpisode,
    policy: CategoricalPolicy,
    baseline: list[dict[str, float]] | None,
    count: int,
) -> list[float]:
    environment = policy.environment
    returns = []
    future = 0.0
    for index in reversed(range(len(trace.steps))):
        step = trace.steps[index]
        future = _finite_sum(
            (step.reward, environment.discount * future), "policy reward to go"
        )
        reference = (
            baseline[environment.horizon - index][step.state]
            if baseline is not None
            else 0.0
        )
        scale = environment.discount**index / count
        returns.append(
            _finite_sum(
                (scale * future, -scale * reference), "weighted policy advantage"
            )
        )
    return list(reversed(returns))


def _state_cotangents(
    probabilities: Mapping[str, float], samples: Mapping[str, list[float]]
) -> dict[str, float]:
    action_weights = {
        name: _finite_sum(samples.get(name, ()), "sampled action weight")
        for name in probabilities
    }
    # Evaluate complementary sums directly to keep tiny terms near saturated logits.
    return {
        name: _finite_sum(
            (
                action_weights[name]
                * math.fsum(
                    value for key, value in probabilities.items() if key != name
                ),
                -probability
                * _finite_sum(
                    (value for key, value in action_weights.items() if key != name),
                    "sampled alternative weights",
                ),
            ),
            "sampled logit cotangent",
        )
        for name, probability in probabilities.items()
    }


def sampled_gradient(
    batch: Sequence[PolicyBatchObservation],
    policies: Mapping[str, CategoricalPolicy],
    derivative: LiteralGradient,
    *,
    value_baseline: bool,
) -> dict[str, float]:
    values = (
        {name: policy._value_table() for name, policy in policies.items()}
        if value_baseline
        else {}
    )
    weights: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for item in batch:
        environment = item.job.environment
        policy = policies[environment]
        coefficients = _weighted_returns(
            item.trace, policy, values.get(environment), len(batch)
        )
        for step, weight in zip(item.trace.steps, coefficients, strict=True):
            weights[environment][step.state][step.action].append(weight)
    gradients = []
    for environment, states in sorted(weights.items()):
        policy = policies[environment]
        for state, action_samples in sorted(states.items()):
            gradients.append(
                derivative.apply(
                    policy._evaluations[state],
                    _state_cotangents(policy.probabilities[state], action_samples),
                )
            )
    return {
        name: _finite_sum(
            (row[name] for row in gradients), f"sampled gradient {name!r}"
        )
        for name in derivative.initial
    }


def clip_gradient(
    gradient: Mapping[str, float], limit: float
) -> tuple[dict[str, float], float]:
    peak = max(map(abs, gradient.values()))
    if not peak:
        return dict(gradient), 0.0
    scaled_norm = math.hypot(*(value / peak for value in gradient.values()))
    norm = peak * scaled_norm
    if not math.isfinite(norm):
        raise EvaluationError("sampled policy gradient norm is not finite")
    if norm <= limit:
        return dict(gradient), norm
    scale = limit / scaled_norm
    return {name: value / peak * scale for name, value in gradient.items()}, norm
