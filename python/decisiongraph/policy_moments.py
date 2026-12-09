"""Evaluate finite-horizon discounted return moments for a frozen policy."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from math import fsum, isfinite
from pathlib import Path
from typing import TypeAlias

from .adaptive_rollouts import AdaptiveRolloutPolicy
from .adaptive_rollouts import _load_policy as _load_adaptive_policy
from .decision import DecisionGraph, EvaluationError
from .formats import encode
from .policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from .values import FormatError, integer, number

_MAX_TRANSITION_TERMS = 1_000_000
_PROBABILITY_SUM_TOLERANCE = 1e-12
_ZERO = Decimal(0)
_ZERO_MOMENTS = (_ZERO, _ZERO)
_ReturnPolicy: TypeAlias = PolicyDistribution | AdaptiveRolloutPolicy
_BranchLocation: TypeAlias = str | tuple[str, str]
# Keep the range of finite binary64 rewards and their smallest relevant
# differences during sums and centered moment updates.
_MOMENT_CONTEXT = Context(
    prec=704,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    clamp=0,
    traps=[InvalidOperation, DivisionByZero, Overflow],
)


@dataclass(frozen=True, slots=True)
class PolicyReturnMoments:
    """Modeled mean, variance, and standard deviation of one episode's return."""

    policy_fingerprint: str
    environment_fingerprint: str
    horizon: int
    expected_return: float
    variance: float
    standard_deviation: float
    transition_terms: int

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "decisiongraph.policy-return-moments.v2",
            "policy_sha256": self.policy_fingerprint,
            "environment_sha256": self.environment_fingerprint,
            "horizon": self.horizon,
            "expected_return": self.expected_return,
            "variance": self.variance,
            "standard_deviation": self.standard_deviation,
            "transition_terms": self.transition_terms,
        }


@dataclass(frozen=True, slots=True)
class _Branch:
    probability: Decimal
    reward: Decimal
    next_state: str | None


def _action_weights(policy: PolicyDistribution, name: str) -> dict[str, float]:
    actions = policy.environment.states[name].actions
    row = policy.probabilities.get(name)
    if row is None or row.keys() != actions.keys():
        raise FormatError(
            f"policy probabilities at state {name!r} must match its actions"
        )
    probabilities = {
        action: number(row[action], f"probability of action {action!r} at {name!r}")
        for action in actions
    }
    if any(not 0 <= probability <= 1 for probability in probabilities.values()):
        raise FormatError(
            f"policy probabilities at state {name!r} must be within [0, 1]"
        )
    if abs(fsum(probabilities.values()) - 1.0) > _PROBABILITY_SUM_TOLERANCE:
        raise FormatError(f"policy probabilities at state {name!r} must sum to one")
    return {
        action: probability
        for action, probability in probabilities.items()
        if probability
    }


def _policy_horizon(policy: _ReturnPolicy) -> int:
    if isinstance(policy, AdaptiveRolloutPolicy):
        return policy.plan.horizon
    return policy.environment.horizon


def _return_action_weights(
    policy: _ReturnPolicy, state: str, step: int
) -> dict[str, float]:
    if isinstance(policy, AdaptiveRolloutPolicy):
        return {policy.plan.action(state, step): 1.0}
    return _action_weights(policy, state)


def _branches(
    policy: _ReturnPolicy, name: str, step: int, remaining_terms: int
) -> tuple[_Branch, ...]:
    probabilities = _return_action_weights(policy, name, step)
    actions = policy.environment.states[name].actions
    terms = sum(len(actions[action]) for action in probabilities)
    if terms > remaining_terms:
        raise FormatError("return moments exceed the transition term limit")
    weights = {
        action: Decimal(probability) for action, probability in probabilities.items()
    }
    total = sum(weights.values(), _ZERO)
    branches = []
    for action, probability in weights.items():
        outcomes = actions[action]
        action_weight = probability / total
        outcome_weights = tuple(Decimal(edge.probability) for edge in outcomes)
        outcome_total = sum(outcome_weights, _ZERO)
        for edge, weight in zip(outcomes, outcome_weights, strict=True):
            branches.append(
                _Branch(
                    action_weight * (weight / outcome_total),
                    Decimal(edge.reward),
                    edge.next_state,
                ),
            )
    return tuple(branches)


def _reachable_layers(
    policy: _ReturnPolicy, budget: int
) -> tuple[
    list[tuple[_BranchLocation, ...]], dict[_BranchLocation, tuple[_Branch, ...]], int
]:
    environment = policy.environment
    frontier = {environment.initial}
    layers: list[tuple[_BranchLocation, ...]] = []
    branches: dict[_BranchLocation, tuple[_Branch, ...]] = {}
    remaining = budget
    horizon = _policy_horizon(policy) if environment.discount else 1
    for step in range(horizon):
        if not frontier:
            break
        if isinstance(policy, AdaptiveRolloutPolicy):
            layers.append(
                tuple(
                    (name, policy.plan.action(name, step)) for name in sorted(frontier)
                )
            )
        else:
            layers.append(tuple(sorted(frontier)))
        for location in layers[-1]:
            if location not in branches:
                name = location if isinstance(location, str) else location[0]
                branches[location] = _branches(policy, name, step, remaining)
            remaining -= len(branches[location])
            if remaining < 0:
                raise FormatError("return moments exceed the transition term limit")
        if len(layers) == horizon:
            break
        frontier = {
            branch.next_state
            for location in layers[-1]
            for branch in branches[location]
            if branch.next_state is not None
        }
    return layers, branches, budget - remaining


def _state_moments(
    branches: tuple[_Branch, ...],
    future: dict[str, tuple[Decimal, Decimal]],
    discount: Decimal,
    discount_squared: Decimal,
) -> tuple[Decimal, Decimal]:
    conditions = []
    for branch in branches:
        mean, variance = (
            future.get(branch.next_state, _ZERO_MOMENTS)
            if branch.next_state is not None
            else _ZERO_MOMENTS
        )
        conditions.append((
            branch.probability,
            discount.fma(mean, branch.reward),
            discount_squared * variance,
        ))
    if len(conditions) == 1:
        _, mean, variance = conditions[0]
        return mean, variance
    mean = sum((probability * mean for probability, mean, _ in conditions), _ZERO)
    variance = sum(
        (
            probability * (variance + (conditional_mean - mean) ** 2)
            for probability, conditional_mean, variance in conditions
        ),
        _ZERO,
    )
    return mean, variance


def _finite_result(value: Decimal, label: str) -> float:
    scalar = float(value)
    if not isfinite(scalar):
        raise EvaluationError(f"{label} cannot be represented as a finite float")
    return scalar


def policy_return_moments(
    policy: CategoricalPolicy | _ReturnPolicy,
    *,
    max_transition_terms: int = _MAX_TRANSITION_TERMS,
) -> PolicyReturnMoments:
    """Compute modeled return moments over supported finite-horizon transitions."""
    budget = integer(
        max_transition_terms,
        "return moments transition term limit",
        1,
        _MAX_TRANSITION_TERMS,
    )
    distribution = (
        policy._distribution if isinstance(policy, CategoricalPolicy) else policy
    )
    environment = distribution.environment
    with localcontext(_MOMENT_CONTEXT):
        layers, branches, terms = _reachable_layers(distribution, budget)
        discount = Decimal(environment.discount)
        squared = discount * discount
        future: dict[str, tuple[Decimal, Decimal]] = {}
        for layer in reversed(layers):
            future = {
                (
                    location if isinstance(location, str) else location[0]
                ): _state_moments(branches[location], future, discount, squared)
                for location in layer
            }
        mean, variance = future[environment.initial]
        return PolicyReturnMoments(
            distribution.fingerprint,
            environment.fingerprint,
            _policy_horizon(distribution),
            _finite_result(mean, "expected return"),
            _finite_result(variance, "return variance"),
            float(variance.sqrt()),
            terms,
        )


def _load_policy(
    path: Path,
    environment_path: Path,
    *,
    neural: bool,
    use_domain: bool,
) -> CategoricalPolicy | PolicyDistribution:
    from .cli import _read_bounded_json

    label = "neural rollout domain" if use_domain else "policy environment"
    raw = _read_bounded_json(environment_path, label=label)
    if not neural and not use_domain:
        graph = DecisionGraph.from_dict(_read_bounded_json(path, label="policy graph"))
        return CategoricalPolicy(graph, PolicyEnvironment.from_dict(raw))
    try:
        from .neural import NeuralCheckpoint, NeuralRolloutDomain
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "neural policies require PyTorch. Install decisiongraph[neural]."
        ) from error
    actor = NeuralCheckpoint.load(path).actor()
    if use_domain:
        return NeuralRolloutDomain.from_dict(raw).bind(actor)
    return actor.bind(PolicyEnvironment.from_dict(raw))


def _load_return_policy(
    policy: Path,
    environment: Path,
    *,
    neural: bool,
    use_domain: bool,
    adaptive_settings: Path | None,
) -> CategoricalPolicy | _ReturnPolicy:
    if adaptive_settings is not None:
        return _load_adaptive_policy(environment, adaptive_settings, policy)
    return _load_policy(policy, environment, neural=neural, use_domain=use_domain)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m decisiongraph.policy_moments", description=__doc__
    )
    parser.add_argument(
        "policy",
        type=Path,
        help="policy graph, neural checkpoint, or sealed adaptive report",
    )
    parser.add_argument("environment", type=Path, help="local environment or domain")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument(
        "--neural", action="store_true", help="read a frozen neural checkpoint"
    )
    formats.add_argument(
        "--neural-domain",
        action="store_true",
        help="read a frozen neural checkpoint and a rollout domain with action masks",
    )
    formats.add_argument(
        "--adaptive-settings",
        type=Path,
        help="read a sealed adaptive policy with these settings",
    )
    parser.add_argument(
        "--max-transition-terms",
        type=int,
        default=_MAX_TRANSITION_TERMS,
        help="limit supported outcomes evaluated from the initial state",
    )
    options = parser.parse_args(argv)
    try:
        policy = _load_return_policy(
            options.policy,
            options.environment,
            neural=options.neural,
            use_domain=options.neural_domain,
            adaptive_settings=options.adaptive_settings,
        )
        report = policy_return_moments(
            policy, max_transition_terms=options.max_transition_terms
        )
        print(encode(report.to_dict()))
    except (OSError, ValueError) as error:
        print(f"decisiongraph policy moments: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
