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

from .decision import DecisionGraph, EvaluationError
from .formats import encode
from .policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from .values import FormatError, integer, number

_MAX_TRANSITION_TERMS = 1_000_000
_PROBABILITY_SUM_TOLERANCE = 1e-12
_ZERO = Decimal(0)
_ZERO_MOMENTS = (_ZERO, _ZERO)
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
            "schema": "ldp.policy-return-moments.v2",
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


def _branches(
    policy: PolicyDistribution, name: str, remaining_terms: int
) -> tuple[_Branch, ...]:
    probabilities = _action_weights(policy, name)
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
    policy: PolicyDistribution, budget: int
) -> tuple[list[tuple[str, ...]], dict[str, tuple[_Branch, ...]], int]:
    environment = policy.environment
    frontier = {environment.initial}
    layers = []
    branches: dict[str, tuple[_Branch, ...]] = {}
    remaining = budget
    horizon = environment.horizon if environment.discount else 1
    for _ in range(horizon):
        if not frontier:
            break
        layers.append(tuple(sorted(frontier)))
        for name in layers[-1]:
            if name not in branches:
                branches[name] = _branches(policy, name, remaining)
            remaining -= len(branches[name])
            if remaining < 0:
                raise FormatError("return moments exceed the transition term limit")
        if len(layers) == horizon:
            break
        frontier = {
            branch.next_state
            for name in layers[-1]
            for branch in branches[name]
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
    policy: CategoricalPolicy | PolicyDistribution,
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
                name: _state_moments(branches[name], future, discount, squared)
                for name in layer
            }
        mean, variance = future[environment.initial]
        return PolicyReturnMoments(
            distribution.fingerprint,
            environment.fingerprint,
            environment.horizon,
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
            "neural policies require PyTorch. Install ldp[neural]."
        ) from error
    actor = NeuralCheckpoint.load(path).actor()
    if use_domain:
        return NeuralRolloutDomain.from_dict(raw).bind(actor)
    return actor.bind(PolicyEnvironment.from_dict(raw))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ldp.policy_moments", description=__doc__
    )
    parser.add_argument("policy", type=Path, help="policy graph or neural checkpoint")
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
    parser.add_argument(
        "--max-transition-terms",
        type=int,
        default=_MAX_TRANSITION_TERMS,
        help="limit supported outcomes evaluated from the initial state",
    )
    options = parser.parse_args(argv)
    try:
        policy = _load_policy(
            options.policy,
            options.environment,
            neural=options.neural,
            use_domain=options.neural_domain,
        )
        report = policy_return_moments(
            policy, max_transition_terms=options.max_transition_terms
        )
        print(encode(report.to_dict()))
    except (OSError, ValueError) as error:
        print(f"ldp policy moments: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
