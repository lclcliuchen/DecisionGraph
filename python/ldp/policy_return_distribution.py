"""Compute the exact discounted return distribution for a small finite model."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import starmap
from pathlib import Path
from typing import TypeAlias

from .adaptive_rollouts import AdaptiveRolloutPolicy
from .adaptive_rollouts import _load_policy as _load_adaptive_policy
from .formats import encode
from .policy import CategoricalPolicy, PolicyDistribution, Transition
from .policy_moments import _action_weights, _load_policy
from .values import FormatError, integer

_MAX_ATOMS = 4_096
_MAX_EXPANSIONS = 262_144
_MAX_RATIONAL_BITS = 4_096
_MAX_RATIONAL_ARGUMENT_CHARACTERS = 2_500
_RATIONAL_ARGUMENT = re.compile(r"[+-]?(?:[0-9]+(?:[./][0-9]+)?|\.[0-9]+)")
_ZERO = Fraction(0)
_ONE = Fraction(1)

_Mass: TypeAlias = dict[Fraction, Fraction]
_Frontier: TypeAlias = dict[str, _Mass]
_ReturnPolicy: TypeAlias = PolicyDistribution | AdaptiveRolloutPolicy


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


@dataclass(frozen=True, slots=True)
class ReturnAtom:
    """A possible modeled return and its exact probability."""

    value: Fraction
    probability: Fraction

    def to_dict(self) -> dict[str, str]:
        return {"return": str(self.value), "probability": str(self.probability)}


@dataclass(frozen=True, slots=True)
class LowerTail:
    """The worst specified probability mass, its cutoff, and its average return."""

    mass: Fraction
    quantile: Fraction
    mean: Fraction

    def to_dict(self) -> dict[str, str]:
        return {
            "mass": str(self.mass),
            "quantile": str(self.quantile),
            "mean": str(self.mean),
        }


@dataclass(frozen=True, slots=True)
class PolicyReturnDistribution:
    """An ordered probability mass function for one modeled episode's return."""

    policy_fingerprint: str
    environment_fingerprint: str
    horizon: int
    atoms: tuple[ReturnAtom, ...]
    outcome_expansions: int
    peak_atoms: int

    def probability_at_or_below(self, threshold: Fraction | float) -> Fraction:
        """Return the probability of a modeled return at or below a threshold."""
        bound = _rational(threshold, "return threshold")
        mass = _ZERO
        for atom in self.atoms:
            if atom.value > bound:
                break
            mass = _limited(mass + atom.probability)
        return mass

    def lower_tail(self, mass: Fraction | float) -> LowerTail:
        """Average the lowest return mass, including part of the boundary atom."""
        alpha = _rational(mass, "lower-tail mass")
        if not 0 < alpha <= 1:
            raise FormatError(
                "lower-tail mass must be greater than zero and at most one"
            )
        remaining = alpha
        total = _ZERO
        for atom in self.atoms:
            used = min(remaining, atom.probability)
            total = _limited(total + _limited(used * atom.value))
            remaining = _limited(remaining - used)
            if not remaining:
                return LowerTail(alpha, atom.value, _limited(total / alpha))
        raise FormatError("return distribution has insufficient probability mass")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "ldp.policy-return-distribution.v2",
            "policy_sha256": self.policy_fingerprint,
            "environment_sha256": self.environment_fingerprint,
            "horizon": self.horizon,
            "outcome_expansions": self.outcome_expansions,
            "peak_atoms": self.peak_atoms,
            "atoms": [atom.to_dict() for atom in self.atoms],
        }


def _limited(value: Fraction) -> Fraction:
    if (
        max(value.numerator.bit_length(), value.denominator.bit_length())
        > _MAX_RATIONAL_BITS
    ):
        raise FormatError(
            f"policy return distribution exceeds the {_MAX_RATIONAL_BITS:,}-bit rational limit"
        )
    return value


def _rational(value: Fraction | float, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, int, float)):
        raise FormatError(f"{label} must be a finite number or fraction")
    try:
        parsed = Fraction(value)
    except (OverflowError, ValueError) as error:
        raise FormatError(f"{label} must be a finite number or fraction") from error
    return _limited(parsed)


def _weighted_edges(
    actions: Mapping[str, tuple[Transition, ...]],
    probabilities: dict[str, float],
) -> Iterator[tuple[Transition, Fraction]]:
    weights = {action: Fraction(value) for action, value in probabilities.items()}
    total = sum(weights.values(), _ZERO)
    for action in sorted(weights):
        action_weight = weights[action] / total
        outcomes = actions[action]
        outcome_weights = tuple(Fraction(edge.probability) for edge in outcomes)
        outcome_total = sum(outcome_weights, _ZERO)
        for edge, weight in zip(outcomes, outcome_weights, strict=True):
            yield edge, _limited(action_weight * weight / outcome_total)


@dataclass(slots=True)
class _Budget:
    remaining_atoms: int
    remaining_expansions: int


def _advance_mass(
    current: _Mass, target: _Mass, shift: Fraction, weight: Fraction, budget: _Budget
) -> None:
    for previous, probability in current.items():
        value = _limited(previous + shift)
        existing = target.get(value)
        if existing is None:
            if budget.remaining_atoms == 0:
                raise FormatError("policy return distribution exceeds the atom limit")
            budget.remaining_atoms -= 1
            existing = _ZERO
        target[value] = _limited(existing + _limited(probability * weight))


def _advance(
    policy: _ReturnPolicy,
    active: _Frontier,
    completed: _Mass,
    budget: _Budget,
    *,
    step: int,
    factor: Fraction,
    final: bool,
) -> _Frontier:
    following: _Frontier = {}
    for state, mass in active.items():
        probabilities = _return_action_weights(policy, state, step)
        actions = policy.environment.states[state].actions
        budget.remaining_expansions -= len(mass) * sum(
            len(actions[action]) for action in probabilities
        )
        if budget.remaining_expansions < 0:
            raise FormatError("policy return distribution exceeds the expansion limit")
        for edge, weight in _weighted_edges(actions, probabilities):
            target = (
                completed
                if final or edge.next_state is None
                else following.setdefault(edge.next_state, {})
            )
            _advance_mass(
                mass, target, _limited(factor * Fraction(edge.reward)), weight, budget
            )
    return following


def policy_return_distribution(
    policy: CategoricalPolicy | _ReturnPolicy,
    *,
    max_atoms: int = _MAX_ATOMS,
    max_expansions: int = _MAX_EXPANSIONS,
) -> PolicyReturnDistribution:
    """Combine exactly equal returns within explicit support and work bounds."""
    capacity = integer(max_atoms, "return distribution atom limit", 1, _MAX_ATOMS)
    expansions = integer(
        max_expansions, "return distribution expansion limit", 1, _MAX_EXPANSIONS
    )
    distribution = (
        policy._distribution if isinstance(policy, CategoricalPolicy) else policy
    )
    environment = distribution.environment
    policy_horizon = _policy_horizon(distribution)
    active: _Frontier = {environment.initial: {_ZERO: _ONE}}
    completed: _Mass = {}
    budget = _Budget(capacity, expansions)
    discount = Fraction(environment.discount)
    factor = _ONE
    horizon = policy_horizon if discount else 1
    peak_atoms = 1
    for step in range(horizon):
        budget.remaining_atoms = capacity - len(completed)
        active = _advance(
            distribution,
            active,
            completed,
            budget,
            step=step,
            factor=factor,
            final=step == horizon - 1,
        )
        peak_atoms = max(peak_atoms, capacity - budget.remaining_atoms)
        if not active:
            break
        factor = _limited(factor * discount)
    return PolicyReturnDistribution(
        distribution.fingerprint,
        environment.fingerprint,
        policy_horizon,
        tuple(starmap(ReturnAtom, sorted(completed.items()))),
        expansions - budget.remaining_expansions,
        peak_atoms,
    )


def _rational_argument(value: str) -> Fraction:
    if len(
        value
    ) > _MAX_RATIONAL_ARGUMENT_CHARACTERS or not _RATIONAL_ARGUMENT.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "expected a bounded integer, decimal, or fraction"
        )
    try:
        return _limited(Fraction(value))
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error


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
        prog="python -m ldp.policy_return_distribution", description=__doc__
    )
    parser.add_argument(
        "policy",
        type=Path,
        help="policy graph, neural checkpoint, or sealed adaptive report",
    )
    parser.add_argument("environment", type=Path, help="local environment or domain")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument(
        "--neural", action="store_true", help="read a neural checkpoint"
    )
    formats.add_argument(
        "--neural-domain",
        action="store_true",
        help="read a neural checkpoint and masked domain",
    )
    formats.add_argument(
        "--adaptive-settings",
        type=Path,
        help="read a sealed adaptive policy with these settings",
    )
    parser.add_argument("--max-atoms", type=int, default=_MAX_ATOMS)
    parser.add_argument("--max-expansions", type=int, default=_MAX_EXPANSIONS)
    parser.add_argument(
        "--at-or-below",
        type=_rational_argument,
        help="probability at or below a return",
    )
    parser.add_argument(
        "--lower-tail",
        type=_rational_argument,
        help="lower quantile and mean for a probability mass such as 1/20",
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
        report = policy_return_distribution(
            policy, max_atoms=options.max_atoms, max_expansions=options.max_expansions
        )
        document = report.to_dict()
        if options.at_or_below is not None:
            document["probability_at_or_below"] = {
                "threshold": str(options.at_or_below),
                "probability": str(report.probability_at_or_below(options.at_or_below)),
            }
        if options.lower_tail is not None:
            document["lower_tail"] = report.lower_tail(options.lower_tail).to_dict()
        print(encode(document))
    except (OSError, ValueError) as error:
        print(f"ldp policy return distribution: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
