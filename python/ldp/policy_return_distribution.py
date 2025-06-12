"""Compute the exact discounted return distribution for a small finite model."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import starmap
from typing import TypeAlias

from .policy import CategoricalPolicy, PolicyDistribution, Transition
from .policy_moments import _action_weights
from .values import FormatError, integer

_MAX_ATOMS = 4_096
_MAX_EXPANSIONS = 262_144
_MAX_RATIONAL_BITS = 4_096
_ZERO = Fraction(0)
_ONE = Fraction(1)

_Mass: TypeAlias = dict[Fraction, Fraction]
_Frontier: TypeAlias = dict[str, _Mass]


@dataclass(frozen=True, slots=True)
class ReturnAtom:
    """A possible modeled return and its exact probability."""

    value: Fraction
    probability: Fraction

    def to_dict(self) -> dict[str, str]:
        return {"return": str(self.value), "probability": str(self.probability)}


@dataclass(frozen=True, slots=True)
class PolicyReturnDistribution:
    """An ordered probability mass function for one modeled episode's return."""

    policy_fingerprint: str
    environment_fingerprint: str
    horizon: int
    atoms: tuple[ReturnAtom, ...]
    outcome_expansions: int
    peak_atoms: int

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
    policy: PolicyDistribution,
    active: _Frontier,
    completed: _Mass,
    budget: _Budget,
    *,
    factor: Fraction,
    final: bool,
) -> _Frontier:
    following: _Frontier = {}
    for state, mass in active.items():
        probabilities = _action_weights(policy, state)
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
    policy: CategoricalPolicy | PolicyDistribution,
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
    active: _Frontier = {environment.initial: {_ZERO: _ONE}}
    completed: _Mass = {}
    budget = _Budget(capacity, expansions)
    discount = Fraction(environment.discount)
    factor = _ONE
    horizon = environment.horizon if discount else 1
    peak_atoms = 1
    for step in range(horizon):
        budget.remaining_atoms = capacity - len(completed)
        active = _advance(
            distribution,
            active,
            completed,
            budget,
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
        environment.horizon,
        tuple(starmap(ReturnAtom, sorted(completed.items()))),
        expansions - budget.remaining_expansions,
        peak_atoms,
    )
