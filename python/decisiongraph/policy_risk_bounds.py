"""Bound modeled return probabilities with directed grid rounding."""

from __future__ import annotations

import argparse
import sys
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from pathlib import Path
from typing import TypeAlias

from .formats import encode
from .policy import CategoricalPolicy
from .policy_moments import (
    _load_return_policy,
    _policy_horizon,
    _return_action_weights,
    _ReturnPolicy,
)
from .policy_return_distribution import (
    _MAX_ATOMS,
    _MAX_EXPANSIONS,
    _MAX_RATIONAL_BITS,
    _ONE,
    _ZERO,
    _Budget,
    _limited,
    _rational,
    _rational_argument,
    _weighted_edges,
)
from .values import FormatError, integer

_Interval: TypeAlias = tuple[int, int]
_Intervals: TypeAlias = dict[_Interval, Fraction]
_Frontier: TypeAlias = dict[str, _Intervals]
_MAX_THRESHOLDS = 256


@dataclass(frozen=True, slots=True)
class ReturnCDFBounds:
    """Probability bounds for a discounted return at or below a threshold."""

    policy_fingerprint: str
    environment_fingerprint: str
    horizon: int
    threshold: Fraction
    grid_step: Fraction
    lower_probability: Fraction
    upper_probability: Fraction
    known_above_probability: Fraction
    unresolved_probability: Fraction
    outcome_expansions: int
    peak_atoms: int

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "decisiongraph.policy-return-cdf-bounds.v2",
            "policy_sha256": self.policy_fingerprint,
            "environment_sha256": self.environment_fingerprint,
            "horizon": self.horizon,
            "threshold": str(self.threshold),
            "grid_step": str(self.grid_step),
            "lower_probability": str(self.lower_probability),
            "upper_probability": str(self.upper_probability),
            "known_above_probability": str(self.known_above_probability),
            "unresolved_probability": str(self.unresolved_probability),
            "outcome_expansions": self.outcome_expansions,
            "peak_atoms": self.peak_atoms,
        }


@dataclass(slots=True)
class _ThresholdMass:
    cutoff: int
    at_or_below: Fraction = _ZERO
    above: Fraction = _ZERO
    unresolved: Fraction = _ZERO

    def record(self, interval: _Interval, weight: Fraction) -> None:
        lower, upper = interval
        if upper <= self.cutoff:
            self.at_or_below = _limited(self.at_or_below + weight)
        elif lower > self.cutoff:
            self.above = _limited(self.above + weight)
        else:
            self.unresolved = _limited(self.unresolved + weight)


@dataclass(slots=True)
class _CutoffTotals:
    cutoffs: tuple[int, ...]
    certain_starts: list[Fraction]
    possible_starts: list[Fraction]

    def record(self, interval: _Interval, weight: Fraction) -> None:
        lower, upper = interval
        certain = bisect_left(self.cutoffs, upper)
        possible = bisect_left(self.cutoffs, lower)
        if certain < len(self.cutoffs):
            self.certain_starts[certain] = _limited(
                self.certain_starts[certain] + weight
            )
        if possible < len(self.cutoffs):
            self.possible_starts[possible] = _limited(
                self.possible_starts[possible] + weight
            )

    def totals(self) -> dict[int, _ThresholdMass]:
        results = {}
        lower = upper = _ZERO
        for cutoff, certain, possible in zip(
            self.cutoffs, self.certain_starts, self.possible_starts, strict=True
        ):
            lower = _limited(lower + certain)
            upper = _limited(upper + possible)
            results[cutoff] = _ThresholdMass(
                cutoff, lower, _limited(_ONE - upper), _limited(upper - lower)
            )
        return results


def _round_shift(scaled_reward: Fraction) -> _Interval:
    quotient, remainder = divmod(scaled_reward.numerator, scaled_reward.denominator)
    return quotient, quotient + bool(remainder)


def _move_mass(
    current: _Intervals,
    target: _Intervals | None,
    shift: _Interval,
    transition_weight: Fraction,
    cutoff: _ThresholdMass | _CutoffTotals,
    budget: _Budget,
) -> None:
    for (lower, upper), probability in current.items():
        interval = lower + shift[0], upper + shift[1]
        if max(interval[0].bit_length(), interval[1].bit_length()) > _MAX_RATIONAL_BITS:
            raise FormatError(
                "return CDF interval exceeds the rational precision limit"
            )
        weight = _limited(probability * transition_weight)
        if target is None:
            cutoff.record(interval, weight)
            continue
        existing = target.get(interval)
        if existing is None:
            if budget.remaining_atoms == 0:
                raise FormatError("return CDF bounds exceed the atom limit")
            budget.remaining_atoms -= 1
            existing = _ZERO
        target[interval] = _limited(existing + weight)


def _advance(
    policy: _ReturnPolicy,
    active: _Frontier,
    cutoff: _ThresholdMass | _CutoffTotals,
    budget: _Budget,
    *,
    step: int,
    grid_factor: Fraction,
    final: bool,
) -> _Frontier:
    following: _Frontier = {}
    for state, intervals in active.items():
        probabilities = _return_action_weights(policy, state, step)
        actions = policy.environment.states[state].actions
        budget.remaining_expansions -= len(intervals) * sum(
            len(actions[action]) for action in probabilities
        )
        if budget.remaining_expansions < 0:
            raise FormatError("return CDF bounds exceed the expansion limit")
        for edge, weight in _weighted_edges(actions, probabilities):
            target = (
                None
                if final or edge.next_state is None
                else following.setdefault(edge.next_state, {})
            )
            shift = _round_shift(_limited(grid_factor * Fraction(edge.reward)))
            _move_mass(intervals, target, shift, weight, cutoff, budget)
    return following


def _grid_limits(
    grid_step: Fraction | float, max_atoms: int, max_expansions: int
) -> tuple[Fraction, int, int]:
    width = _rational(grid_step, "return grid step")
    if width <= 0:
        raise FormatError("return grid step must be positive")
    capacity = integer(max_atoms, "return CDF atom limit", 1, _MAX_ATOMS)
    expansions = integer(
        max_expansions, "return CDF expansion limit", 1, _MAX_EXPANSIONS
    )
    return width, capacity, expansions


def _grid_cutoff(boundary: Fraction, width: Fraction) -> int:
    units = _limited(boundary / width)
    return units.numerator // units.denominator


def _traverse(
    distribution: _ReturnPolicy,
    width: Fraction,
    capacity: int,
    expansions: int,
    cutoff: _ThresholdMass | _CutoffTotals,
) -> tuple[int, int]:
    environment = distribution.environment
    discount = Fraction(environment.discount)
    horizon = _policy_horizon(distribution) if discount else 1
    factor = _ONE
    active: _Frontier = {environment.initial: {(0, 0): _ONE}}
    budget = _Budget(capacity, expansions)
    peak_atoms = 1
    for step in range(horizon):
        budget.remaining_atoms = capacity
        active = _advance(
            distribution,
            active,
            cutoff,
            budget,
            step=step,
            grid_factor=_limited(factor / width),
            final=step == horizon - 1,
        )
        peak_atoms = max(peak_atoms, capacity - budget.remaining_atoms)
        if not active:
            break
        factor = _limited(factor * discount)
    return expansions - budget.remaining_expansions, peak_atoms


def _report(
    distribution: _ReturnPolicy,
    boundary: Fraction,
    width: Fraction,
    cutoff: _ThresholdMass,
    work: tuple[int, int],
) -> ReturnCDFBounds:
    return ReturnCDFBounds(
        distribution.fingerprint,
        distribution.environment.fingerprint,
        _policy_horizon(distribution),
        boundary,
        width,
        cutoff.at_or_below,
        _limited(cutoff.at_or_below + cutoff.unresolved),
        cutoff.above,
        cutoff.unresolved,
        *work,
    )


def bound_return_cdf(
    policy: CategoricalPolicy | _ReturnPolicy,
    threshold: Fraction | float,
    *,
    grid_step: Fraction | float,
    max_atoms: int = _MAX_ATOMS,
    max_expansions: int = _MAX_EXPANSIONS,
) -> ReturnCDFBounds:
    """Bound the inclusive modeled return probability using exact path masses."""
    boundary = _rational(threshold, "return threshold")
    width, capacity, expansions = _grid_limits(grid_step, max_atoms, max_expansions)
    cutoff = _ThresholdMass(_grid_cutoff(boundary, width))
    distribution = (
        policy._distribution if isinstance(policy, CategoricalPolicy) else policy
    )
    work = _traverse(distribution, width, capacity, expansions, cutoff)
    return _report(distribution, boundary, width, cutoff, work)


def bound_return_cdf_many(
    policy: CategoricalPolicy | _ReturnPolicy,
    thresholds: Iterable[Fraction | float],
    *,
    grid_step: Fraction | float,
    max_atoms: int = _MAX_ATOMS,
    max_expansions: int = _MAX_EXPANSIONS,
) -> tuple[ReturnCDFBounds, ...]:
    """Bound several inclusive return probabilities in one traversal."""
    requested = tuple(
        _rational(threshold, "return threshold")
        for threshold in islice(thresholds, _MAX_THRESHOLDS + 1)
    )
    if not 1 <= len(requested) <= _MAX_THRESHOLDS:
        raise FormatError(
            f"return CDF requires between 1 and {_MAX_THRESHOLDS} thresholds"
        )
    width, capacity, expansions = _grid_limits(grid_step, max_atoms, max_expansions)
    units = tuple(_grid_cutoff(boundary, width) for boundary in requested)
    cutoffs = tuple(sorted(set(units)))
    recorder = _CutoffTotals(cutoffs, [_ZERO] * len(cutoffs), [_ZERO] * len(cutoffs))
    distribution = (
        policy._distribution if isinstance(policy, CategoricalPolicy) else policy
    )
    work = _traverse(distribution, width, capacity, expansions, recorder)
    totals = recorder.totals()
    return tuple(
        _report(distribution, boundary, width, totals[cutoff], work)
        for boundary, cutoff in zip(requested, units, strict=True)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m decisiongraph.policy_risk_bounds", description=__doc__
    )
    parser.add_argument(
        "policy",
        type=Path,
        help="policy graph, neural checkpoint, or sealed adaptive report",
    )
    parser.add_argument(
        "environment", type=Path, help="local environment or rollout domain"
    )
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
    parser.add_argument(
        "--threshold",
        type=_rational_argument,
        action="append",
        required=True,
        help="inclusive return threshold, repeat for several bounds",
    )
    parser.add_argument(
        "--grid-step",
        type=_rational_argument,
        required=True,
        help="positive return spacing such as 1/8",
    )
    parser.add_argument("--max-atoms", type=int, default=_MAX_ATOMS)
    parser.add_argument("--max-expansions", type=int, default=_MAX_EXPANSIONS)
    options = parser.parse_args(argv)
    try:
        policy = _load_return_policy(
            options.policy,
            options.environment,
            neural=options.neural,
            use_domain=options.neural_domain,
            adaptive_settings=options.adaptive_settings,
        )
        limits = {
            "grid_step": options.grid_step,
            "max_atoms": options.max_atoms,
            "max_expansions": options.max_expansions,
        }
        if len(options.threshold) == 1:
            document = bound_return_cdf(
                policy, options.threshold[0], **limits
            ).to_dict()
        else:
            reports = bound_return_cdf_many(policy, options.threshold, **limits)
            document = {
                "schema": "decisiongraph.policy-return-cdf-reports.v2",
                "reports": [item.to_dict() for item in reports],
            }
        print(encode(document))
    except (OSError, ValueError) as error:
        print(f"decisiongraph policy risk bounds: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
