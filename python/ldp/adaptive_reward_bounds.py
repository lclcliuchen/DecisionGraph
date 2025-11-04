"""Bound the return difference between two fixed plans under reward changes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TypeAlias

from .adaptive import _MAX_STATE_STEPS, _MAX_TRANSITION_TERMS
from .adaptive_rollouts import AdaptiveRolloutPolicy, _load_policy
from .experiment import ReplayMismatch
from .formats import document_hash, encode
from .policy_return_distribution import _rational_argument, _weighted_edges
from .records import write_document
from .values import FormatError, integer

_MAX_COMBINED_STATES = 2 * _MAX_STATE_STEPS
_MAX_COMBINED_TERMS = 2 * _MAX_TRANSITION_TERMS
_MAX_REWARD_FIELDS = 16_384
_MAX_ROW_BYTES = 16 * 1024 * 1024
_MAX_RATIONAL_BITS = 4_096
_ZERO = Fraction(0)
_RewardField: TypeAlias = tuple[str, str, int]


def _bounded(value: Fraction) -> Fraction:
    if (
        max(value.numerator.bit_length(), value.denominator.bit_length())
        > _MAX_RATIONAL_BITS
    ):
        raise FormatError(
            f"adaptive reward bounds exceed the {_MAX_RATIONAL_BITS:,}-bit rational limit"
        )
    return value


def _radius(value: Fraction | float) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, int, float)):
        raise FormatError("reward radius must be a finite number or fraction")
    try:
        exact = Fraction(value)
    except (OverflowError, ValueError) as error:
        raise FormatError(
            "reward radius must be a finite number or fraction"
        ) from error
    if exact < 0:
        raise FormatError("reward radius must be nonnegative")
    return _bounded(exact)


@dataclass(slots=True)
class _Exposure:
    state_limit: int
    transition_limit: int
    coefficients: dict[_RewardField, Fraction] = field(default_factory=dict)
    state_steps: int = 0
    transition_terms: int = 0

    def credit(self, position: _RewardField, change: Fraction) -> None:
        previous = self.coefficients.get(position)
        if previous is None and len(self.coefficients) >= _MAX_REWARD_FIELDS:
            raise FormatError(
                f"adaptive reward bounds exceed {_MAX_REWARD_FIELDS:,} reward fields"
            )
        total = _bounded((_ZERO if previous is None else previous) + change)
        if total:
            self.coefficients[position] = total
        else:
            self.coefficients.pop(position, None)

    def arrive(
        self, state: str, mass: Fraction, following: dict[str, Fraction]
    ) -> None:
        if (
            state not in following
            and self.state_steps + len(following) >= self.state_limit
        ):
            raise FormatError("adaptive reward bounds exceed the state step limit")
        following[state] = _bounded(following.get(state, _ZERO) + mass)


def _accumulate(policy: AdaptiveRolloutPolicy, sign: int, exposure: _Exposure) -> None:
    environment = policy.environment
    discount = Fraction(environment.discount)
    horizon = policy.plan.horizon if discount else 1
    frontier = {environment.initial: Fraction(1)}
    factor = Fraction(sign)
    for step in range(horizon):
        exposure.state_steps += len(frontier)
        if exposure.state_steps > exposure.state_limit:
            raise FormatError("adaptive reward bounds exceed the state step limit")
        following: dict[str, Fraction] | None = {} if step + 1 < horizon else None
        for state, mass in sorted(frontier.items()):
            action = policy.plan.action(state, step)
            actions = environment.states[state].actions
            exposure.transition_terms += len(actions[action])
            if exposure.transition_terms > exposure.transition_limit:
                raise FormatError(
                    "adaptive reward bounds exceed the transition term limit"
                )
            for ordinal, (edge, probability) in enumerate(
                _weighted_edges(actions, {action: 1.0})
            ):
                branch = _bounded(mass * probability)
                exposure.credit((state, action, ordinal), _bounded(factor * branch))
                if following is not None and edge.next_state is not None:
                    exposure.arrive(edge.next_state, branch, following)
        if not following:
            break
        frontier = following
        factor = _bounded(factor * discount)


def _evaluate(
    policy: AdaptiveRolloutPolicy, exposure: _Exposure, radius: Fraction
) -> dict[str, object]:
    nominal = sensitivity = _ZERO
    rows = []
    row_bytes = 0
    for (state, action, outcome), coefficient in sorted(exposure.coefficients.items()):
        reward = policy.environment.states[state].actions[action][outcome].reward
        nominal = _bounded(nominal + _bounded(coefficient * Fraction(reward)))
        sensitivity = _bounded(sensitivity + abs(coefficient))
        row = {
            "state": state,
            "action": action,
            "outcome": outcome,
            "discounted_visit_change": str(coefficient),
        }
        row_bytes += len(encode(row)) + 1
        if row_bytes > _MAX_ROW_BYTES:
            raise FormatError(
                f"adaptive reward coefficient rows exceed {_MAX_ROW_BYTES:,} bytes"
            )
        rows.append(row)
    width = _bounded(radius * sensitivity)
    return {
        "reward_radius": str(radius),
        "nominal_expected_change": str(nominal),
        "lower_expected_change": str(_bounded(nominal - width)),
        "upper_expected_change": str(_bounded(nominal + width)),
        "absolute_coefficient_sum": str(sensitivity),
        "coefficients": rows,
    }


def adaptive_reward_bounds(
    baseline: AdaptiveRolloutPolicy,
    candidate: AdaptiveRolloutPolicy,
    *,
    reward_radius: Fraction | float,
    max_state_steps: int = _MAX_COMBINED_STATES,
    max_transition_terms: int = _MAX_COMBINED_TERMS,
) -> dict[str, object]:
    """Bound candidate-minus-baseline expected return for shared reward intervals."""
    radius = _radius(reward_radius)
    state_limit = integer(
        max_state_steps,
        "adaptive reward bound state step limit",
        1,
        _MAX_COMBINED_STATES,
    )
    term_limit = integer(
        max_transition_terms,
        "adaptive reward bound transition limit",
        1,
        _MAX_COMBINED_TERMS,
    )
    if baseline.environment.fingerprint != candidate.environment.fingerprint:
        raise ReplayMismatch("adaptive plans have different environment fingerprints")
    horizon = baseline.plan.horizon
    if horizon != candidate.plan.horizon:
        raise ReplayMismatch("adaptive plans have different effective horizons")

    exposure = _Exposure(state_limit, term_limit)
    _accumulate(baseline, -1, exposure)
    _accumulate(candidate, 1, exposure)
    return {
        "schema": "ldp.adaptive-reward-bounds.v2",
        "environment_sha256": baseline.environment.fingerprint,
        "baseline_policy_sha256": baseline.fingerprint,
        "candidate_policy_sha256": candidate.fingerprint,
        "horizon": horizon,
        "state_steps": exposure.state_steps,
        "transition_terms": exposure.transition_terms,
        **_evaluate(baseline, exposure, radius),
    }


def _run(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _protect_inputs, _read_bounded_json

    environment = options.environment
    baseline = (options.baseline_settings, options.baseline_plan)
    candidate = (options.candidate_settings, options.candidate_plan)
    if options.report is not None:
        _protect_inputs(options.report, environment, *baseline, *candidate)
    report = adaptive_reward_bounds(
        _load_policy(environment, *baseline),
        _load_policy(environment, *candidate),
        reward_radius=options.reward_radius,
        max_state_steps=options.max_state_steps,
        max_transition_terms=options.max_transition_terms,
    )
    if options.report is not None or options.verify_report is not None:
        sealed = {**report, "sha256": document_hash(report)}
        if options.report is not None:
            write_document(options.report, sealed)
        else:
            saved = _read_bounded_json(
                options.verify_report, label="adaptive reward bounds report"
            )
            if encode(saved) != encode(sealed):
                raise ReplayMismatch(
                    "adaptive reward bounds report differs from verified inputs"
                )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ldp.adaptive_reward_bounds", description=__doc__
    )
    for name in (
        "environment",
        "baseline_settings",
        "baseline_plan",
        "candidate_settings",
        "candidate_plan",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reward-radius", type=_rational_argument, required=True)
    parser.add_argument("--max-state-steps", type=int, default=_MAX_COMBINED_STATES)
    parser.add_argument("--max-transition-terms", type=int, default=_MAX_COMBINED_TERMS)
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument(
        "--report", type=Path, help="save a sealed reward bounds report"
    )
    reports.add_argument(
        "--verify-report", type=Path, help="recompute and check a saved report"
    )
    options = parser.parse_args(argv)
    try:
        print(encode(_run(options)))
    except (OSError, ValueError) as error:
        print(f"ldp adaptive reward bounds: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
