"""Bound the return difference between two fixed plans under reward changes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .adaptive import _MAX_STATE_STEPS, _MAX_TRANSITION_TERMS
from .adaptive_rollouts import AdaptiveRolloutPolicy, _load_policy
from .experiment import ReplayMismatch
from .formats import document_hash, encode, fields
from .policy import PolicyEnvironment
from .policy_return_distribution import _rational_argument, _weighted_edges
from .records import write_document
from .reward_intervals import _MAX_REWARD_FIELDS, RewardChangeIntervals, RewardField
from .values import FormatError, integer

_MAX_COMBINED_STATES = 2 * _MAX_STATE_STEPS
_MAX_COMBINED_TERMS = 2 * _MAX_TRANSITION_TERMS
_MAX_ROW_BYTES = 16 * 1024 * 1024
_MAX_QUERIES = 64
_QUERY_SCHEMA = "decisiongraph.adaptive-reward-queries.v2"
_MAX_RATIONAL_BITS = 4_096
_ZERO = Fraction(0)


def _bounded(value: Fraction) -> Fraction:
    if (
        max(value.numerator.bit_length(), value.denominator.bit_length())
        > _MAX_RATIONAL_BITS
    ):
        raise FormatError(
            f"adaptive reward bounds exceed the {_MAX_RATIONAL_BITS:,}-bit rational limit"
        )
    return value


def _radius(value: Fraction | float, *, label: str = "reward radius") -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, int, float)):
        raise FormatError(f"{label} must be a finite number or fraction")
    try:
        exact = Fraction(value)
    except (OverflowError, ValueError) as error:
        raise FormatError(f"{label} must be a finite number or fraction") from error
    if exact < 0:
        raise FormatError(f"{label} must be nonnegative")
    return _bounded(exact)


@dataclass(slots=True)
class _Exposure:
    state_limit: int
    transition_limit: int
    coefficients: dict[RewardField, Fraction] = field(default_factory=dict)
    state_steps: int = 0
    transition_terms: int = 0

    def credit(self, position: RewardField, change: Fraction) -> None:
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


def _reward_witness(changes: dict[RewardField, Fraction]) -> dict[str, object]:
    used = _ZERO
    rows = []
    row_bytes = 0
    for (state, action, outcome), change in sorted(changes.items()):
        row = {
            "state": state,
            "action": action,
            "outcome": outcome,
            "reward_change": str(change),
        }
        row_bytes += len(encode(row)) + 1
        if row_bytes > _MAX_ROW_BYTES:
            raise FormatError(
                f"adaptive reward budget witness rows exceed {_MAX_ROW_BYTES:,} bytes"
            )
        rows.append(row)
        used = _bounded(used + abs(change))
    return {"used_reward_budget": str(used), "changes": rows}


def _budget_endpoint(
    order: Sequence[tuple[RewardField, Fraction]],
    bounds: dict[RewardField, tuple[Fraction, Fraction]],
    initial: dict[RewardField, Fraction],
    remaining: Fraction,
    direction: int,
) -> tuple[Fraction, dict[str, object]]:
    changes = initial.copy()
    score = _ZERO
    for position, coefficient in order:
        start = changes.get(position, _ZERO)
        lower, upper = bounds[position]
        end = upper if direction * coefficient > 0 else lower
        spend = _bounded(min(remaining, abs(end) - abs(start)))
        if spend:
            start = _bounded(start + (spend if end > start else -spend))
            remaining = _bounded(remaining - spend)
            changes[position] = start
        score = _bounded(score + _bounded(coefficient * start))
    return score, _reward_witness(changes)


def _budget_offsets(
    coefficients: dict[RewardField, Fraction],
    overrides: dict[RewardField, tuple[Fraction, Fraction]],
    uniform: tuple[Fraction, Fraction],
    budget: Fraction,
) -> tuple[Fraction, Fraction, dict[str, object]]:
    initial = {}
    required = _ZERO
    for position, (lower, upper) in overrides.items():
        nearest = max(lower, min(_ZERO, upper))
        if nearest:
            initial[position] = nearest
            required = _bounded(required + abs(nearest))
    if required > budget:
        raise FormatError(
            "total reward budget is below the required interval adjustments"
        )
    remaining = _bounded(budget - required)
    # Each extra unit of change contributes the absolute coefficient to its endpoint.
    order = sorted(coefficients.items(), key=lambda item: (-abs(item[1]), item[0]))
    bounds = {position: overrides.get(position, uniform) for position in coefficients}
    lower, lower_witness = _budget_endpoint(order, bounds, initial, remaining, -1)
    upper, upper_witness = _budget_endpoint(order, bounds, initial, remaining, 1)
    return (
        lower,
        upper,
        {
            "total_reward_budget": str(budget),
            "required_reward_budget": str(required),
            "lower_witness": lower_witness,
            "upper_witness": upper_witness,
        },
    )


@dataclass(frozen=True, slots=True)
class RewardBoundQuery:
    """Reward changes to evaluate against a fixed pair of plans."""

    reward_radius: Fraction | float
    reward_intervals: RewardChangeIntervals | None = None
    total_reward_budget: Fraction | float | None = None

    @classmethod
    def from_dict(cls, raw: object) -> RewardBoundQuery:
        value = fields(
            raw,
            "reward bound query",
            required={"reward_radius"},
            optional={"reward_intervals", "total_reward_budget"},
        )
        radius = _query_fraction(value["reward_radius"], "reward radius")
        intervals = (
            RewardChangeIntervals.from_dict(value["reward_intervals"])
            if "reward_intervals" in value
            else None
        )
        budget = (
            _query_fraction(value["total_reward_budget"], "total reward budget")
            if "total_reward_budget" in value
            else None
        )
        return cls(radius, intervals, budget)


def _query_fraction(raw: object, label: str) -> Fraction:
    if not isinstance(raw, str):
        raise FormatError(f"{label} must be a fraction string")
    try:
        return _rational_argument(raw)
    except argparse.ArgumentTypeError as error:
        raise FormatError(f"{label} must be a bounded fraction string") from error


def _query_document(raw: object) -> tuple[RewardBoundQuery, ...]:
    document = fields(raw, "reward bound queries", required={"schema", "queries"})
    if document["schema"] != _QUERY_SCHEMA:
        raise FormatError(f"reward bound query schema must be {_QUERY_SCHEMA!r}")
    entries = document["queries"]
    if not isinstance(entries, list):
        raise FormatError("reward bound queries must be an array")
    integer(len(entries), "adaptive reward bound query count", 1, _MAX_QUERIES)
    queries = []
    for ordinal, raw_query in enumerate(entries, 1):
        try:
            queries.append(RewardBoundQuery.from_dict(raw_query))
        except FormatError as error:
            raise FormatError(f"reward bound query {ordinal}: {error}") from error
    return tuple(queries)


@dataclass(frozen=True, slots=True)
class _RewardModel:
    coefficients: dict[RewardField, Fraction]
    rows: list[dict[str, object]]
    nominal: Fraction
    sensitivity: Fraction
    state_steps: int
    transition_terms: int


@dataclass(frozen=True, slots=True)
class _PreparedQuery:
    radius: Fraction
    overrides: dict[RewardField, tuple[Fraction, Fraction]] | None
    budget: Fraction | None
    binding: dict[str, object]


def _summarize_exposure(
    policy: AdaptiveRolloutPolicy, exposure: _Exposure
) -> _RewardModel:
    nominal = sensitivity = _ZERO
    rows: list[dict[str, object]] = []
    row_bytes = 0
    coefficients = dict(sorted(exposure.coefficients.items()))
    for (state, action, outcome), coefficient in coefficients.items():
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
    return _RewardModel(
        coefficients,
        rows,
        nominal,
        sensitivity,
        exposure.state_steps,
        exposure.transition_terms,
    )


def _prepare_query(
    query: RewardBoundQuery, environment: PolicyEnvironment
) -> _PreparedQuery:
    radius = _radius(query.reward_radius)
    budget = (
        None
        if query.total_reward_budget is None
        else _radius(query.total_reward_budget, label="total reward budget")
    )
    specified = query.reward_intervals
    if specified is None:
        return _PreparedQuery(radius, None, budget, {})
    if not isinstance(specified, RewardChangeIntervals):
        raise FormatError("reward_intervals must be a RewardChangeIntervals document")
    overrides = specified.resolve(environment)
    return _PreparedQuery(
        radius,
        overrides,
        budget,
        {
            "reward_intervals_sha256": specified.fingerprint,
            "reward_interval_fields": len(overrides),
        },
    )


def _evaluate(model: _RewardModel, query: _PreparedQuery) -> dict[str, object]:
    radius, overrides, budget = query.radius, query.overrides, query.budget
    uniform = (-radius, radius)
    budget_report: dict[str, object] = {}
    if budget is not None:
        lower_change, upper_change, budget_report = _budget_offsets(
            model.coefficients, overrides or {}, uniform, budget
        )
    elif overrides is None:
        width = _bounded(radius * model.sensitivity)
        lower_change, upper_change = -width, width
    else:
        lower_change = upper_change = _ZERO
        for position, coefficient in model.coefficients.items():
            lower, upper = overrides.get(position, uniform)
            first, last = _bounded(coefficient * lower), _bounded(coefficient * upper)
            lower_change = _bounded(lower_change + min(first, last))
            upper_change = _bounded(upper_change + max(first, last))
    return {
        "reward_radius": str(radius),
        "lower_expected_change": str(_bounded(model.nominal + lower_change)),
        "upper_expected_change": str(_bounded(model.nominal + upper_change)),
        **query.binding,
        **budget_report,
    }


def _build_model(
    baseline: AdaptiveRolloutPolicy,
    candidate: AdaptiveRolloutPolicy,
    *,
    max_state_steps: int,
    max_transition_terms: int,
) -> _RewardModel:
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
    if baseline.plan.horizon != candidate.plan.horizon:
        raise ReplayMismatch("adaptive plans have different effective horizons")
    exposure = _Exposure(state_limit, term_limit)
    _accumulate(baseline, -1, exposure)
    _accumulate(candidate, 1, exposure)
    return _summarize_exposure(baseline, exposure)


def _model_binding(
    baseline: AdaptiveRolloutPolicy,
    candidate: AdaptiveRolloutPolicy,
    model: _RewardModel,
) -> dict[str, object]:
    return {
        "environment_sha256": baseline.environment.fingerprint,
        "baseline_policy_sha256": baseline.fingerprint,
        "candidate_policy_sha256": candidate.fingerprint,
        "horizon": baseline.plan.horizon,
        "state_steps": model.state_steps,
        "transition_terms": model.transition_terms,
        "nominal_expected_change": str(model.nominal),
        "absolute_coefficient_sum": str(model.sensitivity),
        "coefficients": model.rows,
    }


def adaptive_reward_bounds(
    baseline: AdaptiveRolloutPolicy,
    candidate: AdaptiveRolloutPolicy,
    *,
    reward_radius: Fraction | float,
    reward_intervals: RewardChangeIntervals | None = None,
    total_reward_budget: Fraction | float | None = None,
    max_state_steps: int = _MAX_COMBINED_STATES,
    max_transition_terms: int = _MAX_COMBINED_TERMS,
) -> dict[str, object]:
    """Bound candidate-minus-baseline expected return for shared reward intervals."""
    query = _prepare_query(
        RewardBoundQuery(reward_radius, reward_intervals, total_reward_budget),
        baseline.environment,
    )
    model = _build_model(
        baseline,
        candidate,
        max_state_steps=max_state_steps,
        max_transition_terms=max_transition_terms,
    )
    return {
        "schema": "decisiongraph.adaptive-reward-bounds.v2",
        **_model_binding(baseline, candidate, model),
        **_evaluate(model, query),
    }


def adaptive_reward_bounds_many(
    baseline: AdaptiveRolloutPolicy,
    candidate: AdaptiveRolloutPolicy,
    queries: Sequence[RewardBoundQuery],
    *,
    max_state_steps: int = _MAX_COMBINED_STATES,
    max_transition_terms: int = _MAX_COMBINED_TERMS,
) -> dict[str, object]:
    """Evaluate ordered reward queries using one discounted exposure calculation."""
    integer(len(queries), "adaptive reward bound query count", 1, _MAX_QUERIES)
    model = _build_model(
        baseline,
        candidate,
        max_state_steps=max_state_steps,
        max_transition_terms=max_transition_terms,
    )
    rows = []
    row_bytes = 0
    for ordinal, query in enumerate(queries, 1):
        if not isinstance(query, RewardBoundQuery):
            raise FormatError(
                f"reward bound query {ordinal} must be a RewardBoundQuery"
            )
        try:
            result = _evaluate(model, _prepare_query(query, baseline.environment))
        except FormatError as error:
            raise FormatError(f"reward bound query {ordinal}: {error}") from error
        row_bytes += len(encode(result)) + 1
        if row_bytes > _MAX_ROW_BYTES:
            raise FormatError(
                f"adaptive reward bound query rows exceed {_MAX_ROW_BYTES:,} bytes"
            )
        rows.append(result)
    return {
        "schema": "decisiongraph.adaptive-reward-bounds-queries.v2",
        **_model_binding(baseline, candidate, model),
        "queries": rows,
    }


def _run(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _MAX_TOOL_DOCUMENT_BYTES, _protect_inputs, _read_bounded_json

    environment = options.environment
    baseline = (options.baseline_settings, options.baseline_plan)
    candidate = (options.candidate_settings, options.candidate_plan)
    intervals_path = options.reward_intervals
    queries_path = options.queries
    if options.report is not None:
        inputs = tuple(
            path for path in (intervals_path, queries_path) if path is not None
        )
        _protect_inputs(options.report, environment, *baseline, *candidate, *inputs)
    if queries_path is not None:
        queries = _query_document(
            _read_bounded_json(queries_path, label="reward bound queries")
        )
        report = adaptive_reward_bounds_many(
            _load_policy(environment, *baseline),
            _load_policy(environment, *candidate),
            queries,
            max_state_steps=options.max_state_steps,
            max_transition_terms=options.max_transition_terms,
        )
    else:
        intervals = (
            None
            if intervals_path is None
            else RewardChangeIntervals.from_dict(
                _read_bounded_json(intervals_path, label="reward change intervals")
            )
        )
        report = adaptive_reward_bounds(
            _load_policy(environment, *baseline),
            _load_policy(environment, *candidate),
            reward_radius=options.reward_radius,
            reward_intervals=intervals,
            total_reward_budget=options.total_reward_budget,
            max_state_steps=options.max_state_steps,
            max_transition_terms=options.max_transition_terms,
        )
    if options.report is not None or options.verify_report is not None:
        sealed = {**report, "sha256": document_hash(report)}
        if options.report is not None:
            if len(encode(sealed)) + 1 > _MAX_TOOL_DOCUMENT_BYTES:
                raise FormatError(
                    f"adaptive reward bounds report exceeds {_MAX_TOOL_DOCUMENT_BYTES:,} bytes"
                )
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
        prog="python -m decisiongraph.adaptive_reward_bounds", description=__doc__
    )
    for name in (
        "environment",
        "baseline_settings",
        "baseline_plan",
        "candidate_settings",
        "candidate_plan",
    ):
        parser.add_argument(name, type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reward-radius", type=_rational_argument)
    inputs.add_argument(
        "--queries",
        type=Path,
        help="evaluate ordered reward queries from a local JSON document",
    )
    parser.add_argument(
        "--reward-intervals",
        type=Path,
        help="override the radius for selected reward fields",
    )
    parser.add_argument("--max-state-steps", type=int, default=_MAX_COMBINED_STATES)
    parser.add_argument("--max-transition-terms", type=int, default=_MAX_COMBINED_TERMS)
    parser.add_argument(
        "--total-reward-budget",
        type=_rational_argument,
        help="cap the sum of absolute reward changes",
    )
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument(
        "--report", type=Path, help="save a sealed reward bounds report"
    )
    reports.add_argument(
        "--verify-report", type=Path, help="recompute and check a saved report"
    )
    options = parser.parse_args(argv)
    if options.queries is not None and (
        options.reward_intervals is not None or options.total_reward_budget is not None
    ):
        parser.error(
            "--reward-intervals and --total-reward-budget require --reward-radius"
        )
    try:
        print(encode(_run(options)))
    except (OSError, ValueError) as error:
        print(f"decisiongraph adaptive reward bounds: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
