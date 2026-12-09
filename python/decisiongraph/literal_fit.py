"""Fit bounded numeric graph literals against labeled local cases."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from itertools import islice
from types import MappingProxyType
from typing import Any

from .decision import DecisionGraph, EvaluationError, _with_literals
from .experiment import ReplayMismatchError
from .formats import encode, fields
from .gradients import EvaluatedGradient, ReverseGradient, _literal_values
from .literal_fit_objective import (
    _FitLoss,
    _FitMeasurement,
    _FitObjective,
    _loss_for_output,
    _LossInput,
    _measure_loss,
    _output_details,
    _OutputScore,
    _parse_fit_objective,
    _WeightedLoss,
)
from .records import Case
from .tuning import _case_set_sha256, _samples
from .values import FormatError, Kind, Value, identifier, integer, number

_SETTINGS_SCHEMA = "decisiongraph.literal-fit.v2"
_REPORT_SCHEMA = "decisiongraph.literal-fit-report.v2"
_MAX_CASES = 128
_MAX_LITERALS = 64
_MAX_ITERATIONS = 128
_HALVING_LIMIT = 16


@dataclass(frozen=True, slots=True)
class _Interval:
    lower: float
    upper: float

    @classmethod
    def parse(cls, name: str, raw: object) -> _Interval:
        bound = fields(raw, f"fit bounds for {name!r}", required={"lower", "upper"})
        lower = number(bound["lower"], f"{name} lower bound")
        upper = number(bound["upper"], f"{name} upper bound")
        if lower > upper:
            raise FormatError(f"fit lower bound for {name!r} exceeds its upper bound")
        return cls(lower, upper)

    def project(self, value: float) -> float:
        return min(self.upper, max(self.lower, value))


@dataclass(frozen=True, slots=True)
class _FitSettings:
    bounds: Mapping[str, _Interval]
    iterations: int
    learning_rate: float
    loss: _FitObjective

    @classmethod
    def from_dict(cls, raw: object) -> _FitSettings:
        document = fields(
            raw,
            "literal fit",
            required={"schema", "bounds", "iterations", "learning_rate"},
            optional={"loss"},
        )
        if document["schema"] != _SETTINGS_SCHEMA:
            raise FormatError(f"literal fit schema must be {_SETTINGS_SCHEMA!r}")
        bounds = document["bounds"]
        if not isinstance(bounds, dict) or not 1 <= len(bounds) <= _MAX_LITERALS:
            raise FormatError(
                f"literal fit requires 1 to {_MAX_LITERALS} bounded literals"
            )
        parsed = {
            identifier(name, "fit literal ID"): _Interval.parse(name, bound)
            for name, bound in bounds.items()
        }
        rate = number(document["learning_rate"], "literal fit learning rate")
        if rate <= 0:
            raise FormatError("literal fit learning rate must be positive")
        return cls(
            MappingProxyType(dict(sorted(parsed.items()))),
            integer(
                document["iterations"], "literal fit iterations", 1, _MAX_ITERATIONS
            ),
            rate,
            _parse_fit_objective(document["loss"])
            if "loss" in document
            else _FitLoss(),
        )

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "schema": _SETTINGS_SCHEMA,
            "bounds": {
                name: {"lower": interval.lower, "upper": interval.upper}
                for name, interval in self.bounds.items()
            },
            "iterations": self.iterations,
            "learning_rate": self.learning_rate,
        }
        if self.loss.metric != "mean_squared_error":
            document["loss"] = self.loss.to_dict()
        return document


class LiteralFitStop(StrEnum):
    PROJECTED_STATIONARY = "projected_stationary"
    NO_IMPROVEMENT = "no_improvement"
    ITERATION_LIMIT = "iteration_limit"


@dataclass(frozen=True, slots=True)
class LiteralFitPoint:
    """One accepted graph and its normalized training objective."""

    graph_fingerprint: str
    parameters: Mapping[str, float]
    loss: float
    gradient: Mapping[str, float]
    step_size: float | None
    metric: str = "mean_squared_error"
    output_losses: Mapping[str, _OutputScore] | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "graph_sha256": self.graph_fingerprint,
            "parameters": dict(self.parameters),
            self.metric: self.loss,
            "gradient": dict(self.gradient),
            "step_size": self.step_size,
        }
        if self.output_losses is not None:
            result["output_losses"] = _output_details(self.output_losses)
        return result


@dataclass(frozen=True, slots=True)
class LiteralFitHoldout:
    fingerprint: str
    labels: int
    baseline_loss: float
    selected_loss: float
    metric: str = "mean_squared_error"
    baseline_outputs: Mapping[str, _OutputScore] | None = None
    selected_outputs: Mapping[str, _OutputScore] | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "holdout_sha256": self.fingerprint,
            "labels": self.labels,
            f"baseline_{self.metric}": self.baseline_loss,
            self.metric: self.selected_loss,
        }
        if self.baseline_outputs is not None:
            result["baseline_output_losses"] = _output_details(self.baseline_outputs)
        if self.selected_outputs is not None:
            result["output_losses"] = _output_details(self.selected_outputs)
        return result


@dataclass(frozen=True, slots=True)
class LiteralFitReport:
    settings: _FitSettings
    training_fingerprint: str
    training_labels: int
    baseline: LiteralFitPoint
    updates: tuple[LiteralFitPoint, ...]
    stop: LiteralFitStop
    graph: dict[str, Any]
    holdout: LiteralFitHoldout | None

    @property
    def selected(self) -> LiteralFitPoint:
        return self.updates[-1] if self.updates else self.baseline

    def summary(self) -> dict[str, object]:
        result: dict[str, object] = {
            "training_labels": self.training_labels,
            f"baseline_{self.baseline.metric}": self.baseline.loss,
            self.selected.metric: self.selected.loss,
            "parameters": dict(self.selected.parameters),
            "updates": len(self.updates),
            "stop_reason": self.stop,
        }
        if self.holdout is not None:
            result["holdout"] = self.holdout.to_dict()
        if self.selected.output_losses is not None:
            result["output_losses"] = _output_details(self.selected.output_losses)
        return result

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": _REPORT_SCHEMA,
            "settings": self.settings.to_dict(),
            "training_sha256": self.training_fingerprint,
            "training_labels": self.training_labels,
            "baseline": self.baseline.to_dict(),
            "updates": [point.to_dict() for point in self.updates],
            "stop_reason": self.stop,
            "graph": self.graph,
        }
        if self.holdout is not None:
            result["holdout"] = self.holdout.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class _Dataset:
    cases: tuple[Case, ...]
    labels: int
    fingerprint: str
    output_counts: Mapping[str, int]


def _dataset(
    graph: DecisionGraph, cases: Iterable[Case], label: str, loss: _FitObjective
) -> _Dataset:
    rows = _samples(islice(cases, _MAX_CASES + 1), label)
    if len(rows) > _MAX_CASES:
        raise FormatError(f"{label} exceeds {_MAX_CASES} cases")
    counts: dict[str, int] = {}
    for case in rows:
        if not case.expected:
            kind = "binary" if isinstance(loss, _FitLoss) and loss.binary else "numeric"
            raise FormatError(f"{label} case {case.id!r} requires {kind} targets")
        for name, value in case.expected.items():
            if graph.output_kinds.get(name) is not Kind.NUMBER:
                raise FormatError(
                    f"{label} target {name!r} must name a numeric graph output"
                )
            _loss_for_output(loss, name).target(value, f"{label} target {name!r}")
            counts[name] = counts.get(name, 0) + 1
    if isinstance(loss, _WeightedLoss) and (
        missing := loss.outputs.keys() - counts.keys()
    ):
        raise FormatError(
            f"{label} requires labels for weighted output {min(missing)!r}"
        )
    return _Dataset(
        rows, sum(counts.values()), _case_set_sha256(rows), MappingProxyType(counts)
    )


def _loss_inputs(
    outputs: Mapping[str, Value], case: Case, objective: _FitObjective
) -> dict[str, _LossInput]:
    result: dict[str, _LossInput] = {}
    for name, raw_target in case.expected.items():
        loss = _loss_for_output(objective, name)
        predicted = number(outputs[name], f"output {name!r}")
        target = loss.target(raw_target, f"target {name!r}")
        if loss.binary:
            result[name] = predicted, target
            continue
        difference = predicted - target
        if math.isfinite(difference):
            result[name] = difference, target
        elif loss.delta is not None:
            result[name] = Fraction(predicted) - Fraction(target), target
        else:
            raise EvaluationError(f"case {case.id!r} residual is nonfinite")
    return result


def _finite_sum(terms: Sequence[float], label: str) -> float:
    if any(not math.isfinite(term) for term in terms):
        raise EvaluationError(f"{label} is nonfinite")
    try:
        return math.fsum(terms)
    except OverflowError:
        try:
            return float(sum(map(Fraction, terms)))
        except OverflowError as error:
            raise EvaluationError(f"{label} is nonfinite") from error


def _case_fit_gradient(
    frame: EvaluatedGradient,
    terms: Mapping[str, _LossInput],
    data: _Dataset,
    objective: _FitObjective,
) -> Mapping[str, float]:
    if isinstance(objective, _FitLoss):
        return frame.pullback({
            name: objective.cotangent(value, data.labels)
            for name, value in terms.items()
        }).literals
    exact = {
        name: objective.outputs[name].loss.weighted_cotangent(
            value, data.output_counts[name], objective.outputs[name].fraction
        )
        for name, value in terms.items()
    }
    usual = {name: float(value) for name, value in exact.items()}
    primary = frame.pullback(usual).literals
    tiny = {name: value for name, value in exact.items() if value and not usual[name]}
    if not tiny:
        return primary
    return _restore_tiny_gradients(frame, primary, tiny)


def _restore_tiny_gradients(
    frame: EvaluatedGradient, primary: Mapping[str, float], tiny: Mapping[str, Fraction]
) -> dict[str, float]:
    # A seed can underflow while a downstream product with a large partial
    # remains representable. Backpropagate a representable seed, then restore
    # the exact weight after the graph has multiplied its partial derivatives.
    probe = math.ulp(0.0)
    scaled = [
        (frame.pullback({output: probe}).literals, weight / Fraction(probe))
        for output, weight in tiny.items()
    ]
    return {
        name: float(
            Fraction(value) + sum(Fraction(row[name]) * ratio for row, ratio in scaled)
        )
        for name, value in primary.items()
    }


def _point(
    graph: DecisionGraph,
    parameters: Mapping[str, float],
    data: _Dataset,
    step_size: float | None,
    objective: _FitObjective,
) -> LiteralFitPoint:
    outputs = {name for case in data.cases for name in case.expected}
    plan = ReverseGradient(graph, literals=parameters, outputs=outputs)
    observations: list[dict[str, _LossInput]] = []
    gradients = []
    for case in data.cases:
        predicted = plan.evaluate(case.inputs)
        terms = _loss_inputs(predicted.outputs, case, objective)
        observations.append(terms)
        try:
            row = _case_fit_gradient(predicted, terms, data, objective)
        except (EvaluationError, FormatError, OverflowError) as error:
            raise EvaluationError(
                f"case {case.id!r} fit gradient failed: {error}"
            ) from error
        gradients.append(row)
    measured = _measure_loss(observations, objective, "training loss")
    gradient = {
        name: _finite_sum(
            [row[name] for row in gradients], f"fit gradient for {name!r}"
        )
        for name in parameters
    }
    return LiteralFitPoint(
        graph.fingerprint,
        MappingProxyType(dict(parameters)),
        measured.loss,
        MappingProxyType(gradient),
        step_size,
        objective.metric,
        measured.outputs,
    )


def _evaluate_loss(
    graph: DecisionGraph, data: _Dataset, objective: _FitObjective
) -> _FitMeasurement:
    observations: list[dict[str, _LossInput]] = []
    for case in data.cases:
        predicted = graph.evaluate(case.inputs)
        observations.append(_loss_inputs(predicted.outputs, case, objective))
    return _measure_loss(observations, objective, "holdout loss")


@dataclass(frozen=True, slots=True)
class _FitProblem:
    declaration: dict[str, Any]
    graph: DecisionGraph
    settings: _FitSettings
    initial: Mapping[str, float]
    training: _Dataset
    holdout: _Dataset | None


def _prepare(
    graph: object,
    training: Iterable[Case],
    settings: object,
    holdout: Iterable[Case] | None,
) -> _FitProblem:
    compiled = DecisionGraph.from_dict(graph)
    declaration = fields(graph, "graph", required={"schema", "nodes", "outputs"})
    config = _FitSettings.from_dict(settings)
    initial = _literal_values(compiled, config.bounds)
    for name, start in initial.items():
        if config.bounds[name].project(start) != start:
            raise FormatError(
                f"initial value for fit literal {name!r} is outside its bounds"
            )
    train = _dataset(compiled, training, "training", config.loss)
    held = (
        _dataset(compiled, holdout, "holdout", config.loss)
        if holdout is not None
        else None
    )
    if held is not None:
        overlap = {case.id for case in train.cases}.intersection(
            case.id for case in held.cases
        )
        if overlap:
            raise FormatError(
                f"fit training and holdout overlap on case ID {min(overlap)!r}"
            )
    return _FitProblem(declaration, compiled, config, initial, train, held)


def _can_descend(point: LiteralFitPoint, settings: _FitSettings) -> bool:
    return any(
        (slope > 0 and point.parameters[name] > settings.bounds[name].lower)
        or (slope < 0 and point.parameters[name] < settings.bounds[name].upper)
        for name, slope in point.gradient.items()
    )


def _improve(
    problem: _FitProblem, current: LiteralFitPoint
) -> tuple[DecisionGraph, LiteralFitPoint] | None:
    step_size = problem.settings.learning_rate
    for _ in range(_HALVING_LIMIT):
        candidate = {
            name: problem.settings.bounds[name].project(
                value - step_size * current.gradient[name]
            )
            for name, value in current.parameters.items()
        }
        if candidate == current.parameters:
            break
        graph = DecisionGraph.from_dict(_with_literals(problem.declaration, candidate))
        try:
            point = _point(
                graph, candidate, problem.training, step_size, problem.settings.loss
            )
        except EvaluationError:
            pass
        else:
            if point.loss < current.loss:
                return graph, point
        step_size /= 2
    return None


class _FitRun:
    """Advance the projected optimizer at accepted-update boundaries."""

    def __init__(self, problem: _FitProblem):
        self.problem = problem
        self.graph = problem.graph
        self.baseline = _point(
            self.graph, problem.initial, problem.training, None, problem.settings.loss
        )
        self.updates: list[LiteralFitPoint] = []
        self.stop: LiteralFitStop | None = None
        self._check_stop()

    @property
    def current(self) -> LiteralFitPoint:
        return self.updates[-1] if self.updates else self.baseline

    def _check_stop(self) -> None:
        if len(self.updates) == self.problem.settings.iterations:
            self.stop = LiteralFitStop.ITERATION_LIMIT
        elif not _can_descend(self.current, self.problem.settings):
            self.stop = LiteralFitStop.PROJECTED_STATIONARY

    def advance(self) -> LiteralFitPoint | None:
        if self.stop is not None:
            return None
        improved = _improve(self.problem, self.current)
        if improved is None:
            self.stop = LiteralFitStop.NO_IMPROVEMENT
            return None
        self.graph, point = improved
        self.updates.append(point)
        self._check_stop()
        return point


def _finished_report(run: _FitRun) -> LiteralFitReport:
    if run.stop is None:
        raise FormatError("literal fit is incomplete")
    problem = run.problem
    objective = problem.settings.loss
    holdout = None
    if (data := problem.holdout) is not None:
        before = _evaluate_loss(problem.graph, data, objective)
        after = _evaluate_loss(run.graph, data, objective) if run.updates else before
        holdout = LiteralFitHoldout(
            data.fingerprint,
            data.labels,
            before.loss,
            after.loss,
            objective.metric,
            before.outputs,
            after.outputs,
        )
    selected = (
        _with_literals(problem.declaration, run.current.parameters)
        if run.updates
        else problem.declaration
    )
    return LiteralFitReport(
        problem.settings,
        problem.training.fingerprint,
        problem.training.labels,
        run.baseline,
        tuple(run.updates),
        run.stop,
        deepcopy(selected),
        holdout,
    )


def _fit(problem: _FitProblem) -> LiteralFitReport:
    run = _FitRun(problem)
    while run.stop is None:
        run.advance()
    return _finished_report(run)


def fit_literals(
    graph: object,
    training: Iterable[Case],
    settings: object,
    *,
    holdout: Iterable[Case] | None = None,
) -> LiteralFitReport:
    """Fit numeric literals by projected descent on a labeled objective."""
    return _fit(_prepare(graph, training, settings, holdout))


def verify_literal_fit(
    graph: object,
    training: Iterable[Case],
    settings: object,
    raw: object,
    *,
    holdout: Iterable[Case] | None = None,
) -> LiteralFitReport:
    """Verify a saved fit and its training and holdout evidence."""
    value = fields(
        raw,
        "literal fit report",
        required={
            "schema",
            "settings",
            "training_sha256",
            "training_labels",
            "baseline",
            "updates",
            "stop_reason",
            "graph",
        },
        optional={"holdout"},
    )
    if value["schema"] != _REPORT_SCHEMA:
        raise FormatError(f"literal fit report schema must be {_REPORT_SCHEMA!r}")
    problem = _prepare(graph, training, settings, holdout)
    if (
        value["settings"] != problem.settings.to_dict()
        or value["training_sha256"] != problem.training.fingerprint
        or value["training_labels"] != problem.training.labels
        or not isinstance(value["baseline"], dict)
        or value["baseline"].get("graph_sha256") != problem.graph.fingerprint
    ):
        raise ReplayMismatchError("literal fit training inputs differ")
    held = value.get("holdout")
    if problem.holdout is None:
        if "holdout" in value:
            raise ReplayMismatchError("literal fit holdout inputs differ")
    elif (
        not isinstance(held, dict)
        or held.get("holdout_sha256") != problem.holdout.fingerprint
        or held.get("labels") != problem.holdout.labels
    ):
        raise ReplayMismatchError("literal fit holdout inputs differ")
    try:
        recorded = encode(value)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatchError("literal fit report is not finite JSON") from error
    result = _fit(problem)
    if encode(result.to_dict()) != recorded:
        raise ReplayMismatchError(
            "literal fit report differs from deterministic replay"
        )
    return result
