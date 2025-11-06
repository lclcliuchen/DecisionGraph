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
from typing import Any, TypeAlias

from .decision import DecisionGraph, EvaluationError, _with_literals
from .experiment import ReplayMismatchError
from .formats import encode, fields
from .gradients import ReverseGradient, _literal_values
from .records import Case
from .scalar_operations import sigmoid, softplus
from .tuning import _case_set_sha256, _samples
from .values import FormatError, Kind, Value, identifier, integer, number

_SETTINGS_SCHEMA = "ldp.literal-fit.v2"
_REPORT_SCHEMA = "ldp.literal-fit-report.v2"
_MAX_CASES = 128
_MAX_LITERALS = 64
_MAX_ITERATIONS = 128
_HALVING_LIMIT = 16
_BINARY_LOG_LOSS = "binary_log_loss"
_Residual: TypeAlias = float | Fraction
_LossInput: TypeAlias = tuple[_Residual, float]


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
class _FitLoss:
    delta: float | None = None
    binary: bool = False

    @classmethod
    def from_dict(cls, raw: object) -> _FitLoss:
        if isinstance(raw, dict) and raw.get("kind") == _BINARY_LOG_LOSS:
            fields(raw, "literal fit loss", required={"kind"})
            return cls(binary=True)
        document = fields(raw, "literal fit loss", required={"kind", "delta"})
        if document["kind"] != "huber":
            raise FormatError(
                "literal fit loss kind must be 'huber' or 'binary_log_loss'"
            )
        delta = number(document["delta"], "Huber transition delta")
        if delta <= 0:
            raise FormatError("Huber transition delta must be positive")
        return cls(delta)

    @property
    def metric(self) -> str:
        if self.binary:
            return _BINARY_LOG_LOSS
        return "mean_squared_error" if self.delta is None else "huber_loss"

    def target(self, raw: Value, label: str) -> float:
        if self.binary and isinstance(raw, bool):
            return float(raw)
        target = number(raw, label)
        if self.binary and not 0 <= target <= 1:
            raise FormatError(f"{label} must be in [0, 1] for binary log loss")
        return target

    def mean(self, inputs: Sequence[_LossInput], label: str) -> float:
        if self.binary:
            return _mean_binary_log_loss(inputs)
        residuals = [value for value, _ in inputs]
        if self.delta is None:
            return _mean_squared_error(residuals, label)
        return _mean_huber_loss(residuals, self.delta, label)

    def cotangent(self, operand: _LossInput, labels: int) -> float:
        residual, target = operand
        if self.binary:
            logit = float(residual)
            slope = (
                (1 - target) - sigmoid(-logit)
                if logit >= 0
                else sigmoid(logit) - target
            )
            return slope / labels
        if self.delta is None:
            return 2.0 * (float(residual) / labels)
        return float(min(self.delta, max(-self.delta, residual))) / labels


@dataclass(frozen=True, slots=True)
class _FitSettings:
    bounds: Mapping[str, _Interval]
    iterations: int
    learning_rate: float
    loss: _FitLoss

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
            _FitLoss.from_dict(document["loss"]) if "loss" in document else _FitLoss(),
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
        if self.loss.binary:
            document["loss"] = {"kind": _BINARY_LOG_LOSS}
        elif self.loss.delta is not None:
            document["loss"] = {"kind": "huber", "delta": self.loss.delta}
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

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_sha256": self.graph_fingerprint,
            "parameters": dict(self.parameters),
            self.metric: self.loss,
            "gradient": dict(self.gradient),
            "step_size": self.step_size,
        }


@dataclass(frozen=True, slots=True)
class LiteralFitHoldout:
    fingerprint: str
    labels: int
    baseline_loss: float
    selected_loss: float
    metric: str = "mean_squared_error"

    def to_dict(self) -> dict[str, object]:
        return {
            "holdout_sha256": self.fingerprint,
            "labels": self.labels,
            f"baseline_{self.metric}": self.baseline_loss,
            self.metric: self.selected_loss,
        }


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


def _dataset(
    graph: DecisionGraph, cases: Iterable[Case], label: str, loss: _FitLoss
) -> _Dataset:
    rows = _samples(islice(cases, _MAX_CASES + 1), label)
    if len(rows) > _MAX_CASES:
        raise FormatError(f"{label} exceeds {_MAX_CASES} cases")
    for case in rows:
        if not case.expected:
            kind = "binary" if loss.binary else "numeric"
            raise FormatError(f"{label} case {case.id!r} requires {kind} targets")
        for name, value in case.expected.items():
            if graph.output_kinds.get(name) is not Kind.NUMBER:
                raise FormatError(
                    f"{label} target {name!r} must name a numeric graph output"
                )
            loss.target(value, f"{label} target {name!r}")
    return _Dataset(
        rows, sum(len(case.expected) for case in rows), _case_set_sha256(rows)
    )


def _loss_inputs(
    outputs: Mapping[str, Value], case: Case, loss: _FitLoss
) -> dict[str, _LossInput]:
    result: dict[str, _LossInput] = {}
    for name, raw_target in case.expected.items():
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


def _mean_squared_error(residuals: Sequence[_Residual], label: str) -> float:
    try:
        squared = math.fsum(value * value for value in residuals)
    except OverflowError:
        squared = math.inf
    if math.isfinite(squared):
        return squared / len(residuals)
    try:
        return float(sum(Fraction(value) ** 2 for value in residuals) / len(residuals))
    except OverflowError as error:
        raise EvaluationError(f"{label} is nonfinite") from error


def _mean_huber_loss(residuals: Sequence[_Residual], delta: float, label: str) -> float:
    magnitudes: list[_Residual] = [
        value if value >= 0 else -value for value in residuals
    ]

    def term(value: float) -> float:
        if value <= delta:
            return (0.5 * value) * value
        return delta * (value - delta / 2)

    try:
        total = math.fsum(term(float(value)) for value in magnitudes)
    except OverflowError:
        total = math.inf
    if math.isfinite(total):
        return total / len(residuals)
    threshold = Fraction(delta)
    exact = []
    for raw in magnitudes:
        value = Fraction(raw)
        exact.append(
            value * value / 2
            if value <= threshold
            else threshold * (value - threshold / 2)
        )
    try:
        return float(sum(exact) / len(residuals))
    except OverflowError as error:
        raise EvaluationError(f"{label} is nonfinite") from error


def _binary_log_loss(logit: float, target: float) -> float:
    penalty = (1 - target) * logit if logit >= 0 else -target * logit
    return penalty + softplus(-abs(logit))


def _mean_binary_log_loss(inputs: Sequence[_LossInput]) -> float:
    losses = [_binary_log_loss(float(logit), target) for logit, target in inputs]
    try:
        return math.fsum(losses) / len(losses)
    except OverflowError:
        return float(sum(map(Fraction, losses)) / len(losses))


def _point(
    graph: DecisionGraph,
    parameters: Mapping[str, float],
    data: _Dataset,
    step_size: float | None,
    objective: _FitLoss,
) -> LiteralFitPoint:
    outputs = {name for case in data.cases for name in case.expected}
    plan = ReverseGradient(graph, literals=parameters, outputs=outputs)
    observations: list[_LossInput] = []
    gradients = []
    for case in data.cases:
        predicted = plan.evaluate(case.inputs)
        terms = _loss_inputs(predicted.outputs, case, objective)
        observations.extend(terms.values())
        try:
            row = predicted.pullback({
                name: objective.cotangent(value, data.labels)
                for name, value in terms.items()
            })
        except (EvaluationError, FormatError) as error:
            raise EvaluationError(
                f"case {case.id!r} fit gradient failed: {error}"
            ) from error
        gradients.append(row.literals)
    loss = objective.mean(observations, "training loss")
    gradient = {
        name: _finite_sum(
            [row[name] for row in gradients], f"fit gradient for {name!r}"
        )
        for name in parameters
    }
    return LiteralFitPoint(
        graph.fingerprint,
        MappingProxyType(dict(parameters)),
        loss,
        MappingProxyType(gradient),
        step_size,
        objective.metric,
    )


def _holdout_loss(graph: DecisionGraph, data: _Dataset, objective: _FitLoss) -> float:
    observations: list[_LossInput] = []
    for case in data.cases:
        predicted = graph.evaluate(case.inputs)
        terms = _loss_inputs(predicted.outputs, case, objective)
        observations.extend(terms.values())
    return objective.mean(observations, "holdout loss")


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
        before = _holdout_loss(problem.graph, data, objective)
        after = _holdout_loss(run.graph, data, objective) if run.updates else before
        holdout = LiteralFitHoldout(
            data.fingerprint, data.labels, before, after, objective.metric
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
