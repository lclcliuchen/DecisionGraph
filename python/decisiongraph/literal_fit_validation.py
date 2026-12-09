"""Select a bounded gradient fit with independent validation and holdout data."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .decision import DecisionGraph, EvaluationError, _with_literals
from .experiment import ReplayMismatchError
from .formats import document_hash, encode, fields
from .literal_fit import (
    _MAX_ITERATIONS,
    LiteralFitPoint,
    LiteralFitStop,
    _Dataset,
    _dataset,
    _evaluate_loss,
    _FitProblem,
    _FitRun,
    _prepare,
)
from .literal_fit_objective import _FitObjective, _output_details, _OutputScore
from .records import Case
from .values import FormatError, integer

_SCHEMA = "decisiongraph.literal-fit-selection.v2"
_FIELDS = {
    "schema",
    "binding_sha256",
    "metric",
    "training_labels",
    "validation_labels",
    "points",
    "selected_index",
    "training_stop_reason",
    "graph",
}


@dataclass(frozen=True, slots=True)
class _FitScore:
    loss: float | None
    error: str | None = None
    outputs: Mapping[str, _OutputScore] | None = None

    def to_dict(self) -> dict[str, object]:
        row: dict[str, object] = {"loss": self.loss}
        if self.error is not None:
            row["error"] = self.error
        if self.outputs is not None:
            row["output_losses"] = _output_details(self.outputs)
        return row


@dataclass(frozen=True, slots=True)
class LiteralValidationPoint:
    """The training point and its score on the frozen validation cohort."""

    training: LiteralFitPoint
    validation: _FitScore

    def to_dict(self) -> dict[str, object]:
        return {
            "training": self.training.to_dict(),
            "validation": self.validation.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class _SelectionHoldout:
    fingerprint: str
    labels: int
    baseline: _FitScore
    training_final: _FitScore
    selected: _FitScore

    def to_dict(self) -> dict[str, object]:
        return {
            "holdout_sha256": self.fingerprint,
            "labels": self.labels,
            "baseline": self.baseline.to_dict(),
            "training_final": self.training_final.to_dict(),
            "selected": self.selected.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class LiteralFitSelection:
    """The selected graph and the complete bounded validation history."""

    binding_fingerprint: str
    points: tuple[LiteralValidationPoint, ...]
    selected_index: int
    training_labels: int
    validation_labels: int
    stop: LiteralFitStop | None
    graph: dict[str, Any]
    holdout: _SelectionHoldout | None
    patience: int | None = None

    @property
    def selected(self) -> LiteralValidationPoint:
        return self.points[self.selected_index]

    @property
    def stop_reason(self) -> str:
        return self.stop or "validation_patience"

    def summary(self) -> dict[str, object]:
        data: dict[str, object] = {
            "metric": self.selected.training.metric,
            "training_labels": self.training_labels,
            "validation_labels": self.validation_labels,
            "training_stop_reason": self.stop_reason,
            "updates": len(self.points) - 1,
            "selected_index": self.selected_index,
            "parameters": dict(self.selected.training.parameters),
            "final_training_loss": self.points[-1].training.loss,
            "selected_training_loss": self.selected.training.loss,
            "baseline_validation": self.points[0].validation.to_dict(),
            "final_validation": self.points[-1].validation.to_dict(),
            "selected_validation": self.selected.validation.to_dict(),
        }
        if self.holdout is not None:
            data["holdout"] = self.holdout.to_dict()
        if self.patience is not None:
            data["validation_patience"] = self.patience
        return data

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "schema": _SCHEMA,
            "binding_sha256": self.binding_fingerprint,
            "metric": self.selected.training.metric,
            "training_labels": self.training_labels,
            "validation_labels": self.validation_labels,
            "points": [point.to_dict() for point in self.points],
            "selected_index": self.selected_index,
            "training_stop_reason": self.stop_reason,
            "graph": self.graph,
        }
        if self.holdout is not None:
            data["holdout"] = self.holdout.to_dict()
        if self.patience is not None:
            data["validation_patience"] = self.patience
        return data


def _checked_cohorts(
    problem: _FitProblem,
    validation: Iterable[Case],
    holdout: Iterable[Case] | None,
) -> tuple[_Dataset, _Dataset | None]:
    objective = problem.settings.loss
    validated = _dataset(problem.graph, validation, "validation", objective)
    heldout = (
        _dataset(problem.graph, holdout, "holdout", objective)
        if holdout is not None
        else None
    )
    seen = {case.id for case in problem.training.cases}
    for label, cohort in (("validation", validated), ("holdout", heldout)):
        if cohort is None:
            continue
        if duplicates := seen.intersection(case.id for case in cohort.cases):
            raise FormatError(
                f"{label} overlaps a fitting cohort on case ID {min(duplicates)!r}"
            )
        for case in cohort.cases:
            try:
                problem.graph._validated_inputs(case.inputs)
            except (FormatError, EvaluationError) as error:
                raise FormatError(f"{label} case {case.id!r}: {error}") from error
        seen.update(case.id for case in cohort.cases)
    return validated, heldout


def _binding(
    problem: _FitProblem,
    validation: _Dataset,
    holdout: _Dataset | None,
    patience: int | None,
) -> str:
    inputs: dict[str, object] = {
        "schema": _SCHEMA,
        "graph_sha256": problem.graph.fingerprint,
        "settings": problem.settings.to_dict(),
        "training_sha256": problem.training.fingerprint,
        "validation_sha256": validation.fingerprint,
        "holdout_sha256": holdout.fingerprint if holdout is not None else None,
    }
    if patience is not None:
        inputs["validation_patience"] = patience
    return document_hash(inputs)


def _score(graph: DecisionGraph, data: _Dataset, objective: _FitObjective) -> _FitScore:
    try:
        score = _evaluate_loss(graph, data, objective)
    except EvaluationError as error:
        return _FitScore(None, str(error))
    return _FitScore(score.loss, outputs=score.outputs)


def _score_holdout(
    data: _Dataset,
    objective: _FitObjective,
    baseline: DecisionGraph,
    final: DecisionGraph,
    selected: DecisionGraph,
) -> _SelectionHoldout:
    cache: dict[str, _FitScore] = {}
    results = []
    for graph in (baseline, final, selected):
        if graph.fingerprint not in cache:
            cache[graph.fingerprint] = _score(graph, data, objective)
        results.append(cache[graph.fingerprint])
    return _SelectionHoldout(data.fingerprint, data.labels, *results)


def _select(
    problem: _FitProblem,
    validation: _Dataset,
    holdout: _Dataset | None,
    binding: str,
    patience: int | None,
) -> LiteralFitSelection:
    objective = problem.settings.loss
    run = _FitRun(problem)
    points = []
    selected_index = 0
    selected_graph = problem.graph
    best = None
    while True:
        score = _score(run.graph, validation, objective)
        points.append(LiteralValidationPoint(run.current, score))
        if score.loss is not None and (best is None or score.loss < best):
            best = score.loss
            selected_index = len(points) - 1
            selected_graph = run.graph
        if (
            patience is not None
            and best is not None
            and len(points) - 1 - selected_index >= patience
        ):
            break
        if run.advance() is None:
            break
    if best is None:
        raise EvaluationError(
            f"all literal fits failed validation: {points[0].validation.error}"
        )
    selected = points[selected_index].training
    declaration = (
        _with_literals(problem.declaration, selected.parameters)
        if selected_index
        else problem.declaration
    )
    return LiteralFitSelection(
        binding,
        tuple(points),
        selected_index,
        problem.training.labels,
        validation.labels,
        run.stop,
        deepcopy(declaration),
        _score_holdout(holdout, objective, problem.graph, run.graph, selected_graph)
        if holdout is not None
        else None,
        patience,
    )


def _checked_patience(patience: int | None) -> int | None:
    if patience is None:
        return None
    return integer(patience, "validation patience", 1, _MAX_ITERATIONS)


def select_literal_fit(
    graph: object,
    training: Iterable[Case],
    validation: Iterable[Case],
    settings: object,
    *,
    holdout: Iterable[Case] | None = None,
    patience: int | None = None,
) -> LiteralFitSelection:
    """Select the earliest best validation point, then evaluate frozen holdout models."""
    patience = _checked_patience(patience)
    problem = _prepare(graph, training, settings, None)
    evaluation, test = _checked_cohorts(problem, validation, holdout)
    binding = _binding(problem, evaluation, test, patience)
    return _select(problem, evaluation, test, binding, patience)


def verify_literal_fit_selection(
    graph: object,
    training: Iterable[Case],
    validation: Iterable[Case],
    settings: object,
    raw: object,
    *,
    holdout: Iterable[Case] | None = None,
    patience: int | None = None,
) -> LiteralFitSelection:
    """Replay the training points, validation selection, and optional holdout scores."""
    document = fields(
        raw,
        "literal fit selection",
        required=_FIELDS,
        optional={"holdout", "validation_patience"},
    )
    if document["schema"] != _SCHEMA:
        raise FormatError(f"literal fit selection schema must be {_SCHEMA!r}")
    patience = _checked_patience(patience)
    problem = _prepare(graph, training, settings, None)
    evaluation, test = _checked_cohorts(problem, validation, holdout)
    binding = _binding(problem, evaluation, test, patience)
    if document["binding_sha256"] != binding:
        raise ReplayMismatchError("literal fit selection inputs differ")
    try:
        payload = encode(document)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatchError("literal fit selection is not finite JSON") from error
    result = _select(problem, evaluation, test, binding, patience)
    if encode(result.to_dict()) != payload:
        raise ReplayMismatchError(
            "literal fit selection differs from deterministic replay"
        )
    return result
