"""Choose fixed literal regimes by their bounded continuous training fit."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from types import MappingProxyType

from .decision import DecisionGraph, EvaluationError, _with_literals
from .experiment import ReplayMismatchError
from .formats import document_hash, encode, fields
from .literal_fit import (
    LiteralFitReport,
    _Dataset,
    _fit,
    _FitLoss,
    _FitProblem,
    _holdout_loss,
    _prepare,
)
from .records import Case
from .tuning import _read_axes
from .values import FormatError, Value

_SCHEMA = "ldp.literal-fit-search.v2"
_MAX_VARIANTS = 16
_FIELDS = {
    "schema",
    "binding_sha256",
    "trials",
    "selected_index",
    "selected",
}


@dataclass(frozen=True, slots=True)
class LiteralFitTrial:
    """The training result for one fixed choice of graph literals."""

    fixed: Mapping[str, Value]
    graph_fingerprint: str
    fitted_fingerprint: str | None
    loss: float | None
    updates: int
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "fixed": dict(self.fixed),
            "initial_graph_sha256": self.graph_fingerprint,
            "fitted_graph_sha256": self.fitted_fingerprint,
            "training_loss": self.loss,
            "updates": self.updates,
        }
        if self.error is not None:
            result["error"] = self.error
        return result


@dataclass(frozen=True, slots=True)
class LiteralFitSearchHoldout:
    fingerprint: str
    labels: int
    baseline_loss: float | None
    selected_loss: float | None
    metric: str
    baseline_error: str | None
    selected_error: str | None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "holdout_sha256": self.fingerprint,
            "labels": self.labels,
            "metric": self.metric,
            "baseline_fitted_loss": self.baseline_loss,
            "selected_fitted_loss": self.selected_loss,
        }
        if self.baseline_error is not None:
            result["baseline_error"] = self.baseline_error
        if self.selected_error is not None:
            result["selected_error"] = self.selected_error
        return result


@dataclass(frozen=True, slots=True)
class LiteralFitSearch:
    binding_fingerprint: str
    trials: tuple[LiteralFitTrial, ...]
    selected_index: int
    selected: LiteralFitReport
    holdout: LiteralFitSearchHoldout | None

    def summary(self) -> dict[str, object]:
        point = self.selected.selected
        result: dict[str, object] = {
            "metric": point.metric,
            "training_labels": self.selected.training_labels,
            "baseline_fitted_training_loss": self.trials[0].loss,
            "selected_fitted_training_loss": point.loss,
            "parameters": dict(point.parameters),
            "trials": len(self.trials),
            "selected_index": self.selected_index,
            "fixed": dict(self.trials[self.selected_index].fixed),
        }
        if self.holdout is not None:
            result["holdout"] = self.holdout.to_dict()
        return result

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": _SCHEMA,
            "binding_sha256": self.binding_fingerprint,
            "trials": [trial.to_dict() for trial in self.trials],
            "selected_index": self.selected_index,
            "selected": self.selected.to_dict(),
        }
        if self.holdout is not None:
            result["holdout"] = self.holdout.to_dict()
        return result


def _variants(problem: _FitProblem, sweep: object) -> tuple[dict[str, Value], ...]:
    literals = {
        node.name: node.literal
        for node in problem.graph._nodes
        if node.literal is not None
    }
    axes = _read_axes(sweep, literals)
    if conflicts := axes.keys() & problem.settings.bounds.keys():
        raise FormatError(
            f"fit literal {min(conflicts)!r} also appears in the fixed sweep"
        )
    baseline = {name: literals[name] for name in axes}
    choices = [baseline]
    for values in product(*axes.values()):
        variant = dict(zip(axes, values, strict=True))
        if variant != baseline:
            choices.append(variant)
            if len(choices) > _MAX_VARIANTS:
                raise FormatError(
                    f"literal fit search exceeds {_MAX_VARIANTS} variants"
                )
    return tuple(choices)


def _binding(problem: _FitProblem, variants: Sequence[dict[str, Value]]) -> str:
    return document_hash({
        "schema": _SCHEMA,
        "graph_sha256": problem.graph.fingerprint,
        "training_sha256": problem.training.fingerprint,
        "holdout_sha256": problem.holdout.fingerprint
        if problem.holdout is not None
        else None,
        "settings": problem.settings.to_dict(),
        "variants": list(variants),
    })


def _trial(
    problem: _FitProblem,
    fixed: dict[str, Value],
    *,
    baseline: bool,
) -> tuple[LiteralFitTrial, LiteralFitReport | None]:
    declaration = (
        problem.declaration if baseline else _with_literals(problem.declaration, fixed)
    )
    graph = problem.graph if baseline else DecisionGraph.from_dict(declaration)
    isolated = replace(problem, graph=graph, declaration=declaration, holdout=None)
    parameters = MappingProxyType(fixed)
    try:
        result = _fit(isolated)
    except EvaluationError as error:
        return LiteralFitTrial(
            parameters, graph.fingerprint, None, None, 0, str(error)
        ), None
    return (
        LiteralFitTrial(
            parameters,
            graph.fingerprint,
            result.selected.graph_fingerprint,
            result.selected.loss,
            len(result.updates),
        ),
        result,
    )


def _score_frozen(
    report: LiteralFitReport, data: _Dataset, loss: _FitLoss
) -> tuple[float | None, str | None]:
    try:
        return _holdout_loss(DecisionGraph.from_dict(report.graph), data, loss), None
    except EvaluationError as error:
        return None, str(error)


def _holdout(
    problem: _FitProblem, baseline: LiteralFitReport | None, selected: LiteralFitReport
) -> LiteralFitSearchHoldout | None:
    if (data := problem.holdout) is None:
        return None
    loss = problem.settings.loss
    initial = (
        _score_frozen(baseline, data, loss) if baseline is not None else (None, None)
    )
    final = initial if baseline is selected else _score_frozen(selected, data, loss)
    return LiteralFitSearchHoldout(
        data.fingerprint,
        data.labels,
        initial[0],
        final[0],
        loss.metric,
        initial[1],
        final[1],
    )


def _search(
    problem: _FitProblem, variants: Sequence[dict[str, Value]], binding: str
) -> LiteralFitSearch:
    first, baseline = _trial(problem, variants[0], baseline=True)
    selected, index = baseline, 0
    trials = [first]
    for position, fixed in enumerate(variants[1:], 1):
        trial, fitted = _trial(problem, fixed, baseline=False)
        trials.append(trial)
        if fitted is not None and (
            selected is None or fitted.selected.loss < selected.selected.loss
        ):
            selected, index = fitted, position
    if selected is None:
        raise EvaluationError(
            f"all literal fit variants failed on training cases: {first.error}"
        )
    return LiteralFitSearch(
        binding, tuple(trials), index, selected, _holdout(problem, baseline, selected)
    )


def search_literal_fits(
    graph: object,
    training: Iterable[Case],
    settings: object,
    sweep: object,
    *,
    holdout: Iterable[Case] | None = None,
) -> LiteralFitSearch:
    """Fit each fixed variant on training and score the frozen selection on holdout."""
    problem = _prepare(graph, training, settings, holdout)
    variants = _variants(problem, sweep)
    return _search(problem, variants, _binding(problem, variants))


def verify_literal_fit_search(
    graph: object,
    training: Iterable[Case],
    settings: object,
    sweep: object,
    raw: object,
    *,
    holdout: Iterable[Case] | None = None,
) -> LiteralFitSearch:
    """Recompute every training fit and verify the bound choice and holdout metrics."""
    document = fields(raw, "literal fit search", required=_FIELDS, optional={"holdout"})
    if document["schema"] != _SCHEMA:
        raise FormatError(f"literal fit search schema must be {_SCHEMA!r}")
    problem = _prepare(graph, training, settings, holdout)
    variants = _variants(problem, sweep)
    binding = _binding(problem, variants)
    if document["binding_sha256"] != binding:
        raise ReplayMismatchError("literal fit search inputs differ")
    try:
        payload = encode(document)
    except (ValueError, TypeError, RecursionError) as error:
        raise ReplayMismatchError(
            "literal fit search report is not finite JSON"
        ) from error
    result = _search(problem, variants, binding)
    if encode(result.to_dict()) != payload:
        raise ReplayMismatchError(
            "literal fit search differs from deterministic replay"
        )
    return result
