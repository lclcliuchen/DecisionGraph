"""Deterministic offline search over typed graph literals."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Any

from .decision import DecisionGraph, EvaluationError
from .experiment import Score, run_case, score_traces
from .formats import encode, fields
from .records import Case, Trace
from .values import FormatError, Value, identifier, kind_of, scalar

_SWEEP_SCHEMA = "ldp.sweep.v2"
_REPORT_SCHEMA = "ldp.sweep-report.v2"
_MAX_COMBINATIONS = 256


@dataclass(frozen=True, slots=True)
class Trial:
    """Parameters and evaluation result for a single graph."""

    parameters: Mapping[str, Value]
    graph_fingerprint: str
    score: Score | None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "parameters": dict(self.parameters),
            "graph_sha256": self.graph_fingerprint,
            "score": self.score.to_dict() if self.score is not None else None,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class HoldoutResult:
    """The two frozen graphs evaluated on cases excluded from selection."""

    development_sha256: str
    holdout_sha256: str
    baseline: Trial
    selected: Trial

    def to_dict(self) -> dict[str, object]:
        return {
            "development_sha256": self.development_sha256,
            "holdout_sha256": self.holdout_sha256,
            "baseline": self.baseline.to_dict(),
            "selected": self.selected.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SweepResult:
    """The baseline, selected declaration, and all evaluated alternatives."""

    baseline: Trial
    best: Trial
    graph: dict[str, Any]
    candidates: tuple[Trial, ...]
    holdout: HoldoutResult | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": _REPORT_SCHEMA,
            "baseline": self.baseline.to_dict(),
            "best": self.best.to_dict(),
            "graph": self.graph,
            "candidates": [trial.to_dict() for trial in self.candidates],
        }
        if self.holdout is not None:
            result["holdout"] = self.holdout.to_dict()
        return result


def _read_axes(
    space: object, literals: Mapping[str, Value]
) -> dict[str, tuple[Value, ...]]:
    spec = fields(space, "sweep", required={"schema", "literals"})
    if spec["schema"] != _SWEEP_SCHEMA:
        raise FormatError(f"sweep schema must be {_SWEEP_SCHEMA!r}")
    supplied = spec["literals"]
    if not isinstance(supplied, dict) or not supplied:
        raise FormatError("sweep.literals must be a nonempty object")

    axes: dict[str, tuple[Value, ...]] = {}
    combinations = 1
    for key, candidates in supplied.items():
        name = identifier(key, "sweep literal ID")
        if name not in literals:
            raise FormatError(f"sweep node {name!r} must be a graph literal")
        if not isinstance(candidates, list) or not candidates:
            raise FormatError(
                f"sweep literal {name!r} must have a nonempty value array"
            )
        combinations *= len(candidates)
        if combinations > _MAX_COMBINATIONS:
            raise FormatError(f"sweep cannot exceed {_MAX_COMBINATIONS} combinations")
        values = tuple(scalar(value, f"sweep literal {name!r}") for value in candidates)
        expected = kind_of(literals[name])
        if any(kind_of(value) != expected for value in values):
            raise FormatError(f"sweep literal {name!r} requires {expected} values")
        if len(set(values)) != len(values):
            raise FormatError(f"sweep literal {name!r} has duplicate values")
        axes[name] = values

    return dict(sorted(axes.items()))


def _trial(
    graph: DecisionGraph, parameters: Mapping[str, Value], cases: Sequence[Case]
) -> Trial:
    def traces() -> Iterator[Trace]:
        for case in cases:
            try:
                yield run_case(graph, case)
            except EvaluationError as error:
                raise EvaluationError(f"case {case.id!r}: {error}") from error
            except FormatError as error:
                raise FormatError(f"case {case.id!r}: {error}") from error

    frozen_parameters = MappingProxyType(dict(parameters))
    try:
        return Trial(frozen_parameters, graph.fingerprint, score_traces(traces()))
    except EvaluationError as error:
        return Trial(frozen_parameters, graph.fingerprint, None, str(error))


def _rank(score: Score) -> tuple[int, int]:
    # Alternatives share the same expected outputs and therefore the same denominators.
    return score.matched_cases, score.matched_outputs


def _samples(cases: Iterable[Case], label: str) -> tuple[Case, ...]:
    samples = tuple(cases)
    if not any(case.expected for case in samples):
        raise FormatError(f"{label} requires at least one labeled case")
    if len({case.id for case in samples}) != len(samples):
        raise FormatError(f"{label} dataset contains duplicate case IDs")
    return samples


def _case_set_sha256(cases: Sequence[Case]) -> str:
    digest = hashlib.sha256()
    for case in cases:
        digest.update((encode(case.to_dict()) + "\n").encode("ascii"))
    return digest.hexdigest()


def _evaluate_holdout(
    development: Sequence[Case],
    cases: Iterable[Case],
    original: DecisionGraph,
    chosen: DecisionGraph,
    baseline: Trial,
    selected: Trial,
) -> HoldoutResult:
    development_ids = {case.id for case in development}
    development_sha256 = _case_set_sha256(development)
    holdout = _samples(cases, "holdout")
    overlap = development_ids.intersection(case.id for case in holdout)
    if overlap:
        raise FormatError(
            f"sweep and holdout datasets overlap on case ID {min(overlap)!r}"
        )

    baseline_result = _trial(original, baseline.parameters, holdout)
    selected_result = (
        baseline_result
        if selected is baseline
        else _trial(chosen, selected.parameters, holdout)
    )
    return HoldoutResult(
        development_sha256,
        _case_set_sha256(holdout),
        baseline_result,
        selected_result,
    )


def tune_literals(
    graph: object,
    cases: Iterable[Case],
    space: object,
    *,
    holdout: Iterable[Case] | None = None,
) -> SweepResult:
    """Select on development cases, then optionally evaluate the frozen graphs."""
    compiled = DecisionGraph.from_dict(graph)
    spec = fields(graph, "graph", required={"schema", "nodes", "outputs"})
    literals = {
        node["id"]: scalar(node["value"], f"graph literal {node['id']!r}")
        for node in spec["nodes"]
        if node["op"] == "literal"
    }
    axes = _read_axes(space, literals)
    baseline_parameters = {name: literals[name] for name in axes}

    samples = _samples(cases, "sweep")
    baseline = _trial(compiled, baseline_parameters, samples)
    if baseline.score is None:
        raise EvaluationError(f"baseline: {baseline.error}")
    best = baseline
    best_rank = _rank(baseline.score)
    best_graph = spec
    best_compiled = compiled
    candidates = []
    for combination in product(*axes.values()):
        parameters = dict(zip(axes, combination, strict=True))
        if parameters == baseline_parameters:
            continue
        candidate = {
            **spec,
            "nodes": [
                {**node, "value": parameters[node["id"]]}
                if node["id"] in parameters
                else node
                for node in spec["nodes"]
            ],
        }
        compiled_candidate = DecisionGraph.from_dict(candidate)
        trial = _trial(compiled_candidate, parameters, samples)
        candidates.append(trial)
        if trial.score is not None and (rank := _rank(trial.score)) > best_rank:
            best, best_rank, best_graph = trial, rank, candidate
            best_compiled = compiled_candidate
    selected_graph = deepcopy(best_graph)
    holdout_result = None
    if holdout is not None:
        holdout_result = _evaluate_holdout(
            samples, holdout, compiled, best_compiled, baseline, best
        )
    return SweepResult(
        baseline, best, selected_graph, tuple(candidates), holdout_result
    )
