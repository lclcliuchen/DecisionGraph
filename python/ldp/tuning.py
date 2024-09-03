"""Deterministic offline search over typed graph literals."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Any

from .decision import DecisionGraph, EvaluationError
from .experiment import Score, run_case, score_traces
from .formats import fields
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
class SweepResult:
    """The baseline, selected declaration, and all evaluated alternatives."""

    baseline: Trial
    best: Trial
    graph: dict[str, Any]
    candidates: tuple[Trial, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "baseline": self.baseline.to_dict(),
            "best": self.best.to_dict(),
            "graph": self.graph,
            "candidates": [trial.to_dict() for trial in self.candidates],
        }


def _read_axes(space: object, literals: Mapping[str, Value]) -> dict[str, tuple[Value, ...]]:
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
            raise FormatError(f"sweep literal {name!r} must have a nonempty value array")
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


def _trial(graph: DecisionGraph, parameters: dict[str, Value], cases: Sequence[Case]) -> Trial:
    def traces() -> Iterator[Trace]:
        for case in cases:
            try:
                yield run_case(graph, case)
            except EvaluationError as error:
                raise EvaluationError(f"case {case.id!r}: {error}") from error
            except FormatError as error:
                raise FormatError(f"case {case.id!r}: {error}") from error

    frozen_parameters = MappingProxyType(parameters)
    try:
        return Trial(frozen_parameters, graph.fingerprint, score_traces(traces()))
    except EvaluationError as error:
        return Trial(frozen_parameters, graph.fingerprint, None, str(error))


def _rank(score: Score) -> tuple[int, int]:
    # Alternatives share the same expected outputs and therefore the same denominators.
    return score.matched_cases, score.matched_outputs


def tune_literals(graph: object, cases: Iterable[Case], space: object) -> SweepResult:
    """Score a bounded literal grid and retain the baseline on an exact tie."""
    compiled = DecisionGraph.from_dict(graph)
    spec = fields(graph, "graph", required={"schema", "nodes", "outputs"})
    literals = {
        node["id"]: scalar(node["value"], f"graph literal {node['id']!r}")
        for node in spec["nodes"] if node["op"] == "literal"
    }
    axes = _read_axes(space, literals)
    baseline_parameters = {name: literals[name] for name in axes}

    samples = tuple(cases)
    if not any(case.expected for case in samples):
        raise FormatError("sweep requires at least one labeled case")
    if len({case.id for case in samples}) != len(samples):
        raise FormatError("sweep dataset contains duplicate case IDs")

    baseline = _trial(compiled, baseline_parameters, samples)
    if baseline.score is None:
        raise EvaluationError(f"baseline: {baseline.error}")
    best = baseline
    best_rank = _rank(baseline.score)
    best_graph = spec
    candidates = []
    for combination in product(*axes.values()):
        parameters = dict(zip(axes, combination))
        if parameters == baseline_parameters:
            continue
        candidate = {
            **spec,
            "nodes": [
                {**node, "value": parameters[node["id"]]} if node["id"] in parameters else node
                for node in spec["nodes"]
            ],
        }
        trial = _trial(DecisionGraph.from_dict(candidate), parameters, samples)
        candidates.append(trial)
        if trial.score is not None and (rank := _rank(trial.score)) > best_rank:
            best, best_rank, best_graph = trial, rank, candidate
    return SweepResult(baseline, best, deepcopy(best_graph), tuple(candidates))
