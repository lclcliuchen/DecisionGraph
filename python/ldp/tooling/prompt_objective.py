"""Rank offline prompt variants with a typed, replayable utility graph."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from operator import itemgetter

from ldp.decision import DecisionGraph
from ldp.experiment import ReplayMismatch, run_case
from ldp.formats import encode, fields
from ldp.records import Case, Trace
from ldp.values import FormatError, Kind, Value, number

from .episode import StopReason
from .evaluation import (
    _MAX_REPORT_BYTES,
    EvaluatedCase,
    ToolEvaluation,
    ToolMetrics,
    ToolPromptSearch,
    _check_report_size,
    _run_prompt_search,
)
from .evaluation_data import (
    PromptSearchSettings,
    PromptVariant,
    ToolReplyCache,
    ToolSuite,
)

_SCHEMA = "ldp.tool-prompt-optimization.v2"
_INPUTS = {
    "matched": Kind.BOOLEAN,
    "completed": Kind.BOOLEAN,
    "model_turns": Kind.NUMBER,
    "model_errors": Kind.NUMBER,
    "tool_calls": Kind.NUMBER,
    "tool_errors": Kind.NUMBER,
}


def _validate_objective(graph: DecisionGraph) -> None:
    for name, kind in graph.input_kinds.items():
        if _INPUTS.get(name) != kind:
            raise FormatError(f"unknown or mistyped prompt objective input {name!r}")
    outputs = {"utility": Kind.NUMBER}
    if "eligible" in graph.output_kinds:
        outputs["eligible"] = Kind.BOOLEAN
    if graph.output_kinds != outputs:
        raise FormatError(
            "prompt objective must output numeric utility and optional boolean eligible"
        )


def _case_inputs(record: EvaluatedCase) -> dict[str, Value]:
    totals = ToolMetrics.measure((record,))
    return {
        "matched": record.matched,
        "completed": record.transcript.stop_reason is StopReason.COMPLETED,
        "model_turns": float(totals.model_turns),
        "model_errors": float(totals.model_errors),
        "tool_calls": float(totals.tool_calls),
        "tool_errors": float(totals.tool_errors),
    }


@dataclass(frozen=True, slots=True)
class PromptUtility:
    prompt_id: str
    utility: Fraction
    eligible: bool
    traces: tuple[Trace, ...]

    def summary(self) -> dict[str, object]:
        return {
            "prompt": self.prompt_id,
            "mean_utility": float(self.utility),
            "eligible": self.eligible,
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.summary(), "cases": [trace.to_dict() for trace in self.traces]}


class _ObjectiveScorer:
    def __init__(self, graph: DecisionGraph):
        _validate_objective(graph)
        self.graph = graph
        self.evidence_bytes = 0

    def case(self, record: EvaluatedCase) -> Trace:
        observed = _case_inputs(record)
        case = Case.from_dict({
            "id": record.transcript.id,
            "inputs": {name: observed[name] for name in self.graph.input_kinds},
        })
        trace = run_case(self.graph, case)
        self.evidence_bytes += len(encode(trace.to_dict()))
        if self.evidence_bytes > _MAX_REPORT_BYTES:
            raise FormatError(
                "prompt objective graph traces exceed the report size limit"
            )
        return trace

    def measure(self, trial: ToolEvaluation) -> PromptUtility:
        traces = tuple(self.case(record) for record in trial.records)
        outputs = tuple(trace.evaluation.outputs for trace in traces)
        utility = sum(
            (Fraction(number(item["utility"], "case utility")) for item in outputs),
            Fraction(),
        ) / len(outputs)
        eligible = all(item.get("eligible", True) is True for item in outputs)
        return PromptUtility(trial.prompt.id, utility, eligible, traces)


@dataclass(frozen=True, slots=True)
class ToolPromptOptimization:
    graph_fingerprint: str
    search: ToolPromptSearch
    training: tuple[PromptUtility, ...]
    heldout: tuple[PromptUtility, ...]

    def summary(self) -> dict[str, object]:
        return {
            **self.search.summary(),
            "graph_sha256": self.graph_fingerprint,
            "training_utility": [score.summary() for score in self.training],
            "heldout_utility": [score.summary() for score in self.heldout],
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "graph_sha256": self.graph_fingerprint,
            "search": self.search.to_dict(),
            "training_utility": [score.to_dict() for score in self.training],
            "heldout_utility": [score.to_dict() for score in self.heldout],
        }


def optimize_tool_prompts(
    graph: DecisionGraph,
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    *,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> ToolPromptOptimization:
    """Choose by eligible training utility and measure only frozen prompts on holdout."""
    scorer = _ObjectiveScorer(graph)
    training_scores: tuple[PromptUtility, ...] = ()

    def choose(trials: tuple[ToolEvaluation, ...]) -> PromptVariant:
        nonlocal training_scores
        training_scores = tuple(scorer.measure(trial) for trial in trials)
        eligible = (
            (score.utility, trial.prompt)
            for score, trial in zip(training_scores, trials, strict=True)
            if score.eligible
        )
        winner = max(eligible, key=itemgetter(0), default=None)
        if winner is None:
            raise FormatError("prompt objective excluded every training prompt")
        return winner[1]

    search = _run_prompt_search(
        settings,
        training,
        holdout,
        fixtures,
        choose=choose,
        workers=workers,
        max_in_flight=max_in_flight,
    )
    heldout_scores = tuple(scorer.measure(trial) for trial in search.heldout)
    result = ToolPromptOptimization(
        graph.fingerprint, search, training_scores, heldout_scores
    )
    _check_report_size(result.to_dict())
    return result


def verify_tool_prompt_optimization(
    graph: DecisionGraph,
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    raw_report: object,
) -> ToolPromptOptimization:
    """Recompute request traces, scoring inputs, objective decisions and selection."""
    document = fields(
        raw_report,
        "prompt optimization report",
        required={
            "schema",
            "graph_sha256",
            "search",
            "training_utility",
            "heldout_utility",
        },
    )
    if document["schema"] != _SCHEMA:
        raise FormatError(f"prompt optimization schema must be {_SCHEMA!r}")
    if document["graph_sha256"] != graph.fingerprint:
        raise ReplayMismatch("prompt optimization graph identity differs")
    result = optimize_tool_prompts(graph, settings, training, holdout, fixtures)
    try:
        recorded = encode(document)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatch("prompt optimization report is not finite JSON") from error
    if recorded != encode(result.to_dict()):
        raise ReplayMismatch(
            "prompt optimization report differs from deterministic replay"
        )
    return result
