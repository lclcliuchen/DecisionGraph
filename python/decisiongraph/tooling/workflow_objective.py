"""Select local workflows with a typed, replayable quality and cost objective."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode, fields
from decisiongraph.records import Trace
from decisiongraph.values import FormatError, Kind, Value, integer

from .episode import ToolEpisode
from .evaluation import _check_report_size
from .evaluation_data import MAX_CANDIDATES
from .tool_expectations import observed_tool_calls
from .tool_objective import _ObjectiveScorer, _trial_utility
from .workflow_comparison import compare_tool_workflows
from .workflow_data import ToolWorkflow
from .workflow_selection import (
    _DEFAULT_SELECTION_LIMITS,
    _SELECTION_FIELDS,
    ToolWorkflowSelection,
    WorkflowSelectionLimits,
    _measured_trial,
    _reserve,
    _selection_programs,
    _selection_report,
    _verify_selection_inputs,
)
from .workflow_suite import (
    ToolWorkflowEvaluation,
    ToolWorkflowSuite,
    WorkflowCaseResult,
    evaluate_tool_workflow,
)

_SCHEMA = "decisiongraph.tool-workflow-optimization.v2"
_FIELDS = _SELECTION_FIELDS | {"graph_sha256", "training_utility", "holdout_utility"}
_EXTRA_INPUTS = {"outcome_matched": Kind.BOOLEAN, "calls_matched": Kind.BOOLEAN}


def _tool_columns(episode: ToolEpisode) -> dict[str, tuple[str, str]]:
    return {
        f"tool_{tool.name}_{metric}": (tool.name, metric)
        for tool in episode.tools
        for metric in ("calls", "errors")
    }


def _workflow_scorer(graph: DecisionGraph, episode: ToolEpisode) -> _ObjectiveScorer:
    inputs = {**_EXTRA_INPUTS, **dict.fromkeys(_tool_columns(episode), Kind.NUMBER)}
    return _ObjectiveScorer(graph, "workflow", extra_inputs=inputs)


def _case_observations(
    row: WorkflowCaseResult, columns: Mapping[str, tuple[str, str]]
) -> dict[str, Value]:
    observations: dict[str, Value] = {
        "outcome_matched": row.outcome_matched,
        "calls_matched": row.calls_matched,
    }
    if columns:
        counts: Counter[tuple[str, str]] = Counter()
        for call in observed_tool_calls(row.trace.transcript):
            counts[call.tool, "calls"] += 1
            if call.error is not None:
                counts[call.tool, "errors"] += 1
        observations.update(
            (name, float(counts[metric])) for name, metric in columns.items()
        )
    return observations


@dataclass(frozen=True, slots=True)
class WorkflowUtility:
    workflow_fingerprint: str
    utility: Fraction
    eligible: bool
    traces: tuple[Trace, ...]

    def summary(self) -> dict[str, object]:
        return {
            "workflow_sha256": self.workflow_fingerprint,
            "mean_utility": float(self.utility),
            "eligible": self.eligible,
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.summary(), "cases": [trace.to_dict() for trace in self.traces]}


@dataclass(frozen=True, slots=True)
class ToolWorkflowOptimization:
    graph_fingerprint: str
    selection: ToolWorkflowSelection
    training: tuple[WorkflowUtility, ...]
    holdout: tuple[WorkflowUtility, ...]

    def summary(self) -> dict[str, object]:
        return {
            **self.selection.summary(),
            "graph_sha256": self.graph_fingerprint,
            "training_utility": [trial.summary() for trial in self.training],
            "holdout_utility": [trial.summary() for trial in self.holdout],
        }

    def to_dict(self) -> dict[str, object]:
        return {
            **self.selection.to_dict(),
            "schema": _SCHEMA,
            "graph_sha256": self.graph_fingerprint,
            "training_utility": [trial.to_dict() for trial in self.training],
            "holdout_utility": [trial.to_dict() for trial in self.holdout],
        }


def _measure_workflow(
    scorer: _ObjectiveScorer, evaluation: ToolWorkflowEvaluation
) -> WorkflowUtility:
    columns = {
        name: metric
        for name, metric in _tool_columns(evaluation.episode).items()
        if name in scorer.graph.input_kinds
    }
    traces = tuple(
        scorer.case(row._as_evaluated_case(), _case_observations(row, columns))
        for row in evaluation.results
    )
    utility, eligible = _trial_utility(traces)
    return WorkflowUtility(evaluation.workflow.fingerprint, utility, eligible, traces)


def _choose_utility(scores: Sequence[WorkflowUtility]) -> int:
    selected = max(
        (index for index, score in enumerate(scores) if score.eligible),
        key=lambda index: scores[index].utility,
        default=None,
    )
    if selected is None:
        raise FormatError("workflow objective excluded every training program")
    return selected


def _optimization_report(
    graph_fingerprint: str,
    selection: ToolWorkflowSelection,
    training: tuple[WorkflowUtility, ...],
    holdout: tuple[WorkflowUtility, ...],
) -> ToolWorkflowOptimization:
    result = ToolWorkflowOptimization(graph_fingerprint, selection, training, holdout)
    _check_report_size(result.to_dict())
    return result


def optimize_tool_workflows(
    graph: DecisionGraph,
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    *,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
) -> ToolWorkflowOptimization:
    """Maximize eligible mean training utility and measure the frozen holdout pair."""
    scorer = _workflow_scorer(graph, episode)
    programs = _selection_programs(baseline, candidates)
    reservation = _reserve(episode, training, holdout, programs, limits)
    measured = []
    scores = []
    for program in programs:
        evaluation = evaluate_tool_workflow(episode, program, training)
        measured.append(_measured_trial(evaluation))
        scores.append(_measure_workflow(scorer, evaluation))
    selected = _choose_utility(scores)
    paired = compare_tool_workflows(episode, baseline, programs[selected], holdout)
    heldout = (paired.baseline, paired.candidate) if selected else (paired.baseline,)
    selection = _selection_report(
        episode, training, tuple(measured), selected, paired, limits, reservation
    )
    return _optimization_report(
        graph.fingerprint,
        selection,
        tuple(scores),
        tuple(_measure_workflow(scorer, trial) for trial in heldout),
    )


def verify_tool_workflow_optimization(
    graph: DecisionGraph,
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    raw: object,
    *,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
) -> ToolWorkflowOptimization:
    """Recompute the trial observations, eligibility, utilities, and frozen choice."""
    integer(len(candidates), "workflow candidate count", 1, MAX_CANDIDATES)
    value = fields(raw, "workflow optimization", required=_FIELDS)
    if value["schema"] != _SCHEMA:
        raise FormatError(f"workflow optimization schema must be {_SCHEMA!r}")
    if value["graph_sha256"] != graph.fingerprint:
        raise ReplayMismatchError("workflow optimization graph identity differs")
    _verify_selection_inputs(
        value, episode, (baseline, *candidates), training, holdout, limits
    )
    try:
        recorded = encode(value)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatchError(
            "workflow optimization report is not finite JSON"
        ) from error
    replayed = optimize_tool_workflows(
        graph, episode, baseline, candidates, training, holdout, limits=limits
    )
    if recorded != encode(replayed.to_dict()):
        raise ReplayMismatchError(
            "workflow optimization differs from deterministic replay"
        )
    return replayed
