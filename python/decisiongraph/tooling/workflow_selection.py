"""Select a bounded local workflow using disjoint training and holdout tasks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, encode, fields
from decisiongraph.values import FormatError, Kind, Value, integer, kind_of

from .episode import MAX_MODEL_TURNS, ToolEpisode
from .evaluation import ToolMetrics, _check_report_size
from .evaluation_data import MAX_CANDIDATES, MAX_CASES
from .protocol import MAX_EPISODE_TOOL_CALLS
from .workflow_comparison import ToolWorkflowComparison, compare_tool_workflows
from .workflow_data import ToolWorkflow
from .workflow_plan import plan_tool_workflow
from .workflow_suite import (
    ToolWorkflowEvaluation,
    ToolWorkflowSuite,
    WorkflowCase,
    _bind_cases,
    evaluate_tool_workflow,
)

_SCHEMA = "decisiongraph.tool-workflow-selection.v2"
_SELECTION_FIELDS = {
    "schema",
    "episode_sha256",
    "training_sha256",
    "holdout_sha256",
    "programs",
    "limits",
    "summary",
    "training",
    "holdout",
}
_MAX_EPISODES = MAX_CASES * (MAX_CANDIDATES + 3)
MAX_SELECTION_TURNS = _MAX_EPISODES * MAX_MODEL_TURNS
MAX_SELECTION_CALLS = _MAX_EPISODES * MAX_EPISODE_TOOL_CALLS


@dataclass(frozen=True, slots=True)
class WorkflowSelectionLimits:
    model_turns: int = MAX_SELECTION_TURNS
    tool_calls: int = MAX_SELECTION_CALLS
    plan_resources: bool = False

    def __post_init__(self) -> None:
        integer(
            self.model_turns, "workflow selection turn budget", 1, MAX_SELECTION_TURNS
        )
        integer(
            self.tool_calls, "workflow selection call budget", 0, MAX_SELECTION_CALLS
        )
        if not isinstance(self.plan_resources, bool):
            raise FormatError("workflow resource planning flag must be a boolean")

    def to_dict(self) -> dict[str, int | bool]:
        limits: dict[str, int | bool] = {
            "model_turns": self.model_turns,
            "tool_calls": self.tool_calls,
        }
        if self.plan_resources:
            limits["plan_resources"] = True
        return limits


_DEFAULT_SELECTION_LIMITS = WorkflowSelectionLimits()


@dataclass(frozen=True, slots=True)
class _WorkflowTrial:
    workflow_fingerprint: str
    evaluation_fingerprint: str
    metrics: ToolMetrics

    def to_dict(self) -> dict[str, object]:
        return {
            "workflow_sha256": self.workflow_fingerprint,
            "evaluation_sha256": self.evaluation_fingerprint,
            "metrics": self.metrics.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ToolWorkflowSelection:
    episode_fingerprint: str
    training_fingerprint: str
    holdout_fingerprint: str
    training: tuple[_WorkflowTrial, ...]
    selected_index: int
    holdout: ToolWorkflowComparison
    limits: WorkflowSelectionLimits
    reserved_turns: int
    reserved_calls: int

    def summary(self) -> dict[str, object]:
        measured = [trial.metrics for trial in self.training]
        measured.append(self.holdout.baseline.metrics())
        if self.selected_index:
            measured.append(self.holdout.candidate.metrics())
        return {
            "selected_index": self.selected_index,
            "selected_workflow_sha256": self.training[
                self.selected_index
            ].workflow_fingerprint,
            "reserved_model_turns": self.reserved_turns,
            "reserved_tool_calls": self.reserved_calls,
            "model_turns": sum(item.model_turns for item in measured),
            "tool_calls": sum(item.tool_calls for item in measured),
            "training_metrics": [item.metrics.to_dict() for item in self.training],
            "holdout": self.holdout.summary(),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "episode_sha256": self.episode_fingerprint,
            "training_sha256": self.training_fingerprint,
            "holdout_sha256": self.holdout_fingerprint,
            "limits": self.limits.to_dict(),
            "programs": [item.workflow_fingerprint for item in self.training],
            "summary": self.summary(),
            "training": [item.to_dict() for item in self.training],
            "holdout": self.holdout.to_dict(),
        }


def _input_identity(case: WorkflowCase) -> tuple[tuple[str, Kind, Value], ...]:
    return tuple(
        (name, kind_of(value), value) for name, value in sorted(case.inputs.items())
    )


def _suite_reservation(
    episode: ToolEpisode, workflow: ToolWorkflow, suite: ToolWorkflowSuite
) -> tuple[int, int]:
    turns = calls = 0
    for bound in _bind_cases(episode, workflow, suite):
        plan = plan_tool_workflow(bound)
        turns += plan.model_turns
        calls += plan.tool_calls
    return turns, calls


def _planned_reservation(
    episode: ToolEpisode,
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    programs: Sequence[ToolWorkflow],
) -> tuple[int, int]:
    train = [_suite_reservation(episode, program, training) for program in programs]
    holdout_turns, holdout_calls = _suite_reservation(episode, programs[0], holdout)
    alternatives = [
        _suite_reservation(episode, program, holdout) for program in programs[1:]
    ]
    return (
        sum(turns for turns, _calls in train)
        + holdout_turns
        + max((turns for turns, _calls in alternatives), default=0),
        sum(calls for _turns, calls in train)
        + holdout_calls
        + max((calls for _turns, calls in alternatives), default=0),
    )


def _reserve(
    episode: ToolEpisode,
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    programs: Sequence[ToolWorkflow],
    limits: WorkflowSelectionLimits,
) -> tuple[int, int]:
    train_count = integer(len(training.cases), "workflow training cases", 1, MAX_CASES)
    holdout_count = integer(len(holdout.cases), "workflow holdout cases", 1, MAX_CASES)
    train_ids = {case.id for case in training.cases}
    train_inputs = {_input_identity(case) for case in training.cases}
    if any(
        case.id in train_ids or _input_identity(case) in train_inputs
        for case in holdout.cases
    ):
        raise FormatError(
            "workflow training and holdout require distinct case IDs and typed inputs"
        )
    if limits.plan_resources:
        turns, calls = _planned_reservation(episode, training, holdout, programs)
    else:
        reserved_episodes = len(programs) * train_count + 2 * holdout_count
        turns = reserved_episodes * episode.limits.model_turns
        calls = reserved_episodes * episode.limits.tool_calls
    if turns > limits.model_turns or calls > limits.tool_calls:
        raise FormatError(
            f"workflow selection reserves {turns} turns and {calls} tool calls beyond budget"
        )
    return turns, calls


def _training_trial(
    episode: ToolEpisode, workflow: ToolWorkflow, training: ToolWorkflowSuite
) -> _WorkflowTrial:
    return _measured_trial(evaluate_tool_workflow(episode, workflow, training))


def _measured_trial(report: ToolWorkflowEvaluation) -> _WorkflowTrial:
    return _WorkflowTrial(
        report.workflow.fingerprint, document_hash(report.to_dict()), report.metrics()
    )


def _selection_programs(
    baseline: ToolWorkflow, candidates: Sequence[ToolWorkflow]
) -> tuple[ToolWorkflow, ...]:
    integer(len(candidates), "workflow candidate count", 1, MAX_CANDIDATES)
    programs = (baseline, *candidates)
    if len({item.fingerprint for item in programs}) != len(programs):
        raise FormatError("workflow selection requires distinct programs")
    return programs


def _winner(trials: Sequence[_WorkflowTrial]) -> int:
    return max(range(len(trials)), key=lambda index: trials[index].metrics.rank())


def _selection_report(
    episode: ToolEpisode,
    training: ToolWorkflowSuite,
    measured: tuple[_WorkflowTrial, ...],
    winner: int,
    paired: ToolWorkflowComparison,
    limits: WorkflowSelectionLimits,
    reservation: tuple[int, int],
) -> ToolWorkflowSelection:
    turns, calls = reservation
    result = ToolWorkflowSelection(
        episode.fingerprint,
        training.fingerprint,
        paired.baseline.suite.fingerprint,
        measured,
        winner,
        paired,
        limits,
        turns,
        calls,
    )
    _check_report_size(result.to_dict())
    return result


def select_tool_workflow(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    *,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
) -> ToolWorkflowSelection:
    """Rank on training outcomes and evaluate the locked winner on held-out tasks."""
    programs = _selection_programs(baseline, candidates)
    reservation = _reserve(episode, training, holdout, programs, limits)
    measured = tuple(
        _training_trial(episode, workflow, training) for workflow in programs
    )
    winner = _winner(measured)
    paired = compare_tool_workflows(episode, baseline, programs[winner], holdout)
    return _selection_report(
        episode, training, measured, winner, paired, limits, reservation
    )


def verify_tool_workflow_selection(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    raw: object,
    *,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
) -> ToolWorkflowSelection:
    """Verify input bindings, the training choice, and both holdout measurements."""
    integer(len(candidates), "workflow candidate count", 1, MAX_CANDIDATES)
    value = fields(raw, "workflow selection", required=_SELECTION_FIELDS)
    if value["schema"] != _SCHEMA:
        raise FormatError(f"workflow selection schema must be {_SCHEMA!r}")
    _verify_selection_inputs(
        value, episode, (baseline, *candidates), training, holdout, limits
    )
    replayed = select_tool_workflow(
        episode, baseline, candidates, training, holdout, limits=limits
    )
    if encode(value) != encode(replayed.to_dict()):
        raise ReplayMismatchError(
            "workflow selection differs from deterministic replay"
        )
    return replayed


def _verify_selection_inputs(
    value: dict[str, object],
    episode: ToolEpisode,
    programs: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    limits: WorkflowSelectionLimits,
) -> None:
    if (
        value["episode_sha256"] != episode.fingerprint
        or value["training_sha256"] != training.fingerprint
        or value["holdout_sha256"] != holdout.fingerprint
        or value["programs"] != [workflow.fingerprint for workflow in programs]
        or value["limits"] != limits.to_dict()
    ):
        raise ReplayMismatchError("workflow selection inputs differ")
