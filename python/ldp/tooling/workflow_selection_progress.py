"""Save completed workflow trials and preserve the choice before holdout runs."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

from ldp.decision import DecisionGraph
from ldp.experiment import ReplayMismatchError
from ldp.formats import document_hash, fields
from ldp.values import FormatError, integer

from .episode import ToolEpisode
from .evaluation_data import MAX_CANDIDATES
from .protocol import digest
from .tool_objective import _ObjectiveScorer
from .workflow_comparison import ToolWorkflowComparison
from .workflow_data import ToolWorkflow
from .workflow_objective import (
    _EXTRA_INPUTS,
    ToolWorkflowOptimization,
    WorkflowUtility,
    _choose_utility,
    _measure_workflow,
    _optimization_report,
)
from .workflow_selection import (
    _DEFAULT_SELECTION_LIMITS,
    ToolWorkflowSelection,
    WorkflowSelectionLimits,
    _measured_trial,
    _reserve,
    _selection_programs,
    _selection_report,
    _training_trial,
    _winner,
    _WorkflowTrial,
)
from .workflow_suite import (
    ToolWorkflowEvaluation,
    ToolWorkflowSuite,
    evaluate_tool_workflow,
)

_SCHEMA = "ldp.tool-workflow-selection-checkpoint.v2"
_OBJECTIVE_SCHEMA = "ldp.tool-workflow-optimization-checkpoint.v2"
_MAX_TRIALS = MAX_CANDIDATES + 3
_FIELDS = {
    "schema",
    "binding_sha256",
    "program_count",
    "training_reports",
    "selected_index",
    "holdout_reports",
}


def _report_digests(raw: object, label: str, maximum: int) -> tuple[str, ...]:
    if not isinstance(raw, list) or len(raw) > maximum:
        raise FormatError(f"{label} must be an ordered report prefix")
    return tuple(digest(value, label) for value in raw)


@dataclass(frozen=True, slots=True)
class ToolWorkflowSelectionCheckpoint:
    binding_fingerprint: str
    program_count: int
    training_reports: tuple[str, ...]
    selected_index: int | None
    holdout_reports: tuple[str, ...]
    graph_fingerprint: str | None = None

    def __post_init__(self) -> None:
        integer(
            self.program_count, "workflow checkpoint programs", 2, MAX_CANDIDATES + 1
        )
        if self.graph_fingerprint is not None:
            digest(self.graph_fingerprint, "workflow objective graph SHA-256")
        if self.selected_index is None:
            if len(self.training_reports) >= self.program_count or self.holdout_reports:
                raise FormatError(
                    "workflow selection must lock the training choice before holdout"
                )
            return
        if (
            len(self.training_reports) != self.program_count
            or len(self.holdout_reports) > self.expected_holdout_trials
        ):
            raise FormatError(
                "workflow selection checkpoint contains an invalid holdout prefix"
            )
        integer(
            self.selected_index, "selected workflow index", 0, self.program_count - 1
        )

    @classmethod
    def from_dict(cls, raw: object) -> ToolWorkflowSelectionCheckpoint:
        value = fields(
            raw,
            "workflow selection checkpoint",
            required=_FIELDS,
            optional={"graph_sha256"},
        )
        graph = None
        if value["schema"] == _OBJECTIVE_SCHEMA:
            graph = digest(
                value.get("graph_sha256"), "workflow objective graph SHA-256"
            )
        elif value["schema"] != _SCHEMA or "graph_sha256" in value:
            raise FormatError(
                f"workflow checkpoint must match {_SCHEMA!r} or {_OBJECTIVE_SCHEMA!r}"
            )
        count = integer(
            value["program_count"],
            "workflow checkpoint programs",
            2,
            MAX_CANDIDATES + 1,
        )
        choice = value["selected_index"]
        return cls(
            digest(value["binding_sha256"], "workflow selection binding SHA-256"),
            count,
            _report_digests(
                value["training_reports"], "workflow training report SHA-256", count
            ),
            integer(choice, "selected workflow index", 0, count - 1)
            if choice is not None
            else None,
            _report_digests(
                value["holdout_reports"], "workflow holdout report SHA-256", 2
            ),
            graph,
        )

    @property
    def expected_holdout_trials(self) -> int:
        return 1 if self.selected_index == 0 else 2

    @property
    def complete(self) -> bool:
        return (
            self.selected_index is not None
            and len(self.holdout_reports) == self.expected_holdout_trials
        )

    def summary(self) -> dict[str, object]:
        result: dict[str, object] = {
            "programs": self.program_count,
            "completed_training_trials": len(self.training_reports),
            "selected_index": self.selected_index,
            "completed_holdout_trials": len(self.holdout_reports),
            "complete": self.complete,
        }
        if self.graph_fingerprint is not None:
            result["graph_sha256"] = self.graph_fingerprint
        return result

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": _SCHEMA if self.graph_fingerprint is None else _OBJECTIVE_SCHEMA,
            "binding_sha256": self.binding_fingerprint,
            "program_count": self.program_count,
            "training_reports": list(self.training_reports),
            "selected_index": self.selected_index,
            "holdout_reports": list(self.holdout_reports),
        }
        if self.graph_fingerprint is not None:
            result["graph_sha256"] = self.graph_fingerprint
        return result


_Report = TypeVar("_Report", _WorkflowTrial, ToolWorkflowEvaluation)


@dataclass(frozen=True, slots=True)
class _MeasuredTrial(Generic[_Report]):
    report: _Report
    fingerprint: str
    utility: WorkflowUtility | None = None


def _utilities(
    trials: Sequence[_MeasuredTrial[_Report]],
) -> tuple[WorkflowUtility, ...]:
    values = tuple(trial.utility for trial in trials if trial.utility is not None)
    assert len(values) == len(trials)
    return values


@dataclass(frozen=True, slots=True)
class _SelectionPlan:
    episode: ToolEpisode
    programs: tuple[ToolWorkflow, ...]
    training: ToolWorkflowSuite
    holdout: ToolWorkflowSuite
    limits: WorkflowSelectionLimits
    reservation: tuple[int, int]
    scorer: _ObjectiveScorer | None = None

    @property
    def graph_fingerprint(self) -> str | None:
        return None if self.scorer is None else self.scorer.graph.fingerprint

    @property
    def fingerprint(self) -> str:
        inputs: dict[str, object] = {
            "episode_sha256": self.episode.fingerprint,
            "programs": [program.fingerprint for program in self.programs],
            "training_sha256": self.training.fingerprint,
            "holdout_sha256": self.holdout.fingerprint,
            "limits": self.limits.to_dict(),
        }
        if (graph := self.graph_fingerprint) is not None:
            inputs["graph_sha256"] = graph
        return document_hash(inputs)

    def holdout_programs(self, winner: int) -> tuple[ToolWorkflow, ...]:
        return (
            (self.programs[0], self.programs[winner]) if winner else (self.programs[0],)
        )

    def _measure(
        self,
        report: _Report,
        evaluation_fingerprint: str,
        evaluation: ToolWorkflowEvaluation,
    ) -> _MeasuredTrial[_Report]:
        if self.scorer is None:
            return _MeasuredTrial(report, evaluation_fingerprint)
        utility = _measure_workflow(self.scorer, evaluation)
        fingerprint = document_hash({
            "evaluation_sha256": evaluation_fingerprint,
            "utility": utility.to_dict(),
        })
        return _MeasuredTrial(report, fingerprint, utility)

    def training_trial(self, program: ToolWorkflow) -> _MeasuredTrial[_WorkflowTrial]:
        if self.scorer is None:
            trial = _training_trial(self.episode, program, self.training)
            return _MeasuredTrial(trial, trial.evaluation_fingerprint)
        evaluation = evaluate_tool_workflow(self.episode, program, self.training)
        trial = _measured_trial(evaluation)
        return self._measure(trial, trial.evaluation_fingerprint, evaluation)

    def holdout_trial(
        self, program: ToolWorkflow
    ) -> _MeasuredTrial[ToolWorkflowEvaluation]:
        report = evaluate_tool_workflow(self.episode, program, self.holdout)
        return self._measure(report, document_hash(report.to_dict()), report)

    def winner(self, trials: Sequence[_MeasuredTrial[_WorkflowTrial]]) -> int:
        if self.scorer is None:
            return _winner(tuple(trial.report for trial in trials))
        return _choose_utility(_utilities(trials))


def _plan(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    limits: WorkflowSelectionLimits,
    objective: DecisionGraph | None = None,
) -> _SelectionPlan:
    programs = _selection_programs(baseline, candidates)
    reservation = _reserve(episode, training, holdout, len(programs), limits)
    scorer = (
        None
        if objective is None
        else _ObjectiveScorer(objective, "workflow", extra_inputs=_EXTRA_INPUTS)
    )
    return _SelectionPlan(
        episode, programs, training, holdout, limits, reservation, scorer
    )


def _restore(
    plan: _SelectionPlan,
    checkpoint: ToolWorkflowSelectionCheckpoint,
) -> tuple[
    list[_MeasuredTrial[_WorkflowTrial]],
    list[_MeasuredTrial[ToolWorkflowEvaluation]],
]:
    if (
        checkpoint.binding_fingerprint != plan.fingerprint
        or checkpoint.program_count != len(plan.programs)
        or checkpoint.graph_fingerprint != plan.graph_fingerprint
    ):
        raise ReplayMismatchError("workflow selection checkpoint inputs differ")
    measured = []
    for program, recorded in zip(
        plan.programs, checkpoint.training_reports, strict=False
    ):
        trial = plan.training_trial(program)
        if trial.fingerprint != recorded:
            raise ReplayMismatchError(
                "workflow selection checkpoint training report differs"
            )
        measured.append(trial)
    holdout = []
    if checkpoint.selected_index is not None:
        if plan.winner(measured) != checkpoint.selected_index:
            raise ReplayMismatchError("workflow selection checkpoint winner differs")
        programs = plan.holdout_programs(checkpoint.selected_index)
        for program, recorded in zip(
            programs, checkpoint.holdout_reports, strict=False
        ):
            report = plan.holdout_trial(program)
            if report.fingerprint != recorded:
                raise ReplayMismatchError(
                    "workflow selection checkpoint holdout report differs"
                )
            holdout.append(report)
    return measured, holdout


def iter_tool_workflow_selection(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    *,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
    resume: ToolWorkflowSelectionCheckpoint | None = None,
    max_new_trials: int = 1,
    objective: DecisionGraph | None = None,
) -> Iterator[ToolWorkflowSelectionCheckpoint]:
    """Verify saved trials and yield each new checkpoint with an optional objective."""
    remaining = integer(max_new_trials, "new workflow trials", 0, _MAX_TRIALS)
    plan = _plan(episode, baseline, candidates, training, holdout, limits, objective)
    saved = resume or ToolWorkflowSelectionCheckpoint(
        plan.fingerprint, len(plan.programs), (), None, (), plan.graph_fingerprint
    )
    measured, heldout = _restore(plan, saved)
    if remaining == 0 or saved.complete:
        yield saved
        return

    for program in plan.programs[len(measured) :]:
        trial = plan.training_trial(program)
        measured.append(trial)
        winner = plan.winner(measured) if len(measured) == len(plan.programs) else None
        saved = replace(
            saved,
            training_reports=(*saved.training_reports, trial.fingerprint),
            selected_index=winner,
        )
        yield saved
        remaining -= 1
        if remaining == 0:
            return

    assert saved.selected_index is not None
    for program in plan.holdout_programs(saved.selected_index)[len(heldout) :]:
        report = plan.holdout_trial(program)
        saved = replace(
            saved,
            holdout_reports=(*saved.holdout_reports, report.fingerprint),
        )
        yield saved
        remaining -= 1
        if remaining == 0:
            return


def complete_tool_workflow_selection(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    checkpoint: ToolWorkflowSelectionCheckpoint,
    *,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
) -> ToolWorkflowSelection:
    """Revalidate a completed checkpoint and construct its ordinary selection report."""
    plan = _plan(episode, baseline, candidates, training, holdout, limits)
    measured, heldout = _restore(plan, checkpoint)
    return _complete_selection(plan, checkpoint, measured, heldout)


def _complete_selection(
    plan: _SelectionPlan,
    checkpoint: ToolWorkflowSelectionCheckpoint,
    measured: Sequence[_MeasuredTrial[_WorkflowTrial]],
    heldout: Sequence[_MeasuredTrial[ToolWorkflowEvaluation]],
) -> ToolWorkflowSelection:
    winner = checkpoint.selected_index
    if not checkpoint.complete or winner is None:
        raise FormatError("workflow selection checkpoint is incomplete")
    paired = ToolWorkflowComparison(heldout[0].report, heldout[-1].report)
    return _selection_report(
        plan.episode,
        plan.training,
        tuple(trial.report for trial in measured),
        winner,
        paired,
        plan.limits,
        plan.reservation,
    )


def complete_tool_workflow_optimization(
    graph: DecisionGraph,
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    checkpoint: ToolWorkflowSelectionCheckpoint,
    *,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
) -> ToolWorkflowOptimization:
    """Revalidate a completed graph-bound checkpoint and construct its report."""
    plan = _plan(episode, baseline, candidates, training, holdout, limits, graph)
    measured, heldout = _restore(plan, checkpoint)
    selection = _complete_selection(plan, checkpoint, measured, heldout)
    return _optimization_report(
        graph.fingerprint, selection, _utilities(measured), _utilities(heldout)
    )
