"""Save completed workflow trials and preserve the choice before holdout runs."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from ldp.experiment import ReplayMismatchError
from ldp.formats import document_hash, fields
from ldp.values import FormatError, integer

from .episode import ToolEpisode
from .evaluation_data import MAX_CANDIDATES
from .protocol import digest
from .workflow_comparison import ToolWorkflowComparison
from .workflow_data import ToolWorkflow
from .workflow_selection import (
    _DEFAULT_SELECTION_LIMITS,
    ToolWorkflowSelection,
    WorkflowSelectionLimits,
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
_MAX_TRIALS = MAX_CANDIDATES + 3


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

    def __post_init__(self) -> None:
        if self.selected_index is None:
            if len(self.training_reports) >= self.program_count or self.holdout_reports:
                raise FormatError(
                    "workflow selection must lock the training choice before holdout"
                )
        elif (
            len(self.training_reports) != self.program_count
            or not 0 <= self.selected_index < self.program_count
            or len(self.holdout_reports) > self.expected_holdout_trials
        ):
            raise FormatError(
                "workflow selection checkpoint contains an invalid holdout prefix"
            )

    @classmethod
    def from_dict(cls, raw: object) -> ToolWorkflowSelectionCheckpoint:
        value = fields(
            raw,
            "workflow selection checkpoint",
            required={
                "schema",
                "binding_sha256",
                "program_count",
                "training_reports",
                "selected_index",
                "holdout_reports",
            },
        )
        if value["schema"] != _SCHEMA:
            raise FormatError(
                f"workflow selection checkpoint schema must be {_SCHEMA!r}"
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
        return {
            "programs": self.program_count,
            "completed_training_trials": len(self.training_reports),
            "selected_index": self.selected_index,
            "completed_holdout_trials": len(self.holdout_reports),
            "complete": self.complete,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "binding_sha256": self.binding_fingerprint,
            "program_count": self.program_count,
            "training_reports": list(self.training_reports),
            "selected_index": self.selected_index,
            "holdout_reports": list(self.holdout_reports),
        }


@dataclass(frozen=True, slots=True)
class _SelectionPlan:
    episode: ToolEpisode
    programs: tuple[ToolWorkflow, ...]
    training: ToolWorkflowSuite
    holdout: ToolWorkflowSuite
    limits: WorkflowSelectionLimits
    reservation: tuple[int, int]

    @property
    def fingerprint(self) -> str:
        return document_hash({
            "episode_sha256": self.episode.fingerprint,
            "programs": [program.fingerprint for program in self.programs],
            "training_sha256": self.training.fingerprint,
            "holdout_sha256": self.holdout.fingerprint,
            "limits": self.limits.to_dict(),
        })

    def holdout_programs(self, winner: int) -> tuple[ToolWorkflow, ...]:
        return (
            (self.programs[0], self.programs[winner]) if winner else (self.programs[0],)
        )


def _plan(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidates: Sequence[ToolWorkflow],
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    limits: WorkflowSelectionLimits,
) -> _SelectionPlan:
    programs = _selection_programs(baseline, candidates)
    reservation = _reserve(episode, training, holdout, len(programs), limits)
    return _SelectionPlan(episode, programs, training, holdout, limits, reservation)


def _restore(
    plan: _SelectionPlan,
    checkpoint: ToolWorkflowSelectionCheckpoint,
) -> tuple[list[_WorkflowTrial], list[ToolWorkflowEvaluation]]:
    if (
        checkpoint.binding_fingerprint != plan.fingerprint
        or checkpoint.program_count != len(plan.programs)
    ):
        raise ReplayMismatchError("workflow selection checkpoint inputs differ")
    measured = []
    for program, recorded in zip(
        plan.programs, checkpoint.training_reports, strict=False
    ):
        trial = _training_trial(plan.episode, program, plan.training)
        if trial.evaluation_fingerprint != recorded:
            raise ReplayMismatchError(
                "workflow selection checkpoint training report differs"
            )
        measured.append(trial)
    holdout = []
    if checkpoint.selected_index is not None:
        if _winner(measured) != checkpoint.selected_index:
            raise ReplayMismatchError("workflow selection checkpoint winner differs")
        programs = plan.holdout_programs(checkpoint.selected_index)
        for program, recorded in zip(
            programs, checkpoint.holdout_reports, strict=False
        ):
            report = evaluate_tool_workflow(plan.episode, program, plan.holdout)
            if document_hash(report.to_dict()) != recorded:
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
) -> Iterator[ToolWorkflowSelectionCheckpoint]:
    """Verify saved trials and yield a checkpoint after each new completed trial."""
    remaining = integer(max_new_trials, "new workflow trials", 0, _MAX_TRIALS)
    plan = _plan(episode, baseline, candidates, training, holdout, limits)
    saved = resume or ToolWorkflowSelectionCheckpoint(
        plan.fingerprint, len(plan.programs), (), None, ()
    )
    measured, heldout = _restore(plan, saved)
    if remaining == 0 or saved.complete:
        yield saved
        return

    for program in plan.programs[len(measured) :]:
        trial = _training_trial(episode, program, training)
        measured.append(trial)
        winner = _winner(measured) if len(measured) == len(plan.programs) else None
        saved = replace(
            saved,
            training_reports=(*saved.training_reports, trial.evaluation_fingerprint),
            selected_index=winner,
        )
        yield saved
        remaining -= 1
        if remaining == 0:
            return

    assert saved.selected_index is not None
    for program in plan.holdout_programs(saved.selected_index)[len(heldout) :]:
        report = evaluate_tool_workflow(episode, program, holdout)
        saved = replace(
            saved,
            holdout_reports=(*saved.holdout_reports, document_hash(report.to_dict())),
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
    if not checkpoint.complete or checkpoint.selected_index is None:
        raise FormatError("workflow selection checkpoint is incomplete")
    paired = ToolWorkflowComparison(heldout[0], heldout[-1])
    return _selection_report(
        episode,
        training,
        tuple(measured),
        checkpoint.selected_index,
        paired,
        limits,
        plan.reservation,
    )
