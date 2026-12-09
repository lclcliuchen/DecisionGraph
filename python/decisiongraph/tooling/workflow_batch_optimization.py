"""Measure and verify workflow batching against observed task behavior."""

from __future__ import annotations

from dataclasses import dataclass

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, encode, fields
from decisiongraph.values import FormatError

from .episode import ToolEpisode
from .evaluation import _check_report_size
from .evaluation_data import MAX_CANDIDATES
from .tool_expectations import _tool_dispatches
from .workflow import ToolWorkflowTrace
from .workflow_batching import (
    _DEFAULT_GROUP_SIZE,
    WorkflowBatchProposal,
    propose_tool_workflow_batches,
)
from .workflow_data import ToolWorkflow
from .workflow_selection import (
    _DEFAULT_SELECTION_LIMITS,
    WorkflowSelectionLimits,
    _measured_trial,
    _reserve,
    _WorkflowTrial,
)
from .workflow_suite import (
    ToolWorkflowEvaluation,
    ToolWorkflowSuite,
    evaluate_tool_workflow,
)

_SCHEMA = "decisiongraph.tool-workflow-batch-optimization.v2"
_FIELDS = {
    "schema",
    "episode_sha256",
    "baseline_sha256",
    "training_sha256",
    "holdout_sha256",
    "max_candidates",
    "limits",
    "summary",
    "proposals",
    "training_baseline",
    "training",
    "holdout_baseline",
    "holdout",
}


def _observation(trace: ToolWorkflowTrace) -> dict[str, object]:
    transcript = trace.transcript
    return {
        "stop_reason": transcript.stop_reason,
        "final_text": transcript.summary()["final_text"],
        "outputs": dict(trace.outputs) if trace.outputs is not None else None,
        "model_errors": [
            attempt.error for attempt in transcript.attempts if attempt.error
        ],
        "dispatch": [
            (call.to_dict(), result.to_dict())
            for _, call, result in _tool_dispatches(transcript)
        ],
    }


@dataclass(frozen=True, slots=True)
class WorkflowBatchDifference:
    case_id: str
    observations: tuple[str, ...]
    baseline_trace_fingerprint: str
    candidate_trace_fingerprint: str

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "observations": list(self.observations),
            "baseline_trace_sha256": self.baseline_trace_fingerprint,
            "candidate_trace_sha256": self.candidate_trace_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class WorkflowBatchMeasurement:
    trial: _WorkflowTrial
    saved_turns: int
    differences: tuple[WorkflowBatchDifference, ...]

    @property
    def improved(self) -> bool:
        return self.saved_turns > 0 and not self.differences

    def to_dict(self) -> dict[str, object]:
        return {
            **self.trial.to_dict(),
            "saved_model_turns": self.saved_turns,
            "differences": [difference.to_dict() for difference in self.differences],
        }


def _measure(
    baseline: ToolWorkflowEvaluation, candidate: ToolWorkflowEvaluation
) -> WorkflowBatchMeasurement:
    differences = []
    for before, after in zip(baseline.results, candidate.results, strict=True):
        previous = _observation(before.trace)
        current = _observation(after.trace)
        observed = tuple(
            name
            for name, value in previous.items()
            if encode(value) != encode(current[name])
        )
        if observed:
            differences.append(
                WorkflowBatchDifference(
                    before.trace.transcript.id,
                    observed,
                    document_hash(before.trace.to_dict()),
                    document_hash(after.trace.to_dict()),
                )
            )
    trial = _measured_trial(candidate)
    return WorkflowBatchMeasurement(
        trial,
        baseline.metrics().model_turns - trial.metrics.model_turns,
        tuple(differences),
    )


@dataclass(frozen=True, slots=True)
class ToolWorkflowBatchOptimization:
    episode_fingerprint: str
    training_fingerprint: str
    holdout_fingerprint: str
    baseline: ToolWorkflow
    proposals: tuple[WorkflowBatchProposal, ...]
    training_baseline: _WorkflowTrial
    training: tuple[WorkflowBatchMeasurement, ...]
    selected_index: int | None
    holdout_baseline: _WorkflowTrial
    holdout: WorkflowBatchMeasurement
    max_candidates: int
    limits: WorkflowSelectionLimits
    reserved_turns: int
    reserved_calls: int
    max_group_size: int = _DEFAULT_GROUP_SIZE

    @property
    def workflow(self) -> ToolWorkflow:
        if self.selected_index is not None and self.holdout.improved:
            return self.proposals[self.selected_index].workflow
        return self.baseline

    def summary(self) -> dict[str, object]:
        trials = [
            self.training_baseline,
            *(entry.trial for entry in self.training),
            self.holdout_baseline,
        ]
        if self.selected_index is not None:
            trials.append(self.holdout.trial)
        return {
            "proposals": len(self.proposals),
            "selected_index": self.selected_index,
            "accepted": self.holdout.improved,
            "workflow_sha256": self.workflow.fingerprint,
            "training_saved_model_turns": [
                entry.saved_turns for entry in self.training
            ],
            "holdout_saved_model_turns": self.holdout.saved_turns,
            "holdout_changed_cases": len(self.holdout.differences),
            "reserved_model_turns": self.reserved_turns,
            "reserved_tool_calls": self.reserved_calls,
            "model_turns": sum(trial.metrics.model_turns for trial in trials),
            "tool_calls": sum(trial.metrics.tool_calls for trial in trials),
        }

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "schema": _SCHEMA,
            "episode_sha256": self.episode_fingerprint,
            "baseline_sha256": self.baseline.fingerprint,
            "training_sha256": self.training_fingerprint,
            "holdout_sha256": self.holdout_fingerprint,
            "max_candidates": self.max_candidates,
            "limits": self.limits.to_dict(),
            "summary": self.summary(),
            "proposals": [
                {
                    "calls": list(item.call_ids),
                    "group_id": item.group_id,
                    "workflow_sha256": item.workflow.fingerprint,
                }
                for item in self.proposals
            ],
            "training_baseline": self.training_baseline.to_dict(),
            "training": [trial.to_dict() for trial in self.training],
            "holdout_baseline": self.holdout_baseline.to_dict(),
            "holdout": self.holdout.to_dict(),
        }
        if self.max_group_size != _DEFAULT_GROUP_SIZE:
            document["max_group_size"] = self.max_group_size
        return document


def optimize_tool_workflow_batches(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    *,
    max_candidates: int = MAX_CANDIDATES,
    max_group_size: int = _DEFAULT_GROUP_SIZE,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
) -> ToolWorkflowBatchOptimization:
    """Choose an independent call group on training and validate it on holdout."""
    proposals = propose_tool_workflow_batches(
        baseline, max_candidates=max_candidates, max_group_size=max_group_size
    )
    programs = (baseline, *(proposal.workflow for proposal in proposals))
    turns, calls = _reserve(episode, training, holdout, programs, limits)
    train_baseline = evaluate_tool_workflow(episode, baseline, training)
    measured = tuple(
        _measure(
            train_baseline, evaluate_tool_workflow(episode, option.workflow, training)
        )
        for option in proposals
    )
    selected = max(
        (index for index, score in enumerate(measured) if score.improved),
        key=lambda index: measured[index].saved_turns,
        default=None,
    )
    holdout_baseline = evaluate_tool_workflow(episode, baseline, holdout)
    holdout_program = (
        holdout_baseline
        if selected is None
        else evaluate_tool_workflow(episode, proposals[selected].workflow, holdout)
    )
    result = ToolWorkflowBatchOptimization(
        episode.fingerprint,
        training.fingerprint,
        holdout.fingerprint,
        baseline,
        proposals,
        _measured_trial(train_baseline),
        measured,
        selected,
        _measured_trial(holdout_baseline),
        _measure(holdout_baseline, holdout_program),
        max_candidates,
        limits,
        turns,
        calls,
        max_group_size,
    )
    _check_report_size(result.to_dict())
    return result


def verify_tool_workflow_batch_optimization(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    training: ToolWorkflowSuite,
    holdout: ToolWorkflowSuite,
    raw: object,
    *,
    max_candidates: int = MAX_CANDIDATES,
    max_group_size: int = _DEFAULT_GROUP_SIZE,
    limits: WorkflowSelectionLimits = _DEFAULT_SELECTION_LIMITS,
) -> ToolWorkflowBatchOptimization:
    """Regenerate the proposals and verify measurements, selection and promotion."""
    report = fields(
        raw,
        "workflow batch optimization",
        required=_FIELDS,
        optional={"max_group_size"},
    )
    if report["schema"] != _SCHEMA:
        raise FormatError(f"workflow batch optimization schema must be {_SCHEMA!r}")
    supplied = (
        episode.fingerprint,
        baseline.fingerprint,
        training.fingerprint,
        holdout.fingerprint,
        max_candidates,
        limits.to_dict(),
        max_group_size,
    )
    recorded = tuple(
        report[name]
        for name in (
            "episode_sha256",
            "baseline_sha256",
            "training_sha256",
            "holdout_sha256",
            "max_candidates",
            "limits",
        )
    )
    recorded += (report.get("max_group_size", _DEFAULT_GROUP_SIZE),)
    if supplied != recorded:
        raise ReplayMismatchError("workflow batch optimization inputs differ")
    try:
        document = encode(report)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatchError(
            "workflow batch optimization report is not finite JSON"
        ) from error
    result = optimize_tool_workflow_batches(
        episode,
        baseline,
        training,
        holdout,
        max_candidates=max_candidates,
        max_group_size=max_group_size,
        limits=limits,
    )
    if document != encode(result.to_dict()):
        raise ReplayMismatchError(
            "workflow batch optimization differs from deterministic replay"
        )
    return result
