"""Explain task failures from a verified workflow evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import starmap, zip_longest

from ldp.experiment import ReplayMismatchError
from ldp.formats import document_hash, encode, fields
from ldp.values import FormatError

from .episode import StopReason, ToolEpisode, ToolTranscript
from .evaluation import _check_report_size
from .tool_expectations import ExpectedToolResult, _tool_dispatches
from .workflow_data import ToolWorkflow
from .workflow_suite import (
    ToolWorkflowSuite,
    WorkflowCase,
    WorkflowCaseResult,
    WorkflowOutcomeMismatch,
    _outcome_mismatches,
    verify_tool_workflow_evaluation,
)

_SCHEMA = "ldp.tool-workflow-diagnostics.v2"


class WorkflowCallIssue(StrEnum):
    MISSING_CALL = "missing_call"
    UNEXPECTED_CALL = "unexpected_call"
    TOOL_NAME = "tool_name"
    TOOL_ERROR = "tool_error"


@dataclass(frozen=True, slots=True)
class WorkflowCallMismatch:
    issue: WorkflowCallIssue
    index: int
    expected: ExpectedToolResult | None
    actual: ExpectedToolResult | None
    model_turn: int | None = None
    call_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "issue": self.issue,
            "index": self.index,
            "expected": self.expected.to_dict() if self.expected else None,
            "actual": self.actual.to_dict() if self.actual else None,
            "model_turn": self.model_turn,
            "call_id": self.call_id,
        }


@dataclass(frozen=True, slots=True)
class WorkflowCaseDiagnosis:
    id: str
    case_fingerprint: str
    trace_fingerprint: str
    stop_reason: StopReason
    outcome_mismatches: tuple[WorkflowOutcomeMismatch, ...]
    call_mismatch: WorkflowCallMismatch | None

    @property
    def matched(self) -> bool:
        return not self.outcome_mismatches and self.call_mismatch is None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "case_sha256": self.case_fingerprint,
            "trace_sha256": self.trace_fingerprint,
            "stop_reason": self.stop_reason,
            "matched": self.matched,
            "outcome_mismatches": [
                mismatch.to_dict() for mismatch in self.outcome_mismatches
            ],
            "call_mismatch": self.call_mismatch.to_dict()
            if self.call_mismatch
            else None,
        }


@dataclass(frozen=True, slots=True)
class ToolWorkflowDiagnostics:
    episode_fingerprint: str
    workflow_fingerprint: str
    suite_fingerprint: str
    evaluation_fingerprint: str
    cases: tuple[WorkflowCaseDiagnosis, ...]

    def summary(self) -> dict[str, object]:
        return {
            "cases": len(self.cases),
            "matches": sum(case.matched for case in self.cases),
            "outcome_failures": sum(
                bool(case.outcome_mismatches) for case in self.cases
            ),
            "call_failures": sum(case.call_mismatch is not None for case in self.cases),
            "evaluation_sha256": self.evaluation_fingerprint,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "episode_sha256": self.episode_fingerprint,
            "workflow_sha256": self.workflow_fingerprint,
            "suite_sha256": self.suite_fingerprint,
            "evaluation_sha256": self.evaluation_fingerprint,
            "summary": self.summary(),
            "cases": [case.to_dict() for case in self.cases],
        }


def _call_mismatch(
    case: WorkflowCase, transcript: ToolTranscript
) -> WorkflowCallMismatch | None:
    for index, (expected, dispatch) in enumerate(
        zip_longest(case.expected_calls, _tool_dispatches(transcript))
    ):
        if dispatch is None:
            return WorkflowCallMismatch(
                WorkflowCallIssue.MISSING_CALL, index, expected, None
            )
        turn, call, result = dispatch
        actual = ExpectedToolResult(call.name, result.error)
        if expected is None:
            issue = WorkflowCallIssue.UNEXPECTED_CALL
        elif expected.tool != actual.tool:
            issue = WorkflowCallIssue.TOOL_NAME
        elif expected.error != actual.error:
            issue = WorkflowCallIssue.TOOL_ERROR
        else:
            continue
        return WorkflowCallMismatch(issue, index, expected, actual, turn, call.id)
    return None


def _diagnose_case(
    case: WorkflowCase, row: WorkflowCaseResult
) -> WorkflowCaseDiagnosis:
    transcript = row.trace.transcript
    return WorkflowCaseDiagnosis(
        case.id,
        row.case_fingerprint,
        document_hash(row.trace.to_dict()),
        transcript.stop_reason,
        tuple(_outcome_mismatches(case, row.trace)),
        _call_mismatch(case, transcript),
    )


def diagnose_tool_workflow_evaluation(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    raw_evaluation: object,
) -> ToolWorkflowDiagnostics:
    """Rerun the source report and identify unmet task contracts per case."""
    evaluation = verify_tool_workflow_evaluation(
        episode, workflow, suite, raw_evaluation
    )
    paired = zip(suite.cases, evaluation.results, strict=True)
    result = ToolWorkflowDiagnostics(
        episode.fingerprint,
        workflow.fingerprint,
        suite.fingerprint,
        document_hash(evaluation.to_dict()),
        tuple(starmap(_diagnose_case, paired)),
    )
    _check_report_size(result.to_dict())
    return result


def verify_tool_workflow_diagnostics(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    raw_evaluation: object,
    raw_diagnostics: object,
) -> ToolWorkflowDiagnostics:
    """Reproduce a diagnostics report including its source evaluation identity."""
    value = fields(
        raw_diagnostics,
        "workflow diagnostics",
        required={
            "schema",
            "episode_sha256",
            "workflow_sha256",
            "suite_sha256",
            "evaluation_sha256",
            "summary",
            "cases",
        },
    )
    if value["schema"] != _SCHEMA:
        raise FormatError(f"workflow diagnostics schema must be {_SCHEMA!r}")
    if (
        value["episode_sha256"] != episode.fingerprint
        or value["workflow_sha256"] != workflow.fingerprint
        or value["suite_sha256"] != suite.fingerprint
    ):
        raise ReplayMismatchError("workflow diagnostic inputs differ")
    try:
        recorded = encode(value)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatchError("workflow diagnostics are not finite JSON") from error
    result = diagnose_tool_workflow_evaluation(episode, workflow, suite, raw_evaluation)
    if recorded != encode(result.to_dict()):
        raise ReplayMismatchError(
            "workflow diagnostics differ from deterministic replay"
        )
    return result
