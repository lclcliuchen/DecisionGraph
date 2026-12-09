"""Explain boolean workflow routes against an exact recorded trace."""

from __future__ import annotations

from dataclasses import dataclass

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, encode, fields
from decisiongraph.values import FormatError

from .evaluation import _check_report_size
from .workflow import (
    BoundToolWorkflow,
    ToolWorkflowTrace,
    WorkflowBranchDecision,
    _verify_with_controller,
    _WorkflowTransport,
)

_SCHEMA = "decisiongraph.tool-workflow-branch-review.v2"


@dataclass(frozen=True, slots=True)
class ToolWorkflowBranchReview:
    binding_fingerprint: str
    trace_fingerprint: str
    decisions: tuple[WorkflowBranchDecision, ...]

    def summary(self) -> dict[str, object]:
        return {
            "branches": len(self.decisions),
            "trace_sha256": self.trace_fingerprint,
            "binding_sha256": self.binding_fingerprint,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "trace_sha256": self.trace_fingerprint,
            "binding_sha256": self.binding_fingerprint,
            "decisions": [decision.to_dict() for decision in self.decisions],
        }


def review_tool_workflow_branches(
    bound: BoundToolWorkflow, trace: ToolWorkflowTrace
) -> ToolWorkflowBranchReview:
    """Replay the supplied trace and record the destinations of its boolean conditions."""
    log: list[WorkflowBranchDecision] = []
    _verify_with_controller(
        bound, trace, controller=_WorkflowTransport(bound, branch_decisions=log)
    )
    result = ToolWorkflowBranchReview(
        bound.fingerprint, document_hash(trace.to_dict()), tuple(log)
    )
    _check_report_size(result.to_dict())
    return result


def verify_tool_workflow_branch_review(
    bound: BoundToolWorkflow, trace: ToolWorkflowTrace, raw_review: object
) -> ToolWorkflowBranchReview:
    """Check the saved branch review against the bound program and recorded requests."""
    document = fields(
        raw_review,
        "tool workflow branch review",
        required={"schema", "trace_sha256", "binding_sha256", "decisions"},
    )
    if document["schema"] != _SCHEMA:
        raise FormatError(f"tool workflow branch review schema must be {_SCHEMA!r}")
    if document["binding_sha256"] != bound.fingerprint:
        raise ReplayMismatchError("tool workflow branch review binding differs")
    _check_report_size(document)
    computed = review_tool_workflow_branches(bound, trace)
    if encode(document) != encode(computed.to_dict()):
        raise ReplayMismatchError(
            "tool workflow branch review differs from verified replay"
        )
    return computed
