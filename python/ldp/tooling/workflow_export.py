"""Reuse verified workflow evaluations as native tool episodes and reply caches."""

from __future__ import annotations

from ldp.values import FormatError

from .episode import StopReason, ToolEpisode
from .evaluation_data import ToolReplyCache, ToolSuite
from .workflow_data import ToolWorkflow
from .workflow_suite import (
    ToolWorkflowSuite,
    _bind_cases,
    verify_tool_workflow_evaluation,
)


def bind_tool_workflow_suite(
    episode: ToolEpisode, workflow: ToolWorkflow, suite: ToolWorkflowSuite
) -> ToolSuite:
    """Bind caller-supplied final text and tool results into a native tool suite."""
    prepared = _bind_cases(episode, workflow, suite)
    cases = []
    for case, bound in zip(suite.cases, prepared, strict=True):
        if (
            case.expected_stop is not StopReason.COMPLETED
            or case.expected_final is None
            or case.expected_outputs is not None
        ):
            raise FormatError(
                f"native tool case {case.id!r} requires a text-only completion outcome"
            )
        cases.append({
            "episode": bound.episode.to_dict(),
            "expected_final": case.expected_final,
            "expected_calls": [call.to_dict() for call in case.expected_calls],
        })
    return ToolSuite.from_dict({
        "schema": "ldp.tool-suite.v2",
        "id": suite.id,
        "cases": cases,
    })


def capture_tool_workflow_evaluation(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    recorded: object,
) -> ToolReplyCache:
    """Recompute recorded workflow cases and create the native episode reply cache."""
    verified = verify_tool_workflow_evaluation(episode, workflow, suite, recorded)
    return ToolReplyCache._capture(
        result.trace.transcript for result in verified.results
    )
