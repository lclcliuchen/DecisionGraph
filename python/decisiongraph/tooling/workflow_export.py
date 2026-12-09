"""Reuse verified workflow evaluations as native tool episodes and reply caches."""

from __future__ import annotations

from decisiongraph.values import FormatError

from .episode import StopReason, ToolEpisode
from .evaluation_data import ToolReplyCache, ToolSuite
from .workflow_data import ToolWorkflow, _Answer
from .workflow_suite import (
    ToolWorkflowSuite,
    WorkflowCase,
    _bind_cases,
    verify_tool_workflow_evaluation,
)


def _native_outcome(case: WorkflowCase, *, json_terminals: bool) -> dict[str, object]:
    outputs = case.expected_outputs
    if case.expected_stop is not StopReason.COMPLETED or (
        outputs is not None and not json_terminals
    ):
        raise FormatError(
            f"native tool case {case.id!r} requires a text-only completion outcome "
            "or JSON answers at every workflow terminal"
        )
    expected: dict[str, object] = {}
    if case.expected_final is not None:
        expected["expected_final"] = case.expected_final
    if outputs is not None:
        expected["expected_json"] = dict(outputs)
        expected["allow_extra_json_fields"] = True
        if case.output_tolerances:
            expected["output_tolerances"] = {
                name: rule.to_dict() for name, rule in case.output_tolerances.items()
            }
    return expected


def bind_tool_workflow_suite(
    episode: ToolEpisode, workflow: ToolWorkflow, suite: ToolWorkflowSuite
) -> ToolSuite:
    """Bind text or typed completion outcomes and tool results into a native suite."""
    prepared = _bind_cases(episode, workflow, suite)
    json_terminals = all(
        step.json_answer
        for step in workflow.steps.values()
        if isinstance(step, _Answer)
    )
    cases = []
    for case, bound in zip(suite.cases, prepared, strict=True):
        cases.append({
            "episode": bound.episode.to_dict(),
            "expected_calls": [call.to_dict() for call in case.expected_calls],
            **_native_outcome(case, json_terminals=json_terminals),
        })
    return ToolSuite.from_dict({
        "schema": "decisiongraph.tool-suite.v2",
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
