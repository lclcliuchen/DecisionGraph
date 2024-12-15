import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ldp import FormatError, ReplayMismatchError
from ldp.formats import encode
from ldp.tooling import (
    StopReason,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowProgress,
    ToolWorkflowTrace,
    bind_tool_workflow,
    iter_tool_workflow,
    iter_tool_workflow_async,
    run_tool_workflow,
    run_tool_workflow_async,
    verify_tool_workflow,
    verify_tool_workflow_progress,
)

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def program():
    return _read("inventory.availability.tool-workflow.json")


@pytest.fixture
def episode():
    return ToolEpisode.from_dict(_read("inventory.workflow-episode.json"))


@pytest.mark.parametrize(
    ("product", "quantity", "message", "fields"),
    [
        ("starter", 6, "Inventory checked.", {"available": True, "stock": 12}),
        ("sensor", 9, "Inventory checked.", {"available": False, "stock": 6}),
        ("unknown", 2, "Unknown product.", {"available": False}),
    ],
)
def test_workflow_exposes_typed_terminal_outputs(
    program, episode, product, quantity, message, fields
):
    workflow = ToolWorkflow.from_dict(program)
    bound = bind_tool_workflow(
        episode, workflow, {"product": product, "quantity": quantity}
    )
    trace = run_tool_workflow(bound)
    expected = {"product": product, **fields}
    if product != "unknown":
        expected["quantity"] = quantity
    assert trace.summary()["final_text"] == message
    assert trace.summary()["outputs"] == expected
    assert trace.outputs["available"] is expected["available"]
    actual = ToolWorkflowTrace.from_dict(json.loads(encode(trace.to_dict())))
    assert actual == trace
    verify_tool_workflow(bound, actual)
    assert (
        ToolWorkflow.from_dict(workflow.to_dict()).fingerprint == workflow.fingerprint
    )


def test_workflow_replay_rejects_outputs_with_equal_values_but_wrong_types(
    program, episode
):
    bound = bind_tool_workflow(
        episode, ToolWorkflow.from_dict(program), {"product": "starter", "quantity": 6}
    )
    trace = run_tool_workflow(bound)
    document = trace.to_dict()
    document["outputs"]["available"] = 1
    forged = ToolWorkflowTrace.from_dict(document)
    with pytest.raises(ReplayMismatchError, match="differs from local replay"):
        verify_tool_workflow(bound, forged)


def test_checkpoint_reconstructs_outputs_and_validates_their_values_before_export(
    program, episode
):
    bound = bind_tool_workflow(
        episode, ToolWorkflow.from_dict(program), {"product": "starter", "quantity": 6}
    )
    [opening] = iter_tool_workflow(bound, max_new_attempts=1)
    assert "outputs" not in opening.to_dict()
    document = opening.to_dict()
    document["outputs"] = {"available": True}
    with pytest.raises(FormatError, match="require a completed episode"):
        ToolWorkflowProgress.from_dict(document)

    async def exercise():
        rows = [row async for row in iter_tool_workflow_async(bound, resume=opening)]
        assert "outputs" not in rows[0].to_dict()
        return rows[-1], await run_tool_workflow_async(bound)

    completed, direct = asyncio.run(exercise())
    assert completed.trace().outputs == direct.outputs
    assert direct.to_dict() == run_tool_workflow(bound).to_dict()
    verify_tool_workflow_progress(bound, completed)

    recorded = completed.to_dict()
    recorded["outputs"]["available"] = 1
    modified = ToolWorkflowProgress.from_dict(recorded)
    with pytest.raises(ReplayMismatchError, match="checkpoint outputs differ"):
        verify_tool_workflow_progress(bound, modified)


def test_failed_workflow_cannot_publish_partial_outputs(program, episode):
    limited = replace(episode, limits=replace(episode.limits, tool_calls=1))
    bound = bind_tool_workflow(
        limited, ToolWorkflow.from_dict(program), {"product": "starter", "quantity": 6}
    )
    result = run_tool_workflow(bound)
    assert result.transcript.stop_reason is StopReason.TOOL_CALLS
    assert "outputs" not in result.summary()
    document = result.to_dict()
    document["outputs"] = {"available": True}
    with pytest.raises(FormatError, match="require a completed episode"):
        ToolWorkflowTrace.from_dict(document)


def test_workflow_outputs_cannot_reference_missed_or_failed_tools(program):
    program["steps"][-1]["outputs"]["available"] = {"result": "check_quantity"}
    with pytest.raises(FormatError, match="cannot read result 'check_quantity'"):
        ToolWorkflow.from_dict(program)
