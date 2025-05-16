import asyncio
import json
from pathlib import Path

import pytest

from ldp.formats import encode
from ldp.tooling import (
    ToolEpisode,
    ToolWorkflow,
    bind_tool_workflow,
    capture_tool_workflow,
    run_tool_episode,
    run_tool_workflow,
    run_tool_workflow_async,
    verify_tool_workflow,
)
from ldp.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_bytes())


def _json_workflow():
    raw = _read("inventory.availability.tool-workflow.json")
    for step in raw["steps"]:
        if "answer" in step:
            del step["answer"]
            step["answer_json"] = step.pop("outputs")
    return raw


@pytest.mark.parametrize(
    ("product", "quantity", "available", "calls"),
    [("starter", 6, True, 2), ("starter", 60, False, 2), ("unknown", 6, False, 1)],
)
def test_terminal_json_replays_as_the_same_typed_observation(
    product, quantity, available, calls
):
    episode = ToolEpisode.from_dict(_read("inventory.workflow-episode.json"))
    workflow = ToolWorkflow.from_dict(_json_workflow())
    bound = bind_tool_workflow(
        episode, workflow, {"product": product, "quantity": quantity}
    )
    trace = run_tool_workflow(bound)
    assert trace.outputs["available"] is available
    assert trace.outputs["product"] == product
    answer = trace.transcript.attempts[-1].reply.content
    assert answer == encode(dict(trace.outputs))
    assert trace.transcript.summary()["tool_calls"] == calls
    assert ToolWorkflow.from_dict(workflow.to_dict()) == workflow
    verify_tool_workflow(bound, trace)
    assert asyncio.run(run_tool_workflow_async(bound)) == trace
    fixture = capture_tool_workflow(bound, trace)
    assert run_tool_episode(bound.episode, fixture.transport()) == trace.transcript


@pytest.mark.parametrize("change", [{"answer": ["ambiguous"]}, {"answer_json": {}}])
def test_terminal_json_rejects_empty_or_ambiguous_output_declarations(change):
    raw = _json_workflow()
    terminal = next(step for step in raw["steps"] if "answer_json" in step)
    terminal.update(change)
    with pytest.raises(FormatError, match=r"workflow (JSON answer|answer outputs)"):
        ToolWorkflow.from_dict(raw)
