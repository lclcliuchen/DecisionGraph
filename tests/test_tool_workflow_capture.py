import json
from dataclasses import replace
from pathlib import Path

import pytest

from ldp import FormatError
from ldp.tooling import (
    ToolEpisode,
    ToolWorkflow,
    bind_tool_workflow,
    run_tool_episode,
    run_tool_workflow,
    verify_tool_workflow,
)
from ldp.tooling.protocol import MAX_INITIAL_MESSAGES, MAX_MESSAGE_BYTES

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def episode():
    return ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))


@pytest.fixture
def program():
    return _read("delivery.fee.tool-workflow.json")


def test_workflow_inputs_are_visible_in_declared_request_context(episode, program):
    workflow = ToolWorkflow.from_dict(program)
    first_requests = []

    class Observe:
        def __init__(self, transport):
            self.transport = transport
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            return self.transport.complete(request)

    for zone, fee in (("remote", 7.0), ("local", 3.0)):
        bound = bind_tool_workflow(episode, workflow, {"zone": zone})
        assert bound.episode.messages[:-1] == episode.messages
        assert bound.episode.fingerprint != episode.fingerprint
        transport = Observe(bound.transport())
        observation = run_tool_episode(bound.episode, transport)
        expected = run_tool_workflow(bound)
        assert observation == expected.transcript
        assert expected.outputs["fee"] == fee
        first = transport.requests[0]
        assert first.to_dict()["messages"][-1] == {
            "role": "user",
            "content": f"Look up the delivery fee for the {zone} zone.",
        }
        assert first.fingerprint == observation.attempts[0].request_fingerprint
        first_requests.append(first.fingerprint)
        verify_tool_workflow(bound, expected)
    assert len(set(first_requests)) == 2
    assert (
        ToolWorkflow.from_dict(workflow.to_dict()).fingerprint == workflow.fingerprint
    )


@pytest.mark.parametrize("reference", [{"result": "read_fee"}, {"input": "missing"}])
def test_workflow_input_context_can_only_read_declared_inputs(program, reference):
    program["input_message"][1] = reference
    with pytest.raises(
        FormatError, match="input message can only read declared inputs"
    ):
        ToolWorkflow.from_dict(program)


def test_workflow_context_obeys_the_initial_message_limit(episode, program):
    full = replace(episode, messages=episode.messages * MAX_INITIAL_MESSAGES)
    workflow = ToolWorkflow.from_dict(program)
    with pytest.raises(
        FormatError, match="input message exceeds the episode message count limit"
    ):
        bind_tool_workflow(full, workflow, {"zone": "remote"})


def test_workflow_context_validates_the_rendered_utf8_size(episode, program):
    workflow = ToolWorkflow.from_dict(program)
    with pytest.raises(FormatError, match=r"input message exceeds .* UTF-8 bytes"):
        bind_tool_workflow(episode, workflow, {"zone": "界" * MAX_MESSAGE_BYTES})
