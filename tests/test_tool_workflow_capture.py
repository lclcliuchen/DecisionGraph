import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph import FormatError, ReplayMismatchError
from decisiongraph.cli import main
from decisiongraph.tooling import (
    ModelErrorCode,
    StopReason,
    ToolEpisode,
    ToolFixture,
    ToolWorkflow,
    bind_tool_workflow,
    capture_tool_workflow,
    iter_tool_fixture,
    run_tool_episode,
    run_tool_workflow,
    verify_tool_workflow,
)
from decisiongraph.tooling.evaluation import (
    ToolReplyCache,
    ToolSuite,
    evaluate_tools,
    verify_tool_evaluation,
)
from decisiongraph.tooling.protocol import MAX_INITIAL_MESSAGES, MAX_MESSAGE_BYTES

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
            "content": f'Look up the delivery fee for the {zone} zone.\n\nInputs: {{"zone":"{zone}"}}',
        }
        assert first.fingerprint == observation.attempts[0].request_fingerprint
        first_requests.append(first.fingerprint)
        verify_tool_workflow(bound, expected)
    assert len(set(first_requests)) == 2
    assert (
        ToolWorkflow.from_dict(workflow.to_dict()).fingerprint == workflow.fingerprint
    )


def test_fixture_binding_distinguishes_equal_renderings_of_different_inputs(episode):
    workflow = ToolWorkflow.from_dict({
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "done",
        "inputs": {"first": "label", "second": "label"},
        "input_message": [{"input": "first"}, {"input": "second"}],
        "steps": [{"id": "done", "answer": [{"input": "first"}]}],
    })
    first = bind_tool_workflow(episode, workflow, {"first": "dock", "second": "7"})
    second = bind_tool_workflow(episode, workflow, {"first": "doc", "second": "k7"})
    assert first.episode.messages[-1].content.splitlines()[0] == "dock7"
    assert second.episode.messages[-1].content.splitlines()[0] == "dock7"
    prior = run_tool_workflow(first)
    current = run_tool_workflow(second)
    assert (
        prior.transcript.attempts[0].request_fingerprint
        != current.transcript.attempts[0].request_fingerprint
    )
    tape = capture_tool_workflow(first, prior)
    swapped = run_tool_episode(second.episode, tape.transport())
    assert swapped.attempts[0].error is ModelErrorCode.FIXTURE_REQUEST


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
        bind_tool_workflow(episode, workflow, {"zone": "界" * (MAX_MESSAGE_BYTES // 3)})


def test_workflow_context_requires_rendered_text(episode, program):
    program["input_message"] = [{"input": "zone"}]
    workflow = ToolWorkflow.from_dict(program)
    with pytest.raises(FormatError, match="input message must be nonempty text"):
        bind_tool_workflow(episode, workflow, {"zone": "  "})


def test_captured_fixture_replays_and_continues_through_standard_episode_paths(
    episode, program
):
    workflow = ToolWorkflow.from_dict(program)
    bound = bind_tool_workflow(episode, workflow, {"zone": "remote"})
    trace = run_tool_workflow(bound)
    fixture = capture_tool_workflow(bound, trace)
    captured = fixture.to_dict()
    assert [step["request_sha256"] for step in captured["steps"]] == [
        attempt.request_fingerprint for attempt in trace.transcript.attempts
    ]
    restored = ToolFixture.from_dict(json.loads(json.dumps(captured)))
    assert restored.fingerprint == fixture.fingerprint
    assert run_tool_episode(bound.episode, restored.transport()) == trace.transcript
    [prefix] = iter_tool_fixture(bound.episode, restored, max_new_attempts=1)
    finished = list(iter_tool_fixture(bound.episode, restored, resume=prefix))[-1]
    assert finished.transcript() == trace.transcript

    changed = bind_tool_workflow(episode, workflow, {"zone": "local"})
    failure = run_tool_episode(changed.episode, restored.transport())
    assert failure.stop_reason is StopReason.MODEL_ERRORS
    assert failure.attempts[0].error is ModelErrorCode.FIXTURE_REQUEST


def test_capture_rejects_tampered_workflow_terminal_text(episode, program):
    bound = bind_tool_workflow(
        episode, ToolWorkflow.from_dict(program), {"zone": "remote"}
    )
    original = run_tool_workflow(bound)
    last = original.transcript.attempts[-1]
    forged = replace(last, reply=replace(last.reply, content="Delivery fee: 17.0."))
    transcript = replace(
        original.transcript, attempts=(*original.transcript.attempts[:-1], forged)
    )
    with pytest.raises(
        ReplayMismatchError, match="workflow trace differs from local replay"
    ):
        capture_tool_workflow(bound, replace(original, transcript=transcript))


def test_capture_requires_a_completed_model_attempt(episode, program):
    message = replace(episode.messages[0], content="\x00" * MAX_MESSAGE_BYTES)
    large = replace(episode, messages=(message,) * (MAX_INITIAL_MESSAGES - 1))
    bound = bind_tool_workflow(
        large, ToolWorkflow.from_dict(program), {"zone": "remote"}
    )
    trace = run_tool_workflow(bound)
    assert trace.transcript.stop_reason is StopReason.REQUEST_LIMIT
    assert not trace.transcript.attempts
    with pytest.raises(FormatError, match="fixture capture requires 1 to 32 attempts"):
        capture_tool_workflow(bound, trace)


def test_cli_exports_bound_episode_and_fixture_for_standard_tool_replay(
    tmp_path, capsys
):
    trace = tmp_path / "fee.workflow.json"
    bound = tmp_path / "fee.episode.json"
    fixture = tmp_path / "fee.fixture.json"
    replayed = tmp_path / "fee.trace.jsonl"
    sources = [
        str(_EXAMPLES / name)
        for name in (
            "delivery.workflow-episode.json",
            "delivery.fee.tool-workflow.json",
            "delivery.fee-inputs.json",
        )
    ]
    assert main(["tool-workflow-run", *sources, str(trace)]) == 0
    expected = json.loads(capsys.readouterr().out)
    assert main(["tool-workflow-bind", *sources, str(bound)]) == 0
    bound_summary = json.loads(capsys.readouterr().out)
    assert bound_summary["binding_sha256"] == expected["binding_sha256"]
    assert main(["tool-workflow-capture", *sources, str(trace), str(fixture)]) == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["attempts"] == 2
    assert captured["episode_sha256"] == bound_summary["episode_sha256"]
    assert main(["tool-run", str(bound), str(replayed), "--fixture", str(fixture)]) == 0
    assert json.loads(capsys.readouterr().out)["final_text"] == "Delivery fee: 7.0."
    assert main(["replay-tools", str(bound), str(replayed)]) == 0
    assert json.loads(replayed.read_text()) == json.loads(trace.read_text())["trace"]

    unchanged = trace.read_bytes()
    assert main(["tool-workflow-capture", *sources, str(trace), str(trace)]) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert trace.read_bytes() == unchanged

    previous = fixture.read_bytes()
    forged = json.loads(unchanged)
    forged["outputs"]["fee"] = 17
    trace.write_text(json.dumps(forged), encoding="utf-8")
    assert main(["tool-workflow-capture", *sources, str(trace), str(fixture)]) == 1
    assert "differs from local replay" in capsys.readouterr().err
    assert fixture.read_bytes() == previous


def test_workflow_captures_feed_named_cases_to_the_native_evaluator(episode, program):
    workflow = ToolWorkflow.from_dict(program)
    cases = []
    tapes = {}
    for zone, expected in (
        ("local", "Delivery fee: 3.0."),
        ("remote", "Delivery fee: 7.0."),
    ):
        selected = bind_tool_workflow(
            replace(episode, id=f"fee-{zone}"), workflow, {"zone": zone}
        )
        tape = capture_tool_workflow(selected, run_tool_workflow(selected))
        cases.append({
            "episode": selected.episode.to_dict(),
            "expected_final": expected,
            "expected_tools": ["delivery_fee"],
        })
        tapes[selected.episode.fingerprint] = tape.to_dict()

    suite = ToolSuite.from_dict({
        "schema": "decisiongraph.tool-suite.v2",
        "id": "captured-delivery-fees",
        "cases": cases,
    })
    assert len({case.user_input for case in suite.cases}) == 2
    cache = ToolReplyCache.from_dict({
        "schema": "decisiongraph.tool-reply-cache.v2",
        "episodes": tapes,
    })
    evaluation = evaluate_tools(suite, cache)
    assert evaluation.metrics.matches == 2
    assert evaluation.metrics.tool_calls == 2
    assert (
        verify_tool_evaluation(suite, evaluation.to_dict(), fixtures=cache)
        == evaluation
    )

    local, remote = tapes
    tapes[local], tapes[remote] = tapes[remote], tapes[local]
    substituted = ToolReplyCache.from_dict({
        "schema": "decisiongraph.tool-reply-cache.v2",
        "episodes": tapes,
    })
    with pytest.raises(ReplayMismatchError, match="replies do not exactly fit"):
        evaluate_tools(suite, substituted)
