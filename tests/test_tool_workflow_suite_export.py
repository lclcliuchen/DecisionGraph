import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph import FormatError, ReplayMismatchError
from decisiongraph.cli import main
from decisiongraph.tooling import (
    StopReason,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    bind_tool_workflow,
    bind_tool_workflow_suite,
    capture_tool_workflow_evaluation,
    evaluate_tool_workflow,
)
from decisiongraph.tooling.evaluation import (
    ToolReplyCache,
    evaluate_tools,
    verify_tool_evaluation,
)
from decisiongraph.tooling.protocol import MAX_INITIAL_MESSAGES, MAX_MESSAGE_BYTES

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def episode():
    return ToolEpisode.from_dict(_read("inventory.workflow-episode.json"))


def test_native_suite_capture_preserves_text_and_error_aware_task_scores(episode):
    raw_workflow = _read("inventory.tool-workflow.json")
    raw_workflow["input_message"] = [
        "Quote ",
        {"input": "quantity"},
        " units of ",
        {"input": "product"},
    ]
    workflow = ToolWorkflow.from_dict(raw_workflow)
    suite = ToolWorkflowSuite.from_dict(_read("inventory.tool-workflow-suite.json"))
    report = evaluate_tool_workflow(episode, workflow, suite)
    native = bind_tool_workflow_suite(episode, workflow, suite)
    captured = capture_tool_workflow_evaluation(
        episode, workflow, suite, report.to_dict()
    )

    assert len({case.user_input for case in native.cases}) == len(suite.cases)
    native_report = evaluate_tools(native, captured)
    assert native_report.metrics == report.metrics()
    assert native_report.metrics.matches == 6
    assert [case.transcript for case in native_report.records] == [
        row.trace.transcript for row in report.results
    ]
    assert (
        verify_tool_evaluation(native, native_report.to_dict(), fixtures=captured)
        == native_report
    )
    assert (
        ToolReplyCache.from_dict(captured.to_dict()).fingerprint == captured.fingerprint
    )

    forged = report.to_dict()
    forged["cases"][0]["matched"] = False
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        capture_tool_workflow_evaluation(episode, workflow, suite, forged)


def test_typed_cases_can_export_tapes_without_losing_their_source_grade(episode):
    workflow = ToolWorkflow.from_dict(
        _read("inventory.availability.tool-workflow.json")
    )
    suite = ToolWorkflowSuite.from_dict(
        _read("inventory.availability.tool-workflow-suite.json")
    )
    report = evaluate_tool_workflow(episode, workflow, suite)
    cache = capture_tool_workflow_evaluation(episode, workflow, suite, report.to_dict())
    case = suite.cases[0]
    bound = bind_tool_workflow(
        replace(episode, id=case.id), workflow, dict(case.inputs)
    )
    assert cache.play(bound.episode) == report.results[0].trace.transcript
    with pytest.raises(FormatError, match="requires a text-only completion outcome"):
        bind_tool_workflow_suite(episode, workflow, suite)


def test_verified_request_limit_can_export_a_native_empty_reply_tape(episode):
    message = replace(episode.messages[0], content="\x00" * MAX_MESSAGE_BYTES)
    oversized = replace(episode, messages=(message,) * MAX_INITIAL_MESSAGES)
    workflow = ToolWorkflow.from_dict(_read("inventory.tool-workflow.json"))
    suite = ToolWorkflowSuite.from_dict({
        "schema": "decisiongraph.tool-workflow-suite.v2",
        "id": "request-limit",
        "cases": [
            {
                "id": "oversized",
                "inputs": {"product": "starter", "quantity": 6},
                "expected_stop": "request_limit",
                "expected_calls": [],
            }
        ],
    })
    report = evaluate_tool_workflow(oversized, workflow, suite)
    assert report.results[0].trace.transcript.stop_reason is StopReason.REQUEST_LIMIT
    assert report.results[0].matched
    standard = capture_tool_workflow_evaluation(
        oversized, workflow, suite, report.to_dict()
    )
    bound = replace(oversized, id="oversized")
    assert standard.to_dict()["episodes"][bound.fingerprint]["steps"] == []
    assert standard.play(bound) == report.results[0].trace.transcript


def test_cli_exports_a_verified_cache_and_the_equivalent_native_text_suite(
    tmp_path, capsys
):
    workflow_report = tmp_path / "workflow.json"
    native_suite = tmp_path / "native-suite.json"
    cache = tmp_path / "cache.json"
    native_report = tmp_path / "native-report.json"
    sources = [
        str(_EXAMPLES / name)
        for name in (
            "inventory.workflow-episode.json",
            "inventory.tool-workflow.json",
            "inventory.tool-workflow-suite.json",
        )
    ]
    assert main(["tool-workflow-evaluate", *sources, str(workflow_report)]) == 0
    expected = json.loads(capsys.readouterr().out)
    assert main(["tool-workflow-suite-bind", *sources, str(native_suite)]) == 0
    bound = json.loads(capsys.readouterr().out)
    assert bound["cases"] == 6
    capture = [
        "tool-workflow-evaluation-capture",
        *sources,
        str(workflow_report),
        str(cache),
    ]
    assert main(capture) == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["cases"] == 6
    assert (
        main(["tool-evaluate", str(native_suite), str(cache), str(native_report)]) == 0
    )
    measured = json.loads(capsys.readouterr().out)
    for key in ("cases", "matches", "tool_calls", "tool_errors", "model_turns"):
        assert measured[key] == expected[key]
    assert (
        main([
            "replay-tool-evaluation",
            str(native_suite),
            str(native_report),
            "--fixtures",
            str(cache),
        ])
        == 0
    )

    original = cache.read_bytes()
    forged = json.loads(workflow_report.read_bytes())
    forged["cases"].pop()
    workflow_report.write_text(json.dumps(forged), encoding="utf-8")
    capsys.readouterr()
    assert main(capture) == 1
    assert "differs from deterministic replay" in capsys.readouterr().err
    assert cache.read_bytes() == original
