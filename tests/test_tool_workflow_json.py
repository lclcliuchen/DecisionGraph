import asyncio
import json
from pathlib import Path

import pytest

from decisiongraph.formats import encode
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    bind_tool_workflow,
    bind_tool_workflow_suite,
    capture_tool_workflow,
    capture_tool_workflow_evaluation,
    evaluate_tool_workflow,
    run_tool_episode,
    run_tool_workflow,
    run_tool_workflow_async,
    verify_tool_workflow,
)
from decisiongraph.tooling.evaluation import evaluate_tools, verify_tool_evaluation
from decisiongraph.values import FormatError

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


@pytest.mark.parametrize("correct_answer", [True, False])
def test_native_export_preserves_json_subsets_tolerances_exact_text_and_error_calls(
    correct_answer,
):
    episode = ToolEpisode.from_dict(_read("inventory.workflow-episode.json"))
    workflow = ToolWorkflow.from_dict(_json_workflow())
    raw_suite = _read("inventory.availability.tool-workflow-suite.json")
    cases = raw_suite["cases"]
    cases[0]["expected_outputs"]["stock"] = 12.000000000000002
    cases[0]["output_tolerances"] = {"stock": {"abs_tol": 1e-14}}
    cases[3]["expected_final"] = (
        encode({"available": False, "product": "unknown"})
        if correct_answer
        else "Unknown product."
    )
    suite = ToolWorkflowSuite.from_dict(raw_suite)
    source = evaluate_tool_workflow(episode, workflow, suite)
    native = bind_tool_workflow_suite(episode, workflow, suite)
    fixtures = capture_tool_workflow_evaluation(
        episode, workflow, suite, source.to_dict()
    )
    report = evaluate_tools(native, fixtures)
    assert report.metrics == source.metrics()
    assert report.metrics.matches == 5 + int(correct_answer)
    assert report.metrics.tool_calls == 11
    assert report.metrics.tool_errors == 1
    assert [record.transcript for record in report.records] == [
        case.trace.transcript for case in source.results
    ]
    assert [record.matched for record in report.records] == [
        row.matched for row in source.results
    ]
    assert native.cases[0].json_answer.tolerances["stock"].abs_tol == 1e-14
    assert native.cases[1].json_answer.allow_extra_fields
    assert native.cases[3].expected_final == cases[3]["expected_final"]
    assert verify_tool_evaluation(native, report.to_dict(), fixtures=fixtures) == report


def test_typed_native_export_rejects_a_workflow_with_mixed_terminal_formats():
    episode = ToolEpisode.from_dict(_read("inventory.workflow-episode.json"))
    raw_workflow = _json_workflow()
    terminal = next(
        step for step in raw_workflow["steps"] if step["id"] == "unavailable"
    )
    terminal["outputs"] = terminal.pop("answer_json")
    terminal["answer"] = ["Unavailable."]
    workflow = ToolWorkflow.from_dict(raw_workflow)
    suite = ToolWorkflowSuite.from_dict(
        _read("inventory.availability.tool-workflow-suite.json")
    )
    with pytest.raises(FormatError, match="JSON answers at every workflow terminal"):
        bind_tool_workflow_suite(episode, workflow, suite)
