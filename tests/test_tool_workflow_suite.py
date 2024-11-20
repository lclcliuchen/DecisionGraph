import json
from dataclasses import replace
from pathlib import Path

import pytest

from ldp import FormatError, ReplayMismatchError
from ldp.formats import encode
from ldp.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    evaluate_tool_workflow,
    verify_tool_workflow_evaluation,
)

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def inputs():
    return (
        ToolEpisode.from_dict(_read("inventory.workflow-episode.json")),
        ToolWorkflow.from_dict(_read("inventory.tool-workflow.json")),
        ToolWorkflowSuite.from_dict(_read("inventory.tool-workflow-suite.json")),
    )


def test_inventory_suite_grades_task_outcomes_and_observed_tool_calls(inputs):
    episode, _, suite = inputs
    report = evaluate_tool_workflow(*inputs)
    assert all(item.matched for item in report.results)
    assert report.summary() == {
        "suite": suite.id,
        "cases": 6,
        "matches": 6,
        "completed": 6,
        "accuracy": 1.0,
        "model_turns": 21,
        "model_errors": 0,
        "tool_calls": 15,
        "tool_errors": 2,
        "stop_reasons": {"completed": 6},
        "outcomes_matched": 6,
        "call_sequences_matched": 6,
        "reserved_model_turns": 30,
        "reserved_tool_calls": 24,
    }
    assert [record.trace.transcript.id for record in report.results] == [
        case.id for case in suite.cases
    ]
    raw = json.loads(encode(report.to_dict()))
    assert verify_tool_workflow_evaluation(*inputs, raw).to_dict() == raw
    assert ToolWorkflowSuite.from_dict(suite.to_dict()).fingerprint == suite.fingerprint

    quote = ToolWorkflow.from_dict(_read("inventory.quote-only.workflow.json"))
    baseline = evaluate_tool_workflow(episode, quote, suite)
    assert baseline.summary()["outcomes_matched"] == 3
    assert baseline.summary()["call_sequences_matched"] == 0
    assert baseline.summary()["tool_calls"] == 9
    assert baseline.summary()["tool_errors"] == 3
    assert baseline.summary()["completed"] == 6
    assert [row.outcome_matched for row in baseline.results] == [
        True,
        True,
        False,
        False,
        False,
        True,
    ]


@pytest.mark.parametrize("mutation", ["report-metric", "case-missing", "forged-trace"])
def test_report_verification_rejects_mutated_observations(inputs, mutation):
    report = evaluate_tool_workflow(*inputs).to_dict()
    if mutation == "report-metric":
        report["summary"]["tool_calls"] = 99
    elif mutation == "case-missing":
        report["cases"].pop()
    else:
        attempts = report["cases"][0]["workflow_trace"]["trace"]["attempts"]
        attempts[0]["tool_results"][0]["value"] = 99
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        verify_tool_workflow_evaluation(*inputs, report)


def test_report_verification_rejects_a_changed_task_contract(inputs):
    episode, workflow, suite = inputs
    report = evaluate_tool_workflow(*inputs).to_dict()
    raw = suite.to_dict()
    raw["cases"][0]["inputs"]["quantity"] = 2
    changed = ToolWorkflowSuite.from_dict(raw)
    with pytest.raises(ReplayMismatchError, match="inputs differ"):
        verify_tool_workflow_evaluation(episode, workflow, changed, report)


def test_suite_grades_budget_cutoff_without_a_final_reply(inputs):
    episode, workflow, suite = inputs
    episode = replace(episode, limits=replace(episode.limits, tool_calls=1))
    document = suite.to_dict()
    first = document["cases"][0]
    del first["expected_final"]
    first["expected_calls"] = [{"tool": "stock"}]
    first["expected_stop"] = "tool_call_budget"
    document["cases"] = [first]
    suite = ToolWorkflowSuite.from_dict(document)
    report = evaluate_tool_workflow(episode, workflow, suite)
    assert report.results[0].matched
    assert report.summary()["completed"] == 0
    assert report.summary()["model_turns"] == 2
    assert report.summary()["tool_calls"] == 1
    assert report.summary()["stop_reasons"] == {"tool_call_budget": 1}


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("duplicate", "case IDs must be unique"),
        ("missing-final", "expects final text"),
        ("unknown-error", "unknown expected workflow tool error"),
    ],
)
def test_workflow_suite_requires_exact_bounded_grading_contract(mutation, error):
    raw = _read("inventory.tool-workflow-suite.json")
    if mutation == "duplicate":
        raw["cases"].append(raw["cases"][0])
    elif mutation == "missing-final":
        del raw["cases"][0]["expected_final"]
    else:
        raw["cases"][-1]["expected_calls"][-1]["error"] = "ignored"
    with pytest.raises(FormatError, match=error):
        ToolWorkflowSuite.from_dict(raw)
