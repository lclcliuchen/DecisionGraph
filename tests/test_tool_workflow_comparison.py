import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph import FormatError, ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowComparison,
    ToolWorkflowSuite,
    compare_tool_workflows,
    evaluate_tool_workflow,
    verify_tool_workflow_comparison,
)

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def inputs():
    return (
        ToolEpisode.from_dict(_read("inventory.workflow-episode.json")),
        ToolWorkflow.from_dict(_read("inventory.quote-only.workflow.json")),
        ToolWorkflow.from_dict(_read("inventory.tool-workflow.json")),
        ToolWorkflowSuite.from_dict(_read("inventory.tool-workflow-suite.json")),
    )


def test_comparison_measures_workflow_changes_on_every_same_input(inputs):
    comparison = compare_tool_workflows(*inputs)
    summary = comparison.summary()
    assert summary["task_matches"] == {"improved": 6, "regressed": 0, "unchanged": 0}
    assert summary["outcomes"] == {"improved": 3, "regressed": 0, "unchanged": 3}
    assert summary["call_sequences"] == {"improved": 6, "regressed": 0, "unchanged": 0}
    assert summary["baseline"]["outcomes_matched"] == 3
    assert summary["candidate"]["outcomes_matched"] == 6
    assert summary["resource_delta"] == {
        "model_turns": 6,
        "model_errors": 0,
        "tool_calls": 6,
        "tool_errors": -1,
    }
    raw = json.loads(encode(comparison.to_dict()))
    case = next(row for row in raw["cases"] if row["candidate"]["id"] == "sensor-nine")
    assert case["baseline"]["final_text"] == "Order total: 85.5."
    assert case["candidate"]["final_text"] == "Requested quantity is unavailable."
    assert case["baseline"]["episode_sha256"] == case["candidate"]["episode_sha256"]
    assert case["baseline"]["trace_sha256"] != case["candidate"]["trace_sha256"]
    assert verify_tool_workflow_comparison(*inputs, raw).to_dict() == raw


def test_comparison_exposes_gains_and_losses_at_constant_outcome_accuracy(inputs):
    episode, baseline, _candidate, suite = inputs
    changed = _read("inventory.tool-workflow.json")
    for step in changed["steps"]:
        if step["id"] in {"quote", "price_unavailable"}:
            step["answer"] = ["An incorrect answer."]
    comparison = compare_tool_workflows(
        episode, baseline, ToolWorkflow.from_dict(changed), suite
    )
    summary = comparison.summary()
    assert (
        summary["baseline"]["outcomes_matched"]
        == summary["candidate"]["outcomes_matched"]
        == 3
    )
    assert summary["outcomes"] == {"improved": 3, "regressed": 3, "unchanged": 0}


@pytest.mark.parametrize(
    "mutation", ["wrong-order", "summary", "observation", "case-inputs"]
)
def test_comparison_verifier_requires_both_programs_and_the_ordered_evidence(
    inputs, mutation
):
    comparison = compare_tool_workflows(*inputs)
    raw = comparison.to_dict()
    episode, baseline, candidate, suite = inputs
    error = "differs from deterministic replay"
    if mutation == "wrong-order":
        baseline, candidate = candidate, baseline
        error = "inputs differ"
    elif mutation == "summary":
        raw["summary"]["resource_delta"]["tool_calls"] = 0
    elif mutation == "observation":
        raw["cases"][0]["baseline"]["final_text"] = "A missing observation."
    else:
        suite = replace(suite, cases=tuple(reversed(suite.cases)))
        error = "inputs differ"
    with pytest.raises(ReplayMismatchError, match=error):
        verify_tool_workflow_comparison(episode, baseline, candidate, suite, raw)


def test_comparison_refuses_mismatched_trajectories_at_construction(inputs):
    episode, baseline, candidate, suite = inputs
    previous = evaluate_tool_workflow(episode, baseline, suite)
    current = evaluate_tool_workflow(episode, candidate, suite)
    shifted = replace(current, results=tuple(reversed(current.results)))
    with pytest.raises(FormatError, match="same ordered task contracts"):
        ToolWorkflowComparison(previous, shifted)


def test_comparison_of_identical_programs_reports_equal_outcomes_and_cost(inputs):
    episode, baseline, _, suite = inputs
    report = compare_tool_workflows(episode, baseline, baseline, suite)
    summary = report.summary()
    assert summary["outcomes"] == {"improved": 0, "regressed": 0, "unchanged": 6}
    assert all(delta == 0 for delta in summary["resource_delta"].values())
    assert all(
        case["baseline"] == case["candidate"] for case in report.to_dict()["cases"]
    )
