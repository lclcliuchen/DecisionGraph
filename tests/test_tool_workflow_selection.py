import json
from dataclasses import replace
from pathlib import Path

import pytest

from ldp import FormatError, ReplayMismatchError
from ldp.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    WorkflowSelectionLimits,
    select_tool_workflow,
    verify_tool_workflow_selection,
)
from ldp.tooling import workflow_comparison as comparison_runner
from ldp.tooling import workflow_selection as selection_runner

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _suite(name, orders, *, require_text=False):
    cases = []
    for product, quantity, zone, total in orders:
        case = {
            "id": f"{product}-{quantity}-{zone}",
            "inputs": {"product": product, "quantity": quantity, "zone": zone},
            "expected_outputs": {"total": total},
            "expected_calls": [
                {"tool": tool}
                for tool in ("unit_price", "delivery_fee", "multiply", "add")
            ],
        }
        if require_text:
            case["expected_final"] = f"Delivered total: {total}."
        cases.append(case)
    return ToolWorkflowSuite.from_dict({
        "schema": "ldp.tool-workflow-suite.v2",
        "id": name,
        "cases": cases,
    })


@pytest.fixture
def programs():
    grouped = _read("delivery.batch.tool-workflow.json")
    answer = next(step for step in grouped["steps"] if step["id"] == "quote")
    answer["outputs"] = {"total": {"result": "total"}}
    group, *rest = grouped["steps"]
    [first, second] = group["calls"]
    serial = {
        **grouped,
        "start": first["id"],
        "steps": [
            {**first, "next": second["id"], "on_error": group["on_error"]},
            {**second, "next": group["next"], "on_error": group["on_error"]},
            *rest,
        ],
    }
    return serial, grouped


@pytest.fixture
def inputs(programs):
    episode = ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))
    baseline, candidate = map(ToolWorkflow.from_dict, programs)
    training = _suite(
        "train-delivery", [("starter", 6, "remote", 79.0), ("sensor", 2, "local", 22.0)]
    )
    holdout = _suite(
        "check-delivery",
        [("starter", 1, "local", 15.0), ("sensor", 3, "remote", 35.5)],
        require_text=True,
    )
    return episode, baseline, (candidate,), training, holdout


def test_workflow_selection_prefers_fewer_turns_at_equal_task_quality(inputs):
    limits = WorkflowSelectionLimits(model_turns=40, tool_calls=32)
    report = select_tool_workflow(*inputs, limits=limits)
    assert report.selected_index == 1
    assert [row.metrics.matches for row in report.training] == [2, 2]
    assert [row.metrics.model_turns for row in report.training] == [10, 8]
    assert report.holdout.candidate.metrics().matches == 2
    assert report.holdout.summary()["resource_delta"]["model_turns"] == -2
    assert report.summary()["model_turns"] == 36
    assert report.summary()["tool_calls"] == 32
    assert report.summary()["reserved_model_turns"] == 40
    assert (
        verify_tool_workflow_selection(*inputs, report.to_dict(), limits=limits)
        == report
    )


def test_holdout_cannot_replace_locked_training_choice(inputs, programs, monkeypatch):
    episode, baseline, _, training, holdout = inputs
    grouped = programs[1]
    quote = next(step for step in grouped["steps"] if step["id"] == "quote")
    quote["answer"] = ["Quote ready."]
    quick = ToolWorkflow.from_dict(grouped)
    quote["outputs"] = {"total": 0}
    invalid = ToolWorkflow.from_dict(grouped)
    visited = []
    observed = selection_runner.evaluate_tool_workflow

    def observe(episode, workflow, suite):
        visited.append((workflow.fingerprint, suite.id))
        return observed(episode, workflow, suite)

    monkeypatch.setattr(selection_runner, "evaluate_tool_workflow", observe)
    monkeypatch.setattr(comparison_runner, "evaluate_tool_workflow", observe)
    report = select_tool_workflow(
        episode, baseline, (quick, invalid), training, holdout
    )
    assert report.selected_index == 1
    assert report.holdout.summary()["task_matches"] == {
        "improved": 0,
        "regressed": 2,
        "unchanged": 0,
    }
    assert visited == [
        (baseline.fingerprint, training.id),
        (quick.fingerprint, training.id),
        (invalid.fingerprint, training.id),
        (baseline.fingerprint, holdout.id),
        (quick.fingerprint, holdout.id),
    ]


def test_ties_keep_baseline_and_evaluate_one_holdout_program(inputs, programs):
    episode, _, (fast,), training, holdout = inputs
    grouped = programs[1]
    quote = next(step for step in grouped["steps"] if step["id"] == "quote")
    quote["answer"] = ["A different wording."]
    alternate = ToolWorkflow.from_dict(grouped)
    report = select_tool_workflow(episode, fast, (alternate,), training, holdout)
    assert report.selected_index == 0
    assert report.holdout.baseline is report.holdout.candidate
    assert report.summary()["model_turns"] == report.summary()["tool_calls"] == 24


@pytest.mark.parametrize(
    "limits", [WorkflowSelectionLimits(39, 32), WorkflowSelectionLimits(40, 31)]
)
def test_select_reserves_the_entire_training_and_holdout_budget_first(
    inputs, limits, monkeypatch
):
    def unexpectedly_called(*_args):
        pytest.fail("scoring started after the budget was exhausted")

    monkeypatch.setattr(selection_runner, "evaluate_tool_workflow", unexpectedly_called)
    with pytest.raises(FormatError, match="reserves 40 turns and 32 tool calls"):
        select_tool_workflow(*inputs, limits=limits)


@pytest.mark.parametrize("same", ["id", "inputs"])
def test_workflow_selection_rejects_training_holdout_overlap(inputs, same):
    episode, baseline, candidates, training, holdout = inputs
    duplicate = (
        replace(holdout.cases[0], id=training.cases[0].id)
        if same == "id"
        else replace(holdout.cases[0], inputs=training.cases[0].inputs)
    )
    with pytest.raises(FormatError, match="distinct case IDs and typed inputs"):
        select_tool_workflow(
            episode,
            baseline,
            candidates,
            training,
            replace(holdout, cases=(duplicate,)),
        )


def test_workflow_selection_rejects_duplicate_programs_and_forged_winner(inputs):
    episode, baseline, _, training, holdout = inputs
    with pytest.raises(FormatError, match="requires distinct programs"):
        select_tool_workflow(episode, baseline, (baseline,), training, holdout)
    report = select_tool_workflow(*inputs).to_dict()
    report["summary"]["selected_index"] = 0
    with pytest.raises(
        ReplayMismatchError, match="selection differs from deterministic replay"
    ):
        verify_tool_workflow_selection(*inputs, report)
