import asyncio
import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from decisiongraph import FormatError, ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    StopReason,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowProgress,
    ToolWorkflowSuite,
    ToolWorkflowTrace,
    bind_tool_workflow,
    compare_tool_workflows,
    complete_tool_workflow_suite,
    evaluate_tool_workflow,
    iter_tool_workflow,
    iter_tool_workflow_async,
    iter_tool_workflow_suite,
    run_tool_workflow,
    run_tool_workflow_async,
    verify_tool_workflow,
    verify_tool_workflow_evaluation,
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


def test_workflow_suite_outcomes_can_be_independent_of_wording(program, episode):
    suite = ToolWorkflowSuite.from_dict(
        _read("inventory.availability.tool-workflow-suite.json")
    )
    baseline = ToolWorkflow.from_dict(program)
    program["steps"][2]["answer"] = ["Stock decision recorded."]
    candidate = ToolWorkflow.from_dict(program)
    report = evaluate_tool_workflow(episode, candidate, suite)
    assert report.summary()["matches"] == 6
    assert report.summary()["tool_calls"] == 11
    assert report.summary()["tool_errors"] == 1
    assert report.results[1].trace.outputs == {
        "available": False,
        "product": "sensor",
        "quantity": 9.0,
        "stock": 6.0,
    }
    saved = list(
        iter_tool_workflow_suite(episode, candidate, suite, max_new_attempts=4)
    )[-1]
    resumed = list(
        iter_tool_workflow_suite(
            episode, candidate, suite, resume=saved, max_new_attempts=32
        )
    )[-1]
    assert (
        complete_tool_workflow_suite(episode, candidate, suite, resumed).to_dict()
        == report.to_dict()
    )

    comparison = compare_tool_workflows(episode, baseline, candidate, suite)
    assert comparison.summary()["outcomes"] == {
        "improved": 0,
        "regressed": 0,
        "unchanged": 6,
    }
    first = comparison.to_dict()["cases"][0]
    assert first["baseline"]["final_text"] != first["candidate"]["final_text"]
    assert first["baseline"]["outputs"] == first["candidate"]["outputs"]
    raw = report.to_dict()
    raw["cases"][0]["workflow_trace"]["outputs"]["available"] = 1
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        verify_tool_workflow_evaluation(episode, candidate, suite, raw)


@pytest.mark.parametrize(
    "mutation", ["missing-value", "different-scalar-kind", "required-text"]
)
def test_typed_workflow_grading_detects_relevant_changes(program, episode, mutation):
    document = _read("inventory.availability.tool-workflow-suite.json")
    case_id = "starter-six"
    if mutation == "missing-value":
        document["cases"][0]["expected_outputs"]["unknown"] = 1
    elif mutation == "different-scalar-kind":
        document["cases"][0]["expected_outputs"]["available"] = 1
    else:
        program["steps"][3]["answer"] = ["A different unknown-product message."]
        case_id = "unknown-two"
    suite = ToolWorkflowSuite.from_dict(document)
    report = evaluate_tool_workflow(episode, ToolWorkflow.from_dict(program), suite)
    [failed] = [row for row in report.results if not row.matched]
    assert failed.trace.transcript.id == case_id
    assert not failed.outcome_matched
    assert failed.calls_matched


def test_nonterminal_cases_cannot_assert_structured_outputs():
    document = _read("inventory.availability.tool-workflow-suite.json")
    document["cases"][0]["expected_stop"] = "tool_call_budget"
    with pytest.raises(FormatError, match="expects final text or typed outputs"):
        ToolWorkflowSuite.from_dict(document)


@pytest.mark.parametrize("tolerance", [{"abs_tol": 1e-15}, {"rel_tol": 1e-15}])
def test_typed_workflow_scoring_can_allow_rounding_for_one_numeric_output(tolerance):
    episode = ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))
    workflow = ToolWorkflow.from_dict({
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "add_fee",
        "inputs": {"price": "number", "fee": "number"},
        "steps": [
            {
                "id": "add_fee",
                "tool": "add",
                "next": "total",
                "on_error": "unavailable",
                "arguments": {"left": {"input": "price"}, "right": {"input": "fee"}},
            },
            {
                "id": "total",
                "answer": ["Subtotal recorded."],
                "outputs": {"total": {"result": "add_fee"}},
            },
            {"id": "unavailable", "answer": ["Subtotal unavailable."]},
        ],
    })
    expected = float(Decimal("0.10") + Decimal("0.20"))
    raw = {
        "schema": "decisiongraph.tool-workflow-suite.v2",
        "id": "decimal-fee",
        "cases": [
            {
                "id": "decimal-order",
                "inputs": {"price": 0.1, "fee": 0.2},
                "expected_outputs": {"total": expected},
                "expected_calls": [{"tool": "add"}],
            }
        ],
    }
    exact = ToolWorkflowSuite.from_dict(raw)
    strict_report = evaluate_tool_workflow(episode, workflow, exact)
    assert strict_report.results[0].trace.outputs["total"] == 0.30000000000000004
    assert strict_report.results[0].calls_matched
    assert not strict_report.results[0].matched

    raw["cases"][0]["output_tolerances"] = {"total": tolerance}
    tolerant = ToolWorkflowSuite.from_dict(raw)
    evaluated = evaluate_tool_workflow(episode, workflow, tolerant)
    assert evaluated.results[0].trace == strict_report.results[0].trace
    tuned = evaluated.to_dict()
    assert evaluated.summary()["matches"] == 1
    replay = verify_tool_workflow_evaluation(episode, workflow, tolerant, tuned)
    assert replay.to_dict() == tuned
    with pytest.raises(ReplayMismatchError, match="inputs differ"):
        verify_tool_workflow_evaluation(episode, workflow, exact, tuned)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("available", 0.1, "numeric outputs contains unknown fields"),
        ("missing", 0.1, "numeric outputs contains unknown fields"),
        ("stock", -1, "must be nonnegative"),
        ("stock", float("inf"), "must be a finite number"),
    ],
)
def test_workflow_tolerances_only_apply_to_declared_finite_numeric_expectations(
    field, value, message
):
    raw = _read("inventory.availability.tool-workflow-suite.json")
    raw["cases"][0]["output_tolerances"] = {field: {"abs_tol": value}}
    with pytest.raises(FormatError, match=message):
        ToolWorkflowSuite.from_dict(raw)
