import json
from pathlib import Path

import pytest

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.tooling import (
    ExpectedToolResult,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    bind_tool_workflow_suite,
    capture_tool_workflow_evaluation,
    diagnose_tool_workflow_evaluation,
    evaluate_tool_workflow,
    run_tool_episode,
)
from decisiongraph.tooling.evaluation import (
    ToolReplyCache,
    ToolSuite,
    evaluate_tools,
    verify_tool_evaluation,
)
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _call(tool, arguments, value):
    return {"tool": tool, "arguments": arguments, "value": value}


@pytest.fixture
def inventory():
    episode = ToolEpisode.from_dict(_read("inventory.workflow-episode.json"))
    workflow = ToolWorkflow.from_dict(_read("inventory.tool-workflow.json"))
    suite = _read("inventory.tool-workflow-suite.json")
    case = suite["cases"][0]
    case["expected_calls"] = [
        _call("stock", {"key": "starter"}, 12),
        _call("eligible", {"stock": 12, "quantity": 6}, value=True),
        _call("price", {"key": "starter"}, 12),
        _call("multiply", {"left": 12, "right": 6}, 72),
    ]
    suite["cases"] = [case]
    return episode, workflow, suite


def test_native_export_preserves_verified_typed_tool_arguments_and_values(inventory):
    episode, workflow, raw = inventory
    suite = ToolWorkflowSuite.from_dict(raw)
    evaluated = evaluate_tool_workflow(episode, workflow, suite)
    native = bind_tool_workflow_suite(episode, workflow, suite)
    cache = capture_tool_workflow_evaluation(
        episode, workflow, suite, evaluated.to_dict()
    )
    native_report = evaluate_tools(native, cache)
    assert evaluated.metrics().matches == 1
    assert native_report.metrics.matches == 1
    assert native.cases[0].expected_calls == suite.cases[0].expected_calls
    assert (
        verify_tool_evaluation(native, native_report.to_dict(), fixtures=cache)
        == native_report
    )

    raw["cases"][0]["expected_calls"][0]["arguments"]["key"] = "sensor"
    changed_suite = ToolWorkflowSuite.from_dict(raw)
    changed_native = bind_tool_workflow_suite(episode, workflow, changed_suite)
    wrong = evaluate_tools(changed_native, cache)
    assert wrong.metrics.matches == 0
    assert wrong.records[0].transcript == native_report.records[0].transcript
    with pytest.raises(ReplayMismatchError, match="suite"):
        verify_tool_evaluation(changed_native, native_report.to_dict(), fixtures=cache)


@pytest.mark.parametrize(
    ("field", "wrong", "issue"),
    [
        ("arguments", {"stock": 12, "quantity": 1}, "tool_arguments"),
        ("value", 1, "tool_value"),
    ],
)
def test_diagnostics_distinguishes_call_arguments_and_boolean_result_while_text_matches(
    inventory, field, wrong, issue
):
    episode, workflow, raw = inventory
    raw["cases"][0]["expected_calls"][1][field] = wrong
    suite = ToolWorkflowSuite.from_dict(raw)
    source = evaluate_tool_workflow(episode, workflow, suite).to_dict()
    [case] = diagnose_tool_workflow_evaluation(episode, workflow, suite, source).cases
    assert case.outcome_mismatches == ()
    assert not case.matched
    mismatch = case.call_mismatch
    assert mismatch.issue == issue
    assert mismatch.index == 1
    assert mismatch.model_turn == 2
    assert mismatch.call_id == "workflow-check_quantity"
    assert mismatch.actual.value is True
    assert dict(mismatch.actual.arguments) == {"stock": 12.0, "quantity": 6.0}


def test_typed_arguments_can_bind_a_declaration_error(inventory):
    episode, workflow, raw = inventory
    case = raw["cases"][0]
    case["inputs"]["product"] = "missing-product"
    case["expected_final"] = "Unknown product."
    case["expected_calls"] = [
        {
            "tool": "stock",
            "error": "unknown_key",
            "arguments": {"key": "missing-product"},
        }
    ]
    suite = ToolWorkflowSuite.from_dict(raw)
    evaluated = evaluate_tool_workflow(episode, workflow, suite)
    assert evaluated.metrics().matches == 1
    assert evaluated.metrics().tool_errors == 1


def test_invalid_json_arguments_only_match_an_unrestricted_error_contract(inventory):
    episode, _, _ = inventory
    replies = iter((
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "broken-stock",
                        "type": "function",
                        "function": {"name": "stock", "arguments": "{"},
                    }
                ],
            },
        },
        {
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Stock is unavailable."},
        },
    ))

    class Replay:
        def complete(self, _request):
            return next(replies)

    trace = run_tool_episode(episode, Replay())
    cache = ToolReplyCache._capture((trace,))
    contract = {"tool": "stock", "error": "invalid_arguments"}
    document = {
        "schema": "decisiongraph.tool-suite.v2",
        "id": "invalid-stock-arguments",
        "cases": [
            {
                "episode": episode.to_dict(),
                "expected_final": "Stock is unavailable.",
                "expected_calls": [contract],
            }
        ],
    }
    assert evaluate_tools(ToolSuite.from_dict(document), cache).metrics.matches == 1
    contract["arguments"] = {}
    assert evaluate_tools(ToolSuite.from_dict(document), cache).metrics.matches == 0


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (
            {"tool": "stock", "error": "unknown_key", "value": 1},
            "cannot specify a result",
        ),
        ({"tool": "stock", "value": None}, "must be a finite"),
        ({"tool": "stock", "arguments": ["starter"]}, "must be an object"),
    ],
)
def test_call_contract_rejects_invalid_values_and_argument_shape(document, message):
    with pytest.raises(FormatError, match=message):
        ExpectedToolResult.from_dict(document)
