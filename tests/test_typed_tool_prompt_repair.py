import json
from pathlib import Path

import pytest

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.tooling import run_tool_episode
from decisiongraph.tooling.evaluation import ToolReplyCache, ToolSuite, evaluate_tools
from decisiongraph.tooling.prompt_repair import (
    PromptIssue,
    PromptRepairSettings,
    propose_tool_prompts,
    repair_tool_prompts,
    verify_tool_prompt_repair,
)

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _suite(id_, product, value, *, arguments=True):
    raw = json.loads((_EXAMPLES / "inventory.workflow-episode.json").read_text())
    raw["id"] = id_
    raw["messages"] = [
        {"role": "system", "content": "Read inventory from the available registry."},
        {"role": "user", "content": f"Check stock for {product}."},
    ]
    contract = {"tool": "stock", "value": value}
    if arguments:
        contract["arguments"] = {"key": product}
    return ToolSuite.from_dict({
        "schema": "decisiongraph.tool-suite.v2",
        "id": id_,
        "cases": [
            {
                "episode": raw,
                "expected_final": "Stock checked.",
                "expected_calls": [contract],
            }
        ],
    })


def _trace(episode, product):
    replies = iter((
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "read-stock",
                        "type": "function",
                        "function": {
                            "name": "stock",
                            "arguments": json.dumps({"key": product}),
                        },
                    }
                ],
            },
        },
        {
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Stock checked."},
        },
    ))

    class Replies:
        def complete(self, _request):
            return next(replies)

    return run_tool_episode(episode, Replies())


def _settings():
    return PromptRepairSettings.from_dict({
        "schema": "decisiongraph.tool-prompt-repair.v2",
        "model_turn_budget": 20,
        "tool_call_budget": 16,
    })


def test_argument_repair_replays_a_real_dispatch_improvement_on_disjoint_tapes():
    settings = _settings()
    training = _suite("train-sensor", "sensor", 6)
    heldout = _suite("check-starter", "starter", 12)
    train = training.cases[0].episode
    hold = heldout.cases[0].episode
    baseline_trace = _trace(train, "starter")
    original = ToolReplyCache._capture((baseline_trace,))
    baseline = evaluate_tools(training, original).to_dict()
    proposals = propose_tool_prompts(settings, training, baseline, original)
    [evidence] = proposals.evidence
    [repair] = proposals.repairs
    assert settings.max_candidates == 4
    assert evidence.issue is PromptIssue.TOOL_ARGUMENTS
    assert evidence.call_mismatch.call_id == "read-stock"
    assert evidence.call_mismatch.expected.arguments == {"key": "sensor"}
    assert evidence.call_mismatch.actual.arguments == {"key": "starter"}
    assert repair.variant.id == "repair-tool-arguments"
    trials = ToolReplyCache._capture((
        baseline_trace,
        _trace(hold, "starter"),
        _trace(repair.variant.apply(train), "sensor"),
        _trace(repair.variant.apply(hold), "starter"),
    ))
    args = (settings, training, heldout, baseline, original, trials)
    report = repair_tool_prompts(*args)
    assert report.search.selected_id == "repair-tool-arguments"
    assert [item.metrics.matches for item in report.search.training] == [0, 1]
    assert [item.metrics.matches for item in report.search.heldout] == [1, 1]
    raw = report.to_dict()
    assert verify_tool_prompt_repair(*args, raw) == report
    raw["proposals"]["evidence"][0]["call_mismatch"]["actual"]["arguments"]["key"] = (
        "sensor"
    )
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        verify_tool_prompt_repair(*args, raw)


def test_fixed_tool_result_discrepancy_does_not_create_a_prompt_trial():
    training = _suite("train-sensor", "sensor", 7)
    holdout = _suite("check-starter", "starter", 12)
    source = ToolReplyCache._capture((_trace(training.cases[0].episode, "sensor"),))
    baseline = evaluate_tools(training, source)
    report = repair_tool_prompts(
        _settings(), training, holdout, baseline.to_dict(), source, source
    )
    [evidence] = report.proposals.evidence
    assert evidence.issue is PromptIssue.NONACTIONABLE_TOOL_RESULT
    assert (
        evidence.call_mismatch.expected.arguments
        == evidence.call_mismatch.actual.arguments
    )
    assert evidence.call_mismatch.expected.value == 7
    assert evidence.call_mismatch.actual.value == 6
    assert report.proposals.repairs == ()
    assert report.summary()["holdout_evaluated"] is False


def test_value_only_contract_can_propose_a_tool_result_repair():
    training = _suite("train-sensor", "sensor", 6, arguments=False)
    source = ToolReplyCache._capture((_trace(training.cases[0].episode, "starter"),))
    baseline = evaluate_tools(training, source)
    report = propose_tool_prompts(_settings(), training, baseline.to_dict(), source)
    [evidence] = report.evidence
    [repair] = report.repairs
    assert evidence.issue is PromptIssue.TOOL_RESULT
    assert evidence.call_mismatch.expected.value == 6
    assert evidence.call_mismatch.actual.value == 12
    assert repair.variant.id == "repair-tool-result"
