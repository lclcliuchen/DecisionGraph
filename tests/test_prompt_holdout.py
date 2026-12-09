import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, encode
from decisiongraph.tooling.evaluation import search_tool_prompts
from decisiongraph.tooling.evaluation_data import PromptSearchSettings, ToolReplyCache, ToolSuite
from decisiongraph.tooling.prompt_holdout import (
    review_tool_prompt_holdout,
    verify_tool_prompt_holdout_review,
)
from decisiongraph.tooling.prompt_objective import optimize_tool_prompts
from decisiongraph.tooling.tool_expectations import ExpectedToolResult, WorkflowCallIssue
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_SETTINGS = "catalog.prompt-search.json"
_TRAINING = "catalog.training.tool-suite.json"
_HOLDOUT = "catalog.holdout.tool-suite.json"
_CACHE = "catalog.tool-reply-cache.json"
_GRAPH = "catalog.prompt-utility.graph.json"


def _read(name):
    return json.loads((_EXAMPLES / name).read_bytes())


@pytest.fixture
def inputs():
    return (
        PromptSearchSettings.from_dict(_read(_SETTINGS)),
        ToolSuite.from_dict(_read(_TRAINING)),
        ToolSuite.from_dict(_read(_HOLDOUT)),
        ToolReplyCache.from_dict(_read(_CACHE)),
    )


def test_review_separates_answers_and_tool_contracts_from_resource_changes(inputs):
    search = search_tool_prompts(*inputs)
    review = review_tool_prompt_holdout(*inputs, search.to_dict())
    summary = review.summary()
    assert summary["paired_cases"] == 2
    for key in ("matches", "answers", "tool_contracts"):
        assert summary[key] == {"improved": 2, "regressed": 0, "unchanged": 0}
    assert summary["resources_delta"] == {
        "model_turns": 4,
        "model_errors": 0,
        "tool_calls": 4,
        "tool_errors": 0,
    }
    assert review.source_fingerprint == document_hash(search.to_dict())
    first = review.cases[0]
    assert first.baseline.call_mismatch.issue is WorkflowCallIssue.MISSING_CALL
    assert first.baseline.answer_matched is False
    assert first.candidate.answer == first.expected_answer == "The total is 120."
    assert first.candidate.call_mismatch is None
    raw = json.loads(encode(review.to_dict()))
    assert verify_tool_prompt_holdout_review(*inputs, search.to_dict(), raw) == review
    raw["cases"][0]["candidate"]["model_turns"] += 1
    with pytest.raises(ReplayMismatchError, match="differs from verified source"):
        verify_tool_prompt_holdout_review(*inputs, search.to_dict(), raw)
    with pytest.raises(FormatError, match="prompt holdout review schema"):
        verify_tool_prompt_holdout_review(
            *inputs, search.to_dict(), {**raw, "schema": "other"}
        )


def test_graph_review_handles_baseline_only_without_synthesizing_pairs(inputs):
    graph = DecisionGraph.from_dict(_read(_GRAPH))
    optimization = optimize_tool_prompts(graph, *inputs)
    review = review_tool_prompt_holdout(
        *inputs, optimization.to_dict(), objective=graph
    )
    assert review.selected_id == "baseline"
    assert review.summary()["paired_cases"] == 0
    assert review.summary()["resources_delta"] is None
    assert review.graph_fingerprint == graph.fingerprint
    assert all(case.candidate is None for case in review.cases)
    assert review.cases[0].baseline.to_dict()["objective"]["utility"] == 0


def test_review_reveals_individual_regression_when_aggregate_accuracy_is_tied(inputs):
    settings, training, holdout, fixtures = inputs
    graph_doc = _read(_GRAPH)
    next(node for node in graph_doc["nodes"] if node["id"] == "call_charge")[
        "value"
    ] = 0.25
    graph = DecisionGraph.from_dict(graph_doc)
    before = search_tool_prompts(*inputs)
    first, second = holdout.cases
    baseline_reply = before.heldout[0].records[0].transcript.attempts[-1].reply
    changed_holdout = replace(
        holdout,
        cases=(
            replace(first, expected_final=baseline_reply.content, expected_tools=()),
            second,
        ),
    )
    args = settings, training, changed_holdout, fixtures
    result = optimize_tool_prompts(graph, *args)
    report = result.to_dict()
    assert result.search.selected_id == "use-catalog"
    assert [trial.metrics.matches for trial in result.search.heldout] == [1, 1]
    review = review_tool_prompt_holdout(*args, report, objective=graph)
    assert review.summary()["matches"] == {
        "improved": 1,
        "regressed": 1,
        "unchanged": 0,
    }
    before, after = review.cases
    assert before.baseline.matched
    assert not before.candidate.matched
    assert after.candidate.matched
    assert not after.baseline.matched
    assert before.candidate.call_mismatch.issue is WorkflowCallIssue.UNEXPECTED_CALL
    assert before.baseline.to_dict()["objective"]["utility"] == 1
    assert before.candidate.to_dict()["objective"]["utility"] == -0.5


def test_review_reports_typed_tool_mismatch_when_final_answer_still_matches(inputs):
    settings, training, holdout, fixtures = inputs
    first, second = holdout.cases
    holdout = replace(
        holdout,
        cases=(
            replace(
                first,
                expected_tools=None,
                expected_calls=(
                    ExpectedToolResult.from_dict({
                        "tool": "unit_price",
                        "arguments": {"key": "different-product"},
                    }),
                ),
            ),
            replace(second, expected_tools=None),
        ),
    )
    args = settings, training, holdout, fixtures
    result = search_tool_prompts(*args)
    review = review_tool_prompt_holdout(*args, result.to_dict())
    first, second = review.cases
    assert first.candidate.answer_matched is True
    assert first.candidate.matched is False
    assert first.candidate.call_mismatch.issue is WorkflowCallIssue.TOOL_ARGUMENTS
    assert first.candidate.call_mismatch.model_turn == 1
    assert second.candidate.calls_matched is None
    assert review.summary()["matches"] == {
        "improved": 1,
        "regressed": 0,
        "unchanged": 1,
    }
    assert review.summary()["tool_contracts"] == {
        "improved": 0,
        "regressed": 0,
        "unchanged": 1,
    }
    altered = result.to_dict()
    altered["summary"]["selected"] = "baseline"
    with pytest.raises(ReplayMismatchError, match="selected prompt"):
        review_tool_prompt_holdout(*args, altered)


@pytest.mark.parametrize("objective", [False, True])
def test_cli_review_verifies_input_paths_and_preserves_existing_report(
    tmp_path, capsys, objective
):
    paths = [str(_EXAMPLES / name) for name in (_SETTINGS, _TRAINING, _HOLDOUT, _CACHE)]
    graph = str(_EXAMPLES / _GRAPH)
    report = tmp_path / "source.json"
    receipt = tmp_path / "review.json"
    creation = ["prompt-optimize", graph] if objective else ["prompt-search"]
    graph_flag = ["--graph", graph] if objective else []
    assert main([*creation, *paths, str(report)]) == 0
    args = [*paths, str(report), str(receipt), *graph_flag]
    assert main(["prompt-review-holdout", *args]) == 0
    assert main(["replay-prompt-holdout-review", *args]) == 0
    summary = json.loads(receipt.read_bytes())["summary"]
    assert summary["paired_cases"] == (0 if objective else 2)
    before = report.read_bytes()
    assert (
        main(["prompt-review-holdout", *paths, str(report), str(report), *graph_flag])
        == 1
    )
    assert "would overwrite input" in capsys.readouterr().err
    assert report.read_bytes() == before
