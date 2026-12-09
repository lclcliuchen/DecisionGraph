import json

import pytest

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.tooling import FixtureTransport, run_tool_episode
from decisiongraph.tooling.evaluation import (
    evaluate_tools,
    search_tool_prompts,
    verify_tool_evaluation,
)
from decisiongraph.tooling.evaluation_data import (
    PromptSearchSettings,
    ToolCase,
    ToolReplyCache,
    ToolSuite,
)
from decisiongraph.tooling.json_answer import JsonAnswerContract, JsonAnswerIssue
from decisiongraph.tooling.prompt_holdout import (
    review_tool_prompt_holdout,
    verify_tool_prompt_holdout_review,
)
from decisiongraph.values import FormatError

_EXPECTED = {"eligible": True, "amount": 0.3}
_TOLERANCE = {"amount": {"abs_tol": 1e-15}}
_ROUNDED = '{"eligible": true, "amount": 0.30000000000000004}'


def _case(identifier, expected=None, tolerance=None):
    raw = {
        "episode": {
            "schema": "decisiongraph.tool-episode.v2",
            "id": identifier,
            "model": "fixture",
            "messages": [
                {"role": "user", "content": f"Return a JSON quote for {identifier}."}
            ],
            "tools": [{"name": "multiply", "operation": "multiply"}],
            "limits": {
                "model_turns": 3,
                "tool_calls": 1,
                "model_retries": 0,
                "tool_errors": 1,
            },
        },
        "expected_json": _EXPECTED if expected is None else expected,
        "expected_tools": ["multiply"],
    }
    if tolerance is not None:
        raw["output_tolerances"] = tolerance
    return raw


def _record(episode, text):
    transport = FixtureTransport.from_dict({
        "schema": "decisiongraph.tool-fixture.v2",
        "steps": [
            {
                "reply": {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "line-total",
                                "type": "function",
                                "function": {
                                    "name": "multiply",
                                    "arguments": json.dumps({"left": 0.1, "right": 3}),
                                },
                            }
                        ],
                    },
                }
            },
            {
                "reply": {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            },
        ],
    })
    return episode, run_tool_episode(episode, transport)


@pytest.mark.parametrize(
    ("answer", "issue", "field"),
    [
        (None, JsonAnswerIssue.MISSING_ANSWER, None),
        (
            '{"eligible":true,"amount":0.3,"amount":0.3}',
            JsonAnswerIssue.INVALID_JSON,
            None,
        ),
        ('{"eligible":true,"amount":NaN}', JsonAnswerIssue.INVALID_JSON, None),
        ('{"eligible":true,"amount":1e309}', JsonAnswerIssue.INVALID_FIELDS, None),
        (["object"], JsonAnswerIssue.INVALID_FIELDS, None),
        ("{}", JsonAnswerIssue.MISSING_FIELD, "amount"),
        (
            '{"eligible":true,"amount":0.3,"currency":"USD"}',
            JsonAnswerIssue.UNEXPECTED_FIELD,
            "currency",
        ),
        ('{"eligible":1,"amount":0.3}', JsonAnswerIssue.FIELD_TYPE, "eligible"),
        ('{"eligible":true,"amount":0.31}', JsonAnswerIssue.FIELD_VALUE, "amount"),
    ],
)
def test_json_answer_mismatches_distinguish_format_structure_and_typed_values(
    answer, issue, field
):
    contract = JsonAnswerContract.from_dict(_EXPECTED, _TOLERANCE)
    if isinstance(answer, list):
        answer = json.dumps(answer)
    mismatch = contract.first_mismatch(answer)
    assert mismatch is not None
    assert mismatch.issue is issue
    assert mismatch.field == field


def test_native_score_checks_json_with_exact_replay_and_declared_tolerance():
    case = ToolCase.from_dict(_case("order", tolerance=_TOLERANCE))
    suite = ToolSuite("orders", (case,))
    record = _record(case.episode, _ROUNDED)
    assert record[1].attempts[0].tool_results[0].value == 0.1 * 3
    cache = ToolReplyCache.capture((record,))
    result = evaluate_tools(suite, cache)
    assert result.metrics.matches == 1
    assert verify_tool_evaluation(suite, result.to_dict(), fixtures=cache) == result
    other = ToolCase.from_dict(_case("order"))
    assert other.episode == case.episode
    assert evaluate_tools(ToolSuite("orders", (other,)), cache).metrics.matches == 0
    with pytest.raises(ReplayMismatchError, match="suite identity differs"):
        verify_tool_evaluation(
            ToolSuite("orders", (other,)), result.to_dict(), fixtures=cache
        )
    assert ToolCase.from_dict(case.to_dict()) == case


def test_expected_json_uses_the_utf8_message_limit_for_unicode_output():
    expected = {"label": "价" * 3_000}
    parsed = JsonAnswerContract.from_dict(expected, {})
    assert parsed.first_mismatch(json.dumps(expected, ensure_ascii=False)) is None
    with pytest.raises(FormatError, match="UTF-8 bytes"):
        JsonAnswerContract.from_dict({"label": "价" * 6_000}, {})


def test_json_case_can_expect_a_declared_subset_of_scalar_fields():
    raw = _case("order", expected={"eligible": True})
    strict = ToolCase.from_dict(raw)
    subset = ToolCase.from_dict({**raw, "allow_extra_json_fields": True})
    assert strict.fingerprint != subset.fingerprint
    assert not strict.answer_matches(_ROUNDED)
    assert subset.answer_matches(_ROUNDED)
    assert not subset.answer_matches('{"amount":0.3}')
    assert not subset.answer_matches('{"eligible":1,"amount":0.3}')
    assert ToolCase.from_dict(subset.to_dict()) == subset
    with pytest.raises(FormatError, match="must be boolean"):
        ToolCase.from_dict({**raw, "allow_extra_json_fields": 1})


def test_exact_text_and_json_expectations_can_apply_to_the_same_answer():
    raw = _case("order", tolerance=_TOLERANCE)
    scored = ToolCase.from_dict({**raw, "expected_final": _ROUNDED})
    assert scored.answer_matches(_ROUNDED)
    assert not scored.answer_matches('{"eligible":true,"amount":0.3}')
    exact = ToolCase.from_dict({
        **raw,
        "expected_final": _ROUNDED,
        "output_tolerances": {},
    })
    assert not exact.answer_matches(_ROUNDED)
    missing = {"episode": raw["episode"]}
    with pytest.raises(FormatError, match="require expected_final or expected_json"):
        ToolCase.from_dict(missing)


def test_holdout_review_reports_json_field_failure_for_the_frozen_prompt():
    training = ToolCase.from_dict(_case("training-order", tolerance=_TOLERANCE))
    holdout = ToolCase.from_dict(_case("holdout-order", tolerance=_TOLERANCE))
    settings = PromptSearchSettings.from_dict({
        "schema": "decisiongraph.tool-prompt-search.v2",
        "candidates": [
            {"id": "quote-json", "instruction": "Respond with a JSON quote."}
        ],
        "model_turn_budget": 12,
        "tool_call_budget": 4,
    })
    [candidate] = settings.candidates
    cache = ToolReplyCache.capture((
        _record(training.episode, "The total is 0.3."),
        _record(candidate.apply(training.episode), _ROUNDED),
        _record(holdout.episode, '{"amount":0.3,"eligible":true}'),
        _record(candidate.apply(holdout.episode), '{"amount":0.3,"eligible":1}'),
    ))
    args = (
        settings,
        ToolSuite("train", (training,)),
        ToolSuite("holdout", (holdout,)),
        cache,
    )
    search = search_tool_prompts(*args)
    assert search.selected_id == "quote-json"
    review = review_tool_prompt_holdout(*args, search.to_dict())
    assert review.summary()["matches"] == {
        "improved": 0,
        "regressed": 1,
        "unchanged": 0,
    }
    [row] = review.to_dict()["cases"]
    assert row["expected_json"] == _EXPECTED
    assert row["baseline"]["answer_matched"] is True
    assert row["candidate"]["calls_matched"] is True
    assert row["candidate"]["json_answer_mismatch"] == {
        "issue": "field_type",
        "field": "eligible",
        "expected": True,
        "observed": 1.0,
    }
    saved = json.loads(encode(review.to_dict()))
    assert verify_tool_prompt_holdout_review(*args, search.to_dict(), saved) == review


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"expected_json": {"amount": None}}, "finite number"),
        ({"output_tolerances": {"eligible": {"abs_tol": 1}}}, "numeric outputs"),
        ({"output_tolerances": {"amount": {"rel_tol": -0.1}}}, "nonnegative"),
    ],
)
def test_native_suite_rejects_invalid_json_answer_contracts(change, message):
    with pytest.raises(FormatError, match=message):
        ToolCase.from_dict({**_case("order"), **change})
