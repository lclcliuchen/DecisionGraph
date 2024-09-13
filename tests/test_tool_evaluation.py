"""Verify tool evaluation, fixed prompt ranking, and held-out replay."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldp.experiment import ReplayMismatch
from ldp.tooling import ModelError, ModelErrorCode, run_tool_episode
from ldp.tooling.evaluation import (
    PromptSearchSettings,
    ToolReplyCache,
    ToolSuite,
    evaluate_tools,
    search_tool_prompts,
    verify_tool_evaluation,
    verify_tool_prompt_search,
)
from ldp.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def catalog():
    training = ToolSuite.from_dict(_read("catalog.training.tool-suite.json"))
    holdout = ToolSuite.from_dict(_read("catalog.holdout.tool-suite.json"))
    settings = PromptSearchSettings.from_dict(_read("catalog.prompt-search.json"))
    fixtures = ToolReplyCache.from_dict(_read("catalog.tool-reply-cache.json"))
    return settings, training, holdout, fixtures


def test_search_replays_rank_and_locked_heldout_results(catalog):
    settings, training, holdout, fixtures = catalog
    result = search_tool_prompts(*catalog)
    assert result.selected_id == "use-catalog"
    assert [item.metrics.matches for item in result.training] == [0, 2, 0]
    assert [item.metrics.matches for item in result.heldout] == [0, 2]
    assert result.heldout[1].metrics.model_turns == 6
    assert result.heldout[1].metrics.tool_calls == 4
    assert result.summary()["reserved_model_turns"] == 40
    assert result.summary()["model_turns"] == 18
    assert result.summary()["tool_calls"] == 8
    assert result.summary()["unique_recorded_episodes"] == 10

    document = json.loads(json.dumps(result.to_dict()))
    assert verify_tool_prompt_search(settings, training, holdout, document) == result
    assert (
        verify_tool_prompt_search(
            settings, training, holdout, document, fixtures=fixtures
        )
        == result
    )
    document["summary"]["selected"] = "estimate"
    with pytest.raises(ReplayMismatch, match="selected prompt"):
        verify_tool_prompt_search(settings, training, holdout, document)

    changed = _read("catalog.holdout.tool-suite.json")
    changed["cases"][0]["expected_final"] = "The total is 121."
    reevaluated = search_tool_prompts(
        settings, training, ToolSuite.from_dict(changed), fixtures
    )
    assert reevaluated.selected_id == result.selected_id
    assert reevaluated.training == result.training
    assert reevaluated.heldout[1].metrics.matches == 1


def test_evaluation_rejects_altered_bindings_and_metrics(catalog):
    _, training, _, fixtures = catalog
    report = evaluate_tools(training, fixtures)
    saved = json.loads(json.dumps(report.to_dict()))
    assert verify_tool_evaluation(training, saved, fixtures=fixtures) == report
    corrupted = deepcopy(saved)
    corrupted["cases"].reverse()
    with pytest.raises(ReplayMismatch, match="case binding"):
        verify_tool_evaluation(training, corrupted)
    corrupted = deepcopy(saved)
    corrupted["metrics"]["matches"] = 1
    with pytest.raises(ReplayMismatch, match="metrics differ"):
        verify_tool_evaluation(training, corrupted)
    corrupted = deepcopy(saved)
    corrupted["cases"][0]["matched"] = True
    with pytest.raises(ReplayMismatch, match="score differs"):
        verify_tool_evaluation(training, corrupted)
    corrupted = deepcopy(saved)
    corrupted["cases"][0]["trace"]["attempts"][0]["reply"]["message"]["content"] = (
        "Another wrong answer."
    )
    assert verify_tool_evaluation(training, corrupted).metrics.matches == 0
    with pytest.raises(ReplayMismatch, match="cached model replies differ"):
        verify_tool_evaluation(training, corrupted, fixtures=fixtures)


def _case(identifier, *, turns=4, calls=4, retries=0, errors=2, expected_tools=None):
    raw = {
        "episode": {
            "schema": "ldp.tool-episode.v2",
            "id": identifier,
            "model": "fixture",
            "messages": [{"role": "user", "content": f"Fixture {identifier}"}],
            "tools": [
                {"name": "price", "operation": "lookup", "entries": {"known": 12}}
            ],
            "limits": {
                "model_turns": turns,
                "tool_calls": calls,
                "model_retries": retries,
                "tool_errors": errors,
            },
        },
        "expected_final": "12",
    }
    if expected_tools is not None:
        raw["expected_tools"] = expected_tools
    return raw


def _lookup(*keys):
    return {
        "finish_reason": "tool_calls",
        "message": {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "id": key,
                    "function": {
                        "name": "price",
                        "arguments": json.dumps({"key": key}),
                    },
                }
                for key in keys
            ],
        },
    }


_FINAL = {"finish_reason": "stop", "message": {"role": "assistant", "content": "12"}}


class _Capture:
    def __init__(self, steps):
        self._steps = iter(steps)
        self.requests = []

    def complete(self, request):
        step = next(self._steps)
        if isinstance(step, ModelErrorCode):
            self.requests.append({"request_sha256": request.fingerprint, "error": step})
            raise ModelError(step)
        self.requests.append({"request_sha256": request.fingerprint, "reply": step})
        return step


def _capture_cache(suite, model_steps):
    records = {}
    for case, steps in zip(suite.cases, model_steps, strict=True):
        capture = _Capture(steps)
        run_tool_episode(case.episode, capture)
        records[case.episode.fingerprint] = {
            "schema": "ldp.tool-fixture.v2",
            "steps": capture.requests,
        }
    return ToolReplyCache.from_dict({
        "schema": "ldp.tool-reply-cache.v2",
        "episodes": records,
    })


def test_metrics_include_failures_retries_and_budgeted_tool_dispatch():
    oversized = _case("request-limit")
    oversized["episode"]["messages"] = [
        {"role": "user", "content": "x" + "\x00" * 16_383}
    ] * 8
    suite = ToolSuite.from_dict({
        "schema": "ldp.tool-suite.v2",
        "id": "failures",
        "cases": [
            _case("recovered", retries=1, expected_tools=["price"]),
            _case("empty-tools", expected_tools=[]),
            _case("turn-cap", turns=1),
            _case("call-cap", calls=1),
            _case("model-error"),
            _case("tool-error", errors=1),
            oversized,
        ],
    })
    fixtures = _capture_cache(
        suite,
        (
            (ModelErrorCode.TRANSPORT, _lookup("missing"), _lookup("known"), _FINAL),
            (_FINAL,),
            (_lookup("known"),),
            (_lookup("missing", "known"),),
            (ModelErrorCode.INVALID_REPLY,),
            (_lookup("missing", "known"),),
            (),
        ),
    )
    report = evaluate_tools(suite, fixtures)
    assert report.metrics.to_dict() == {
        "cases": 7,
        "matches": 1,
        "completed": 2,
        "accuracy": 1 / 7,
        "model_turns": 9,
        "model_errors": 2,
        "tool_calls": 4,
        "tool_errors": 2,
        "stop_reasons": {
            "completed": 2,
            "model_error_budget": 1,
            "model_turn_budget": 1,
            "request_limit": 1,
            "tool_call_budget": 1,
            "tool_error_budget": 1,
        },
    }
    recovered = report.records[0].transcript.attempts
    assert recovered[0].request_fingerprint == recovered[1].request_fingerprint
    assert report.records[0].matched is False
    assert report.records[3].transcript.attempts[0].tool_results == ()
    assert len(report.records[5].transcript.attempts[0].tool_results) == 1
    assert report.records[6].transcript.attempts == ()
    assert verify_tool_evaluation(suite, report.to_dict(), fixtures=fixtures) == report


def test_missing_stale_and_extra_cached_model_records_reject_run(catalog):
    _, training, _, _ = catalog
    document = _read("catalog.tool-reply-cache.json")
    identity = training.cases[0].episode.fingerprint
    missing = deepcopy(document)
    missing["episodes"].pop(identity)
    with pytest.raises(FormatError, match="cache has no matching case"):
        evaluate_tools(training, ToolReplyCache.from_dict(missing))
    stale = deepcopy(document)
    stale["episodes"][identity]["steps"][0]["request_sha256"] = "b" * 64
    with pytest.raises(ReplayMismatch, match="exactly fit the requests"):
        evaluate_tools(training, ToolReplyCache.from_dict(stale))
    extra = deepcopy(document)
    steps = extra["episodes"][identity]["steps"]
    steps.append(steps[0])
    with pytest.raises(ReplayMismatch, match="exactly fit the requests"):
        evaluate_tools(training, ToolReplyCache.from_dict(extra))
    document["episodes"][identity]["steps"][0].pop("request_sha256")
    with pytest.raises(FormatError, match="cached model request SHA-256"):
        ToolReplyCache.from_dict(document)


def test_search_checks_disjoint_inputs_and_reservations_before_playback(
    catalog, monkeypatch
):
    settings, training, holdout, fixtures = catalog

    def no_access(*_args):
        pytest.fail("cache was accessed before checking search inputs")

    monkeypatch.setattr(ToolReplyCache, "play", no_access)
    changed = settings.to_dict()
    changed["model_turn_budget"] = 39
    with pytest.raises(FormatError, match="reserves 40 model turns and 40 tool calls"):
        search_tool_prompts(
            PromptSearchSettings.from_dict(changed), training, holdout, fixtures
        )
    changed["model_turn_budget"] = 40
    changed["tool_call_budget"] = 39
    with pytest.raises(FormatError, match="beyond the declared budget"):
        search_tool_prompts(
            PromptSearchSettings.from_dict(changed), training, holdout, fixtures
        )
    reused = _read("catalog.holdout.tool-suite.json")
    reused["cases"][0]["episode"]["messages"][1]["content"] = (
        "WHAT  is the total for \uff14 starter kits?"
    )
    with pytest.raises(FormatError, match="distinct IDs and normalized user inputs"):
        search_tool_prompts(settings, training, ToolSuite.from_dict(reused), fixtures)


def test_baseline_breaks_ties_and_reuses_equal_request_sequences(catalog, monkeypatch):
    settings, training, holdout, fixtures = catalog
    prompt = training.cases[0].episode.messages[0].content
    settings_doc = settings.to_dict()
    settings_doc["candidates"] = [{"id": "same", "instruction": prompt}]
    settings = PromptSearchSettings.from_dict(settings_doc)
    seen = []
    play = ToolReplyCache.play

    def observed(cache, episode):
        seen.append(episode.fingerprint)
        return play(cache, episode)

    monkeypatch.setattr(ToolReplyCache, "play", observed)
    result = search_tool_prompts(settings, training, holdout, fixtures)
    assert result.selected_id == "baseline"
    assert len(result.heldout) == 1
    assert len(seen) == len(set(seen)) == 4
    assert result.summary()["unique_recorded_episodes"] == 4
    assert result.summary()["model_turns"] == 6

    document = json.loads(json.dumps(result.to_dict()))
    assert verify_tool_prompt_search(settings, training, holdout, document) == result
    document["training"][1]["cases"][0]["trace"]["attempts"][0]["reply"]["message"][
        "content"
    ] = "Another wrong answer."
    with pytest.raises(ReplayMismatch, match="reused episode transcript differs"):
        verify_tool_prompt_search(settings, training, holdout, document)
