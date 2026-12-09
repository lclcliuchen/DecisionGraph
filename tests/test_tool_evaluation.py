"""Verify tool evaluation, fixed prompt ranking, and held-out replay."""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock

import pytest

from decisiongraph.cli import main
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import encode
from decisiongraph.tooling import ModelError, ModelErrorCode, run_tool_episode
from decisiongraph.tooling import evaluation as scheduler
from decisiongraph.tooling.evaluation import (
    PromptSearchSettings,
    ToolReplyCache,
    ToolSuite,
    evaluate_tools,
    search_tool_prompts,
    verify_tool_evaluation,
    verify_tool_prompt_search,
)
from decisiongraph.tooling.prompt_repair import (
    PromptIssue,
    PromptRepairSettings,
    propose_tool_prompts,
    repair_tool_prompts,
    verify_tool_prompt_repair,
)
from decisiongraph.values import FormatError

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
            "schema": "decisiongraph.tool-episode.v2",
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


def _capture_document(suite, model_steps):
    records = {}
    for case, steps in zip(suite.cases, model_steps, strict=True):
        capture = _Capture(steps)
        run_tool_episode(case.episode, capture)
        records[case.episode.fingerprint] = {
            "schema": "decisiongraph.tool-fixture.v2",
            "steps": capture.requests,
        }
    return {"schema": "decisiongraph.tool-reply-cache.v2", "episodes": records}


def _capture_cache(suite, model_steps):
    return ToolReplyCache.from_dict(_capture_document(suite, model_steps))


def test_evaluator_matches_expected_calls_including_a_recovered_error():
    case = _case("recovered-error")
    case["expected_calls"] = [
        {"tool": "price", "error": "unknown_key"},
        {"tool": "price"},
    ]
    raw = {"schema": "decisiongraph.tool-suite.v2", "id": "typed-calls", "cases": [case]}
    suite = ToolSuite.from_dict(raw)
    fixtures = _capture_cache(suite, ((_lookup("missing", "known"), _FINAL),))
    report = evaluate_tools(suite, fixtures)
    assert report.metrics.matches == 1
    assert report.metrics.tool_errors == 1
    assert report.metrics.tool_calls == 2
    assert verify_tool_evaluation(suite, report.to_dict(), fixtures=fixtures) == report
    assert ToolSuite.from_dict(suite.to_dict()).fingerprint == suite.fingerprint

    case["expected_calls"].reverse()
    changed = ToolSuite.from_dict(raw)
    assert evaluate_tools(changed, fixtures).metrics.matches == 0
    del case["expected_calls"]
    case["expected_tools"] = ["price", "price"]
    assert evaluate_tools(ToolSuite.from_dict(raw), fixtures).metrics.matches == 0


def test_evaluator_can_expect_a_recovered_unrecognized_tool():
    case = _case("unknown-tool-recovery")
    case["expected_calls"] = [{"tool": "undeclared", "error": "unknown_tool"}]
    raw = {"schema": "decisiongraph.tool-suite.v2", "id": "unknown-tool", "cases": [case]}
    suite = ToolSuite.from_dict(raw)
    reply = _lookup("known")
    reply["message"]["tool_calls"][0]["function"]["name"] = "undeclared"
    fixtures = _capture_cache(suite, ((reply, _FINAL),))
    assert evaluate_tools(suite, fixtures).metrics.matches == 1

    case["expected_calls"][0]["error"] = "unknown_key"
    with pytest.raises(
        FormatError, match="declared tools or matching unknown-tool errors"
    ):
        ToolSuite.from_dict(raw)


def test_evaluation_cases_reject_two_competing_call_contracts():
    case = _case("duplicate-contract", expected_tools=["price"])
    case["expected_calls"] = [{"tool": "price"}]
    with pytest.raises(FormatError, match="expected_tools or expected_calls"):
        ToolSuite.from_dict({
            "schema": "decisiongraph.tool-suite.v2",
            "id": "typed-calls",
            "cases": [case],
        })


def test_metrics_include_failures_retries_and_budgeted_tool_dispatch():
    oversized = _case("request-limit")
    oversized["episode"]["messages"] = [
        {"role": "user", "content": "x" + "\x00" * 16_383}
    ] * 8
    suite = ToolSuite.from_dict({
        "schema": "decisiongraph.tool-suite.v2",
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


@pytest.mark.parametrize("workers", [1, 2])
def test_search_checks_disjoint_inputs_and_reservations_before_playback(
    catalog, monkeypatch, workers
):
    settings, training, holdout, fixtures = catalog

    def no_access(*_args):
        pytest.fail("cache was accessed before checking search inputs")

    monkeypatch.setattr(ToolReplyCache, "play", no_access)
    changed = settings.to_dict()
    changed["model_turn_budget"] = 39
    with pytest.raises(FormatError, match="reserves 40 model turns and 40 tool calls"):
        search_tool_prompts(
            PromptSearchSettings.from_dict(changed),
            training,
            holdout,
            fixtures,
            workers=workers,
        )
    changed["model_turn_budget"] = 40
    changed["tool_call_budget"] = 39
    with pytest.raises(FormatError, match="beyond the declared budget"):
        search_tool_prompts(
            PromptSearchSettings.from_dict(changed),
            training,
            holdout,
            fixtures,
            workers=workers,
        )
    reused = _read("catalog.holdout.tool-suite.json")
    reused["cases"][0]["episode"]["messages"][1]["content"] = (
        "WHAT  is the total for \uff14 starter kits?"
    )
    with pytest.raises(FormatError, match="distinct IDs and normalized user inputs"):
        search_tool_prompts(
            settings, training, ToolSuite.from_dict(reused), fixtures, workers=workers
        )


@pytest.mark.parametrize("workers", [1, 2])
def test_baseline_breaks_ties_and_reuses_equal_request_sequences(
    catalog, monkeypatch, workers
):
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
    result = search_tool_prompts(
        settings, training, holdout, fixtures, workers=workers, max_in_flight=4
    )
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


def test_concurrent_evaluation_orders_reports_and_bounds_completed_backlog(monkeypatch):
    ids = [f"case-{index}" for index in range(6)]
    suite = ToolSuite.from_dict({
        "schema": "decisiongraph.tool-suite.v2",
        "id": "ordered-window",
        "cases": [_case(identifier, expected_tools=["price"]) for identifier in ids],
    })
    fixtures = _capture_cache(suite, ((_lookup("known"), _FINAL),) * len(ids))
    serial = evaluate_tools(suite, fixtures)
    play = ToolReplyCache.play
    release = Event()
    prefetched = Event()
    lock = Lock()
    submitted = []
    completed = []

    class TrackedPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            with lock:
                submitted.append(args[0].id)
            return super().submit(fn, *args, **kwargs)

    def delayed(cache, episode):
        if episode.id == ids[0]:
            assert release.wait(5)
        trace = play(cache, episode)
        with lock:
            completed.append(episode.id)
            if set(completed) == set(ids[1:3]):
                prefetched.set()
        return trace

    monkeypatch.setattr(scheduler, "ThreadPoolExecutor", TrackedPool)
    monkeypatch.setattr(ToolReplyCache, "play", delayed)
    with ThreadPoolExecutor(max_workers=1) as caller:
        run = caller.submit(evaluate_tools, suite, fixtures, workers=2, max_in_flight=3)
        try:
            assert prefetched.wait(5)
            # Completed work still occupies the scheduling window until its
            # declared predecessor is consumed.
            with lock:
                assert submitted == ids[:3]
                assert set(completed) == set(ids[1:3])
        finally:
            release.set()
        concurrent = run.result(timeout=5)
    assert submitted == ids
    assert completed[2] == ids[0]
    assert encode(concurrent.to_dict()) == encode(serial.to_dict())
    assert (
        verify_tool_evaluation(suite, concurrent.to_dict(), fixtures=fixtures) == serial
    )


def test_prompt_schedule_finishes_training_before_holdout(catalog, monkeypatch):
    settings, training, holdout, fixtures = catalog
    serial = search_tool_prompts(*catalog)
    play = ToolReplyCache.play
    completed = set()
    lock = Lock()
    heldout_ids = {case.episode.id for case in holdout.cases}
    training_count = len(training.cases) * (len(settings.candidates) + 1)

    def observed(cache, episode):
        if episode.id in heldout_ids:
            with lock:
                assert len(completed) == training_count
            return play(cache, episode)
        trace = play(cache, episode)
        with lock:
            completed.add(episode.fingerprint)
        return trace

    monkeypatch.setattr(ToolReplyCache, "play", observed)
    concurrent = search_tool_prompts(*catalog, workers=4, max_in_flight=6)
    assert encode(concurrent.to_dict()) == encode(serial.to_dict())
    assert (
        verify_tool_prompt_search(
            settings, training, holdout, concurrent.to_dict(), fixtures=fixtures
        )
        == serial
    )


def test_concurrent_errors_are_reported_in_input_order(catalog, monkeypatch):
    _, suite, _, fixtures = catalog
    primary, secondary = (case.episode.id for case in suite.cases)
    later_finished = Event()

    def failing(_self, episode):
        if episode.id == primary:
            assert later_finished.wait(5)
            raise ReplayMismatch(f"first case {primary}")
        later_finished.set()
        raise FormatError(f"second case {secondary}")

    monkeypatch.setattr(ToolReplyCache, "play", failing)
    with pytest.raises(ReplayMismatch, match=f"first case {primary}"):
        evaluate_tools(suite, fixtures, workers=2)


@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({"workers": 0}, "workers"),
        ({"workers": True}, "workers"),
        ({"workers": 17}, "workers"),
        ({"workers": 3, "max_in_flight": 2}, "max_in_flight"),
        ({"max_in_flight": 65}, "max_in_flight"),
    ],
)
def test_invalid_schedule_fails_before_fixtures(catalog, monkeypatch, options, field):
    _, suite, _, fixtures = catalog

    def reject(*_args):
        pytest.fail("cache accessed using an invalid schedule")

    monkeypatch.setattr(ToolReplyCache, "play", reject)
    with pytest.raises(FormatError, match=field):
        evaluate_tools(suite, fixtures, **options)


@pytest.mark.parametrize("command", ["tool-evaluate", "prompt-search"])
def test_cli_concurrent_failure_preserves_last_report(
    catalog, command, tmp_path, capsys
):
    _, suite, _, _ = catalog
    cache = tmp_path / "cache.json"
    report = tmp_path / "report.json"
    document = _read("catalog.tool-reply-cache.json")
    cache.write_text(encode(document), encoding="utf-8")
    training = _EXAMPLES / "catalog.training.tool-suite.json"
    paths = [training]
    if command == "prompt-search":
        paths = [
            _EXAMPLES / "catalog.prompt-search.json",
            training,
            _EXAMPLES / "catalog.holdout.tool-suite.json",
        ]
    arguments = [command, *map(str, (*paths, cache, report))]
    assert main(arguments) == 0
    original = report.read_bytes()
    assert main([*arguments, "--workers", "2", "--max-in-flight", "4"]) == 0
    assert report.read_bytes() == original
    document["episodes"][suite.cases[0].episode.fingerprint]["steps"][0][
        "request_sha256"
    ] = "b" * 64
    cache.write_text(encode(document), encoding="utf-8")
    assert main([*arguments, "--workers", "2"]) != 0
    assert "exactly fit the requests" in capsys.readouterr().err
    assert report.read_bytes() == original
    assert not list(tmp_path.glob(".decisiongraph-trace-*"))


def _repair_example():
    return PromptRepairSettings.from_dict(_read("catalog.prompt-repair.json"))


def _repair_trials():
    return ToolReplyCache.from_dict(_read("catalog.prompt-repair-replies.json"))


def _answer(text):
    return {"finish_reason": "stop", "message": {"role": "assistant", "content": text}}


def _suite(identifier, *cases):
    return ToolSuite.from_dict({
        "schema": "decisiongraph.tool-suite.v2",
        "id": identifier,
        "cases": list(cases),
    })


def _under_prompt(suite, prompt):
    return replace(
        suite,
        cases=tuple(
            replace(case, episode=prompt.apply(case.episode)) for case in suite.cases
        ),
    )


def test_verified_repairs_generate_rank_and_replay_the_catalog(catalog):
    _, training, holdout, source = catalog
    settings, trials = _repair_example(), _repair_trials()
    baseline = evaluate_tools(training, source).to_dict()
    proposals = propose_tool_prompts(settings, training, baseline, source)
    assert [row.issue for row in proposals.evidence] == [PromptIssue.TOOL_SEQUENCE] * 2
    (repair,) = proposals.repairs
    base_instruction = training.cases[0].episode.messages[0].content
    assert repair.variant.instruction.startswith(base_instruction + "\n\n")
    assert all(
        case.expected_final not in repair.variant.instruction for case in training.cases
    )
    assert repair.cases == ("catalog-four", "catalog-twelve")
    assert [row.trace_fingerprint for row in proposals.evidence] == [
        scheduler.document_hash(row["trace"]) for row in baseline["cases"]
    ]

    serial = repair_tool_prompts(settings, training, holdout, baseline, source, trials)
    parallel = repair_tool_prompts(
        settings,
        training,
        holdout,
        baseline,
        source,
        trials,
        workers=2,
        max_in_flight=3,
    )
    assert encode(parallel.to_dict()) == encode(serial.to_dict())
    assert serial.search.selected_id == "repair-tool-sequence"
    assert serial.summary()["training_selected"]["matches"] == 2
    assert serial.summary()["heldout_selected"]["matches"] == 2
    assert serial.summary()["reserved_model_turns"] == 32
    saved = serial.to_dict()
    assert saved["decisions"][0] == {
        "prompt": "repair-tool-sequence",
        "new_matches": ["catalog-four", "catalog-twelve"],
        "regressions": [],
        "accepted": True,
    }
    assert (
        verify_tool_prompt_repair(
            settings, training, holdout, baseline, source, trials, saved
        )
        == serial
    )
    saved["proposals"]["evidence"][0]["trace_sha256"] = "a" * 64
    with pytest.raises(ReplayMismatch, match="differs from deterministic replay"):
        verify_tool_prompt_repair(
            settings, training, holdout, baseline, source, trials, saved
        )


@pytest.mark.parametrize("preserves_control", [False, True])
def test_repair_control_gate_freezes_only_eligible_prompt_before_holdout(
    preserves_control,
):
    cases = [_case(name) for name in ("original-pass", "known-miss", "second-miss")]
    template = "Return the amount in {format}."
    for case in cases:
        case["episode"]["messages"].insert(0, {"role": "system", "content": template})
    training = _suite("training", *cases)
    holdout = _suite("holdout", _case("holdout-separate"))
    train = _capture_document(
        training, ((_FINAL,), (_answer("wrong"),), (_answer("missing"),))
    )
    source = ToolReplyCache.from_dict(train)
    settings = _repair_example()
    baseline = evaluate_tools(training, source).to_dict()
    plan = propose_tool_prompts(settings, training, baseline, source)
    assert [item.issue for item in plan.evidence] == [
        PromptIssue.CONTROL,
        PromptIssue.ANSWER_GROUNDING,
        PromptIssue.ANSWER_GROUNDING,
    ]
    (repair,) = plan.repairs
    assert repair.variant.instruction.startswith(template)
    assert repair.variant.instruction.count("{format}") == 1

    under_repair = _capture_document(
        _under_prompt(training, repair.variant),
        (
            (_FINAL if preserves_control else _answer("regressed"),),
            (_FINAL,),
            (_FINAL,),
        ),
    )
    heldout_base = _capture_document(holdout, ((_answer("missed"),),))
    rows = {**train["episodes"], **under_repair["episodes"], **heldout_base["episodes"]}
    if preserves_control:
        heldout_repair = _capture_document(
            _under_prompt(holdout, repair.variant), ((_FINAL,),)
        )
        rows.update(heldout_repair["episodes"])
    trials = ToolReplyCache.from_dict({
        "schema": "decisiongraph.tool-reply-cache.v2",
        "episodes": rows,
    })
    report = repair_tool_prompts(settings, training, holdout, baseline, source, trials)
    candidate = report.search.training[1]
    assert candidate.metrics.matches > report.search.training[0].metrics.matches
    (decision,) = report.to_dict()["decisions"]
    assert decision["accepted"] is preserves_control
    assert decision["regressions"] == ([] if preserves_control else ["original-pass"])
    assert report.search.selected_id == (
        repair.variant.id if preserves_control else "baseline"
    )
    assert len(report.search.heldout) == (2 if preserves_control else 1)
    assert all(
        row.prompt.id in {"baseline", report.search.selected_id}
        for row in report.search.heldout
    )


def test_nonactionable_failures_do_not_request_trial_or_holdout_tapes():
    training = _suite("training", _case("failed-transport"))
    holdout = _suite("holdout", _case("private-holdout"))
    source = _capture_cache(training, ((ModelErrorCode.TRANSPORT,),))
    baseline = evaluate_tools(training, source).to_dict()
    report = repair_tool_prompts(
        _repair_example(), training, holdout, baseline, source, source
    )
    assert report.proposals.evidence[0].issue is PromptIssue.NONACTIONABLE_STOP
    assert not report.proposals.repairs
    assert report.search is None
    assert report.summary()["status"] == "no_proposals"
    assert report.summary()["holdout_evaluated"] is False


def test_proposals_classify_tool_errors_and_combined_rules_without_copying_history():
    training = _suite("training", _case("tool-miss"), _case("wrong-answer"))
    source = _capture_cache(
        training,
        (
            (_lookup("missing"), _answer("private-history-output")),
            (_answer("different private answer"),),
        ),
    )
    baseline = evaluate_tools(training, source).to_dict()
    report = propose_tool_prompts(_repair_example(), training, baseline, source)
    assert [row.issue for row in report.evidence] == [
        PromptIssue.TOOL_RECOVERY,
        PromptIssue.ANSWER_GROUNDING,
    ]
    assert [item.variant.id for item in report.repairs] == [
        "repair-answer-grounding",
        "repair-tool-recovery",
        "repair-combined",
    ]
    assert report.repairs[-1].cases == ("tool-miss", "wrong-answer")
    assert all("private" not in item.variant.instruction for item in report.repairs)


def test_proposals_require_one_shared_baseline_instruction():
    cases = [_case("first"), _case("second")]
    for case, text in zip(cases, ("Respond in USD.", "Respond in EUR."), strict=True):
        case["episode"]["messages"].insert(0, {"role": "system", "content": text})
    training = _suite("training", *cases)
    source = _capture_cache(training, ((_answer("wrong"),), (_answer("incorrect"),)))
    baseline = evaluate_tools(training, source).to_dict()
    with pytest.raises(FormatError, match="requires a shared baseline instruction"):
        propose_tool_prompts(_repair_example(), training, baseline, source)


def test_prompt_repair_rejects_forged_baseline_and_rebound_trial_tape(catalog):
    _, training, holdout, source = catalog
    settings, trials = _repair_example(), _repair_trials()
    baseline = evaluate_tools(training, source).to_dict()
    forged = deepcopy(baseline)
    forged["cases"][0]["trace"]["attempts"][0]["reply"]["message"]["content"] = (
        "Different wrong output"
    )
    with pytest.raises(ReplayMismatch, match="cached model replies differ"):
        propose_tool_prompts(settings, training, forged, source)

    changed = _read("catalog.prompt-repair-replies.json")
    key = training.cases[0].episode.fingerprint
    changed["episodes"][key]["steps"][0]["reply"]["message"]["content"] = (
        "A different baseline"
    )
    with pytest.raises(ReplayMismatch, match="trial cache changed or omitted"):
        repair_tool_prompts(
            settings,
            training,
            holdout,
            baseline,
            source,
            ToolReplyCache.from_dict(changed),
        )

    with pytest.raises(FormatError, match="distinct IDs and normalized user inputs"):
        repair_tool_prompts(settings, training, training, baseline, source, trials)
    restricted = replace(settings, model_turn_budget=31)
    with pytest.raises(FormatError, match="beyond the declared budget"):
        repair_tool_prompts(restricted, training, holdout, baseline, source, trials)


def test_cli_derives_local_proposals_and_replays_repair(tmp_path, capsys):
    settings = _EXAMPLES / "catalog.prompt-repair.json"
    training = _EXAMPLES / "catalog.training.tool-suite.json"
    holdout = _EXAMPLES / "catalog.holdout.tool-suite.json"
    source = _EXAMPLES / "catalog.tool-reply-cache.json"
    trials = _EXAMPLES / "catalog.prompt-repair-replies.json"
    baseline = tmp_path / "baseline.json"
    proposals = tmp_path / "proposal.json"
    report = tmp_path / "repair.json"
    assert main(("tool-evaluate", *map(str, (training, source, baseline)))) == 0
    capsys.readouterr()
    assert (
        main((
            "prompt-propose",
            *map(str, (settings, training, baseline, source, proposals)),
        ))
        == 0
    )
    assert json.loads(capsys.readouterr().out)["proposed"] == 1
    inputs = tuple(
        map(str, (settings, training, baseline, source, holdout, trials, report))
    )
    assert main(("prompt-repair", *inputs)) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["selected"] == "repair-tool-sequence"
    assert main(("replay-prompt-repair", *inputs)) == 0
    assert json.loads(capsys.readouterr().out) == summary
