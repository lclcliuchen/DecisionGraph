"""Exercise learned demonstrations through the CLI and tool episode pipeline."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pytest

from decisiongraph.cli import main
from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import document_hash
from decisiongraph.tooling import (
    FixtureTransport,
    MemoryEmbeddingTable,
    MemoryFeedback,
    MemorySelection,
    MemoryStore,
    ModelErrorCode,
    ModelRequest,
    RetrievalLimits,
    ToolEpisode,
    ToolTranscript,
    memory_input_fingerprint,
    run_tool_episode,
    verify_tool_episode,
)
from decisiongraph.tooling import memory_store as storage
from decisiongraph.tooling.evaluation import evaluate_tools
from decisiongraph.tooling.evaluation_data import (
    PromptSearchSettings,
    ToolCase,
    ToolReplyCache,
    ToolSuite,
)
from decisiongraph.tooling.memory_evaluation import (
    learn_frozen_prompt_training,
    learn_tool_evaluation,
)
from decisiongraph.tooling.prompt_search_checkpoint import (
    iter_tool_prompt_optimization,
    iter_tool_prompt_search,
)
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name: str):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _fixture(*replies):
    return FixtureTransport.from_dict({
        "schema": "decisiongraph.tool-fixture.v2",
        "steps": [{"reply": reply} for reply in replies],
    })


def _reply(text: str):
    return {"finish_reason": "stop", "message": {"role": "assistant", "content": text}}


def _call(name: str, call_id: str, **arguments):
    return {
        "finish_reason": "tool_calls",
        "message": {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        },
    }


def _catalog(name: str, message: str, *, operation: str = "multiply", price: int = 12):
    spec = _read("catalog.tool-episode.json")
    spec["id"] = name
    spec["messages"] = [
        {
            "role": "developer",
            "content": "Original catalog instruction for this request.",
        },
        {"role": "user", "content": message},
    ]
    spec["tools"][0]["entries"]["starter-kit"] = price
    spec["tools"][1]["operation"] = operation
    return ToolEpisode.from_dict(spec)


def _quote(
    episode: ToolEpisode, count: int, *, operation: str = "multiply", price: int = 12
):
    total = price * count if operation == "multiply" else price + count
    return run_tool_episode(
        episode,
        _fixture(
            _call("unit_price", "price", key="starter-kit"),
            _call("multiply", "total", left=price, right=count),
            _reply(f"The total is {total}."),
        ),
    )


def _seed_catalog(path: Path):
    lesson = ToolEpisode.from_dict(_read("catalog.tool-episode.json"))
    trace = run_tool_episode(
        lesson, FixtureTransport.from_dict(_read("catalog.tool-fixture.json"))
    )
    feedback = MemoryFeedback.from_dict(_read("catalog.tool-feedback.json"))
    store = MemoryStore(path)
    entry, added = store.learn(lesson, trace, feedback)
    assert added is True
    return store, lesson, trace, feedback, entry


def test_verified_feedback_is_atomic_and_idempotent(tmp_path):
    path = tmp_path / "memory.sqlite3"
    store, lesson, trace, feedback, entry = _seed_catalog(path)
    assert store.learn(lesson, trace, feedback) == (entry, False)
    assert [item.result.value for item in entry.demonstration.calls] == [12, 72]
    assert entry.demonstration.inputs == ("What is the total for six starter kits?",)
    assert "Use the declared catalog tools" not in json.dumps(
        entry.demonstration.to_dict()
    )
    assert "memory" not in trace.to_dict()

    heldout = ToolEpisode.from_dict(_read("catalog.heldout.tool-episode.json"))
    before = store.select(heldout)
    with pytest.raises(FormatError, match="reference answer differs"):
        store.learn(lesson, trace, MemoryFeedback("wrong", 1.0, "The total is 71."))
    with pytest.raises(FormatError, match="feedback ID already"):
        store.learn(lesson, trace, replace(feedback, reward=0.5))
    altered = replace(
        trace,
        attempts=(
            replace(trace.attempts[0], request_fingerprint="a" * 64),
            *trace.attempts[1:],
        ),
    )
    with pytest.raises(ReplayMismatch, match="request fingerprint differs"):
        store.learn(lesson, altered, feedback)
    shortened = replace(lesson, limits=replace(lesson.limits, model_turns=1))
    partial = run_tool_episode(
        shortened, _fixture(_call("unit_price", "first", key="starter-kit"))
    )
    with pytest.raises(FormatError, match="completed tool episode"):
        store.learn(shortened, partial, feedback)
    assert store.select(heldout) == before
    assert store.select(lesson).matches == ()

    entry, added = store.learn(lesson, trace, MemoryFeedback("independent", -1.0))
    assert added is True
    assert entry.quality == 0
    assert store.select(heldout).matches == ()
    reopened = MemoryStore(path)
    assert reopened.select(heldout) == store.select(heldout)
    with pytest.raises(ReplayMismatch, match="supplied store snapshot"):
        reopened.verify_selection(heldout, before)


def test_feedback_batch_is_atomic_and_idempotent_after_a_late_conflict(tmp_path):
    store, lesson, trace, feedback, _ = _seed_catalog(tmp_path / "memory.sqlite3")
    next_episode = _catalog("catalog-four", "What is the total for four starter kits?")
    next_trace = _quote(next_episode, 4)
    addition = next_episode, next_trace, MemoryFeedback("quoted-four", 1.0)
    conflict = lesson, trace, replace(feedback, reward=0.5)
    before = store._snapshot()

    with pytest.raises(FormatError, match="feedback ID already"):
        store.learn_many((addition, conflict))
    assert store._snapshot() == before
    added, repeated = store.learn_many((addition, addition))
    assert added == (repeated[0], True)
    assert repeated[1] is False
    assert len(repeated[0].ratings) == 1
    assert len(store._snapshot()[0]) == 2


def test_feedback_batch_validation_and_capacity_preserve_the_entire_store(
    tmp_path, monkeypatch
):
    fresh = MemoryStore(tmp_path / "fresh.sqlite3")
    assert fresh.learn_many(()) == ()
    assert not fresh.path.exists()
    store, base, first_trace, feedback, _ = _seed_catalog(tmp_path / "current.sqlite3")
    second = _catalog("catalog-four", "What is the total for four starter kits?")
    third = _catalog("catalog-ten", "What is the total for ten starter kits?")
    source = (
        (second, _quote(second, 4), MemoryFeedback("second", 1.0)),
        (third, _quote(third, 10), MemoryFeedback("third", 1.0)),
    )
    invalid = base, first_trace, replace(feedback, expected_final="Wrong total")
    with pytest.raises(FormatError, match="reference answer differs"):
        fresh.learn_many((*source, invalid))
    assert not fresh.path.exists()

    monkeypatch.setattr(storage, "_MAX_ENTRIES", 2)
    before = store._snapshot()
    with pytest.raises(FormatError, match="batch is limited to 2 records"):
        store.learn_many((*source, invalid))
    with pytest.raises(FormatError, match="store is limited to 2 demonstrations"):
        store.learn_many(source)
    assert store._snapshot() == before


class _CatalogWithExamples:
    def complete(self, request: ModelRequest):
        messages = request.to_dict()["messages"]
        if len(messages) == 2:
            return _reply("The quote needs a catalog demonstration.")
        assert [msg["role"] for msg in messages[:3]] == ["developer", "user", "user"]
        assert messages[2]["content"] == "What is the total for eight starter kits?"
        _, examples_json = messages[1]["content"].split("\n", 1)
        examples = json.loads(examples_json)["examples"]
        assert len(examples) == 2
        assert [example["answer"] for example in examples] == [
            "The total is 48.",
            "The total is 72.",
        ]
        assert all(
            example["historical_calls"][0]["historical_value"] == 12
            for example in examples
        )
        assert all("instruction" not in example for example in examples)
        if len(messages) == 3:
            return _call("unit_price", "heldout-price", key="starter-kit")
        if len(messages) == 5:
            price = json.loads(messages[-1]["content"])["value"]
            return _call("multiply", "heldout-total", left=price, right=8)
        total = json.loads(messages[-1]["content"])["value"]
        return _reply(f"The total is {total:.0f}.")


def test_ranked_examples_drive_heldout_requests_with_current_tool_data(tmp_path):
    store = MemoryStore(tmp_path / "rank.sqlite3")
    fourth = _catalog("four", "What is the total for four starter kits?")
    sixth = _catalog("six", "What is the total for six starter kits?")
    target = _catalog("eight", "What is the total for eight starter kits?", price=15)
    wrong_tool = _catalog(
        "add", "What is the total for eight starter kits?", operation="add"
    )
    irrelevant = _catalog("unrelated", "weather map forecast")
    low_quality = _catalog(
        "rated-negative", "What is the total for eight starter kits?"
    )
    for episode, count, rating, operation in (
        (sixth, 6, 0.5, "multiply"),
        (fourth, 4, 1.0, "multiply"),
        (wrong_tool, 8, 1.0, "add"),
        (irrelevant, 6, 1.0, "multiply"),
        (low_quality, 8, -1.0, "multiply"),
    ):
        store.learn(
            episode,
            _quote(episode, count, operation=operation),
            MemoryFeedback("initial", rating),
        )

    selected = store.select(target)
    assert [item.similarity for item in selected.matches] == [Fraction(7, 9)] * 2
    assert [item.score for item in selected.matches] == [
        Fraction(7, 9),
        Fraction(7, 12),
    ]
    assert store.select(target, RetrievalLimits(1)).matches == selected.matches[:1]
    assert store.select(target, RetrievalLimits(2, 1)).prompt_message() is None
    assert "developer" not in json.dumps(selected.to_dict())

    baseline = run_tool_episode(target, _CatalogWithExamples())
    assert (
        baseline.summary()["final_text"] == "The quote needs a catalog demonstration."
    )
    trace = run_tool_episode(target, _CatalogWithExamples(), memory=selected)
    assert trace.summary()["tool_calls"] == 2
    assert trace.summary()["final_text"] == "The total is 120."
    assert trace.attempts[0].tool_results[0].value == 15
    assert trace.attempts[1].tool_results[0].value == 15 * 8
    assert (
        trace.attempts[0].request_fingerprint
        != baseline.attempts[0].request_fingerprint
    )
    roundtrip = ToolTranscript.from_dict(json.loads(json.dumps(trace.to_dict())))
    verify_tool_episode(target, roundtrip)
    store.verify_selection(target, selected)


def _verified_training_report():
    episodes = [
        _catalog(name, f"What is the total for {units} starter kits?")
        for name, units in (("four", "four"), ("six", "six"), ("nine", "nine"))
    ]
    fixtures = ToolReplyCache.capture(
        (episode, _quote(episode, count))
        for episode, count in zip(episodes, (4, 6, 9), strict=True)
    )
    suite = ToolSuite(
        "catalog-training",
        tuple(
            ToolCase(episode, answer, ("unit_price", "multiply"))
            for episode, answer in zip(
                episodes,
                ("The total is 48.", "The total is 72.", "Wrong total."),
                strict=True,
            )
        ),
    )
    return suite, fixtures, evaluate_tools(suite, fixtures)


def test_verified_training_cases_learn_once_across_exact_or_extended_cache(tmp_path):
    suite, fixtures, report = _verified_training_report()
    store = MemoryStore(tmp_path / "evaluation.sqlite3")
    learned = learn_tool_evaluation(store, suite, fixtures, report.to_dict())
    assert [row.case_id for row in learned.learned] == ["four", "six"]
    assert learned.to_dict()["added"] == 2
    assert learned.to_dict()["evaluated_cases"] == 3
    assert learned.report_fingerprint == document_hash(report.to_dict())
    target = _catalog(
        "heldout-eight", "What is the total for eight starter kits?", price=15
    )
    selection = store.select(target)
    assert {match.entry.demonstration.answer for match in selection.matches} == {
        "The total is 48.",
        "The total is 72.",
    }
    assert store.select(suite.cases[0].episode).matches
    before = store._snapshot()
    replayed = learn_tool_evaluation(store, suite, fixtures, report.to_dict())
    assert replayed.report_fingerprint == learned.report_fingerprint
    assert replayed.to_dict()["added"] == 0

    spare = _catalog("spare", "Check an unrelated quote.")
    extended = ToolReplyCache.merge((
        fixtures,
        ToolReplyCache.capture(((spare, _quote(spare, 2)),)),
    ))
    report = evaluate_tools(suite, extended)
    repeated = learn_tool_evaluation(store, suite, extended, report.to_dict())
    assert repeated.to_dict()["added"] == 0
    assert repeated.report_fingerprint != learned.report_fingerprint
    assert [row.feedback_id for row in repeated.learned] == [
        row.feedback_id for row in learned.learned
    ]
    assert store._snapshot() == before


def test_memory_learning_rejects_unverified_outcomes_and_skips_nonmatches(tmp_path):
    suite, fixtures, report = _verified_training_report()
    store = MemoryStore(tmp_path / "rejected.sqlite3")
    altered = report.to_dict()
    altered["cases"][-1]["matched"] = True
    with pytest.raises(ReplayMismatch, match="score differs"):
        learn_tool_evaluation(store, suite, fixtures, altered)
    assert not store.path.exists()
    misses = replace(suite, cases=(suite.cases[-1],))
    receipt = learn_tool_evaluation(
        store, misses, fixtures, evaluate_tools(misses, fixtures).to_dict()
    )
    assert receipt.learned == ()
    assert receipt.case_count == 1
    assert not store.path.exists()


def test_memory_learning_cli_verifies_report_and_protects_source_files(
    tmp_path, capsys
):
    suite, fixtures, report = _verified_training_report()
    sources = [tmp_path / f"{name}.json" for name in ("suite", "fixtures", "report")]
    for path, item in zip(sources, (suite, fixtures, report), strict=True):
        path.write_text(json.dumps(item.to_dict()), encoding="utf-8")
    inputs = list(map(str, sources))
    database = str(tmp_path / "memory.sqlite3")
    args = ["memory-learn-evaluation", database, *inputs]
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["added"] == first["matched_cases"] == 2
    assert main(args) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["added"] == 0
    assert first["evaluation_sha256"] == second["evaluation_sha256"]

    saved_report = sources[-1].read_bytes()
    assert main([args[0], str(sources[-1]), *inputs]) == 1
    assert "would overwrite input" in capsys.readouterr().err
    assert sources[-1].read_bytes() == saved_report
    invalid = report.to_dict()
    invalid["metrics"]["matches"] = 3
    sources[-1].write_text(json.dumps(invalid), encoding="utf-8")
    memory = MemoryStore(database)
    snapshot = memory._snapshot()
    assert main(args) == 1
    assert "metrics differ" in capsys.readouterr().err
    assert memory._snapshot() == snapshot


def _prompt_training_inputs():
    return (
        PromptSearchSettings.from_dict(_read("catalog.prompt-search.json")),
        ToolSuite.from_dict(_read("catalog.training.tool-suite.json")),
        ToolSuite.from_dict(_read("catalog.holdout.tool-suite.json")),
        ToolReplyCache.from_dict(_read("catalog.tool-reply-cache.json")),
    )


def test_learn_frozen_prompt_projects_current_instruction_without_reading_holdout(
    tmp_path, monkeypatch
):
    inputs = _prompt_training_inputs()
    settings, training, holdout, _ = inputs
    *_, frozen = iter_tool_prompt_search(*inputs, max_new_cases=6)
    [incomplete] = iter_tool_prompt_search(*inputs, max_new_cases=1)
    holdout_ids = {case.episode.id for case in holdout.cases}
    original_play = ToolReplyCache.play

    def training_play(self, episode):
        assert episode.id not in holdout_ids
        return original_play(self, episode)

    monkeypatch.setattr(ToolReplyCache, "play", training_play)
    store = MemoryStore(tmp_path / "frozen.sqlite3")
    with pytest.raises(FormatError, match="no frozen training choice"):
        learn_frozen_prompt_training(store, *inputs, incomplete)
    assert not store.path.exists()
    receipt = learn_frozen_prompt_training(store, *inputs, frozen)
    assert receipt.to_dict()["added"] == 2
    assert receipt.case_count == len(training.cases)
    assert [row.case_id for row in receipt.learned] == [
        case.episode.id for case in training.cases
    ]
    winner = next(
        prompt for prompt in settings.candidates if prompt.id == frozen.selected_id
    )
    entries, _ = store._snapshot()
    assert {entry.demonstration.episode_fingerprint for entry in entries} == {
        winner.apply(case.episode).fingerprint for case in training.cases
    }
    assert {entry.demonstration.answer for entry in entries} == {
        case.expected_final for case in training.cases
    }
    assert learn_frozen_prompt_training(store, *inputs, frozen).to_dict()["added"] == 0


def test_learn_frozen_prompt_honors_graph_choice_and_leaves_no_empty_database(tmp_path):
    inputs = _prompt_training_inputs()
    objective = DecisionGraph.from_dict(_read("catalog.prompt-utility.graph.json"))
    *_, frozen = iter_tool_prompt_optimization(objective, *inputs, max_new_cases=6)
    assert frozen.selected_id == "baseline"
    store = MemoryStore(tmp_path / "graph.sqlite3")
    with pytest.raises(ReplayMismatch, match="input bindings"):
        learn_frozen_prompt_training(store, *inputs, frozen)
    receipt = learn_frozen_prompt_training(store, *inputs, frozen, objective=objective)
    assert receipt.learned == ()
    assert not store.path.exists()


def test_memory_training_cli_learns_after_the_prompt_choice_is_saved(tmp_path, capsys):
    paths = [
        str(_EXAMPLES / name)
        for name in (
            "catalog.prompt-search.json",
            "catalog.training.tool-suite.json",
            "catalog.holdout.tool-suite.json",
            "catalog.tool-reply-cache.json",
        )
    ]
    checkpoint = str(tmp_path / "training.checkpoint.json")
    database = tmp_path / "learned.sqlite3"
    stage = ["prompt-search-stage", *paths, checkpoint, "--max-new-cases"]
    learn = ["memory-learn-prompt-training", str(database), *paths, checkpoint]
    assert main([*stage, "1"]) == 0
    assert main(learn) == 1
    assert "no frozen training choice" in capsys.readouterr().err
    assert not database.exists()
    assert main([*stage, "5", "--resume"]) == 0
    frozen = json.loads(capsys.readouterr().out)
    assert frozen["selected"] == "use-catalog"
    assert frozen["completed_holdout_cases"] == 0
    assert main(learn) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["added"] == 2
    assert {case["case"] for case in receipt["cases"]} == {
        "catalog-four",
        "catalog-twelve",
    }


def test_selection_skips_oversize_examples_and_normalizes_unicode(tmp_path):
    store = MemoryStore(tmp_path / "utf8.sqlite3")
    short = _catalog("short", "ＣＡＦÉ 价格")
    long = _catalog("long", "cafe\u0301 价格 " * 400)
    target = _catalog("request", "Café 价格")
    store.learn(short, _quote(short, 6), MemoryFeedback("label", 0.5))
    store.learn(long, _quote(long, 4), MemoryFeedback("label", 1.0))
    full = store.select(target, RetrievalLimits(max_bytes=16_384))
    assert [item.similarity for item in full.matches] == [1, 1]
    assert full.matches[0].entry.demonstration.inputs == (long.messages[1].content,)
    short_content = replace(full, matches=full.matches[1:]).prompt_message()["content"]
    capped = store.select(
        target, RetrievalLimits(max_bytes=len(short_content.encode("utf-8")))
    )
    assert capped.matches == full.matches[1:]
    assert capped.prompt_message()["content"] == short_content
    assert MemorySelection.from_dict(capped.to_dict()) == capped


def test_trace_replay_binds_selection_and_request_bytes(tmp_path):
    store, lesson, lesson_trace, _, _ = _seed_catalog(tmp_path / "replay.sqlite3")
    target = ToolEpisode.from_dict(_read("catalog.heldout.tool-episode.json"))
    selected = store.select(target)
    fixture_doc = _read("catalog.heldout.tool-fixture.json")
    omitted = run_tool_episode(target, FixtureTransport.from_dict(fixture_doc))
    assert omitted.attempts[0].error is ModelErrorCode.FIXTURE_REQUEST
    trace = run_tool_episode(
        target, FixtureTransport.from_dict(fixture_doc), memory=selected
    )
    assert trace.summary()["final_text"] == "The total is 96."
    assert trace.summary()["memory_matches"] == 1
    assert trace.summary()["tool_calls"] == 2

    with pytest.raises(FormatError, match="episode identity differs"):
        run_tool_episode(
            lesson, FixtureTransport.from_dict(fixture_doc), memory=selected
        )

    document = json.loads(json.dumps(trace.to_dict()))
    memory = document["memory"]
    memory["matches"][0]["entry"]["demonstration"]["answer"] = "The total is 80."
    with pytest.raises(FormatError, match="selection checksum differs"):
        ToolTranscript.from_dict(document)
    memory.pop("sha256")
    memory["sha256"] = sha256(
        json.dumps(memory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(ReplayMismatch, match="request fingerprint differs"):
        verify_tool_episode(target, ToolTranscript.from_dict(document))

    store.learn(lesson, lesson_trace, MemoryFeedback("reconsidered", -1.0))
    assert store.select(target).matches == ()
    verify_tool_episode(target, ToolTranscript.from_dict(trace.to_dict()))
    with pytest.raises(ReplayMismatch, match="store snapshot"):
        store.verify_selection(target, selected)


def test_concurrent_writers_and_ingestion_order_keep_one_snapshot(tmp_path):
    lesson = _catalog("lesson", "What is the total for six starter kits?")
    second = _catalog("second", "What is the total for four starter kits?")
    target = _catalog("target", "What is the total for eight starter kits?")
    lesson_trace = _quote(lesson, 6)
    second_trace = _quote(second, 4)
    items = (
        (lesson, lesson_trace, MemoryFeedback("later", 0.25)),
        (lesson, lesson_trace, MemoryFeedback("earlier", 0.75)),
    )
    path = tmp_path / "concurrent #1?.sqlite3"
    ready = Barrier(2)

    def learn(data):
        ready.wait(timeout=5)
        return MemoryStore(path).learn(*data)[1]

    with ThreadPoolExecutor(max_workers=2) as callers:
        assert list(callers.map(learn, items)) == [True, True]
    store = MemoryStore(path)
    store.learn(second, second_trace, MemoryFeedback("rating", 1.0))
    alternate = MemoryStore(tmp_path / "alternate.sqlite3")
    alternate.learn(second, second_trace, MemoryFeedback("rating", 1.0))
    for item in reversed(items):
        alternate.learn(*item)
    assert store.select(target) == alternate.select(target)
    source = store.select(target).matches[1].entry
    assert [rating.id for rating in source.ratings] == ["earlier", "later"]
    assert source.quality == Fraction(1, 2)


def test_memory_ignores_failed_calls_and_preserves_unrelated_database(tmp_path):
    source = _catalog("source", "What is the price for a starter kit?")
    transcript = run_tool_episode(
        source,
        _fixture(
            _call("unit_price", "missing", key="wrong"),
            _call("unit_price", "exists", key="starter-kit"),
            _reply("The price is 12."),
        ),
    )
    assert transcript.summary()["tool_errors"] == 1
    entry, _ = MemoryStore(tmp_path / "lesson.sqlite3").learn(
        source, transcript, MemoryFeedback("label", 1.0)
    )
    assert [step.call.id for step in entry.demonstration.calls] == ["exists"]

    other = tmp_path / "other.sqlite3"
    with closing(sqlite3.connect(other)) as connection, connection:
        connection.execute("CREATE TABLE existing (value INTEGER)")
        connection.execute("INSERT INTO existing VALUES (4)")
    original = other.read_bytes()
    store = MemoryStore(other)
    with pytest.raises(FormatError, match="not a supported DecisionGraph tool memory database"):
        store.learn(source, transcript, MemoryFeedback("label", 1.0))
    with pytest.raises(FormatError, match="not a supported DecisionGraph tool memory database"):
        store.select(source)
    assert other.read_bytes() == original


def test_memory_cli_learns_searches_runs_and_replays(tmp_path, capsys):
    episode = str(_EXAMPLES / "catalog.tool-episode.json")
    heldout = str(_EXAMPLES / "catalog.heldout.tool-episode.json")
    feedback = str(_EXAMPLES / "catalog.tool-feedback.json")
    fixture = str(_EXAMPLES / "catalog.tool-fixture.json")
    heldout_fixture = str(_EXAMPLES / "catalog.heldout.tool-fixture.json")
    database = str(tmp_path / "cli.sqlite3")
    source_trace = str(tmp_path / "lesson.json")
    heldout_trace = str(tmp_path / "test.json")

    def command(*args):
        assert main(args) == 0
        result = capsys.readouterr()
        assert not result.err
        return json.loads(result.out)

    assert (
        command("tool-run", episode, source_trace, "--fixture", fixture)["final_text"]
        == "The total is 72."
    )
    assert (
        command("memory-learn", database, episode, source_trace, feedback)["added"]
        is True
    )
    assert (
        command("memory-learn", database, episode, source_trace, feedback)["added"]
        is False
    )
    selection = command("memory-search", database, heldout)
    result = command(
        "tool-run",
        heldout,
        heldout_trace,
        "--memory",
        database,
        "--fixture",
        heldout_fixture,
    )
    assert (result["memory_sha256"], result["final_text"], result["tool_calls"]) == (
        selection["sha256"],
        "The total is 96.",
        2,
    )
    assert (
        command("replay-tools", heldout, heldout_trace, "--memory", database)[
            "verified"
        ]
        == 1
    )
    assert command("replay-tools", episode, source_trace)["verified"] == 1
    assert (
        main((
            "tool-run",
            heldout,
            database,
            "--memory",
            database,
            "--fixture",
            heldout_fixture,
        ))
        == 1
    )
    assert "overwrite input" in capsys.readouterr().err
    assert command("memory-search", database, heldout) == selection


def _embedding_rows(*items):
    return {
        "schema": "decisiongraph.tool-memory-embeddings.v1",
        "model": "catalog-intents-test-v1",
        "dimensions": 2,
        "vectors": [
            {
                "input_sha256": memory_input_fingerprint(
                    message.content
                    for message in episode.messages
                    if message.role == "user"
                ),
                "vector": vector,
            }
            for episode, vector in items
        ],
    }


class _ParaphraseQuote:
    def complete(self, request):
        messages = request.to_dict()["messages"]
        _, examples = messages[1]["content"].split("\n", 1)
        (historical,) = json.loads(examples)["examples"]
        if historical["answer"] != "The total is 72.":
            return _reply("No usable catalog example.")
        if len(messages) == 3:
            return _call("unit_price", "current-price", key="starter-kit")
        value = json.loads(messages[-1]["content"])["value"]
        if len(messages) == 5:
            return _call("multiply", "current-total", left=value, right=8)
        return _reply(f"The total is {value:.0f}.")


def test_offline_semantic_paraphrase_retrieves_verified_usable_memory(tmp_path):
    store, source, _, _, _ = _seed_catalog(tmp_path / "semantic.sqlite3")
    distractor = _catalog(
        "distractor", "Calculate onboarding bundle expenditure tax adjustment."
    )
    store.learn(distractor, _quote(distractor, 4), MemoryFeedback("rating", 1.0))
    target = _catalog(
        "target", "Calculate onboarding bundle expenditure: eight units.", price=15
    )
    table = MemoryEmbeddingTable.from_dict(
        _embedding_rows((source, [20, 0]), (distractor, [1, 20]), (target, [10, 0]))
    )
    original = store.path.read_bytes()
    lexical = store.select(target, RetrievalLimits(1))
    semantic = store.select(target, RetrievalLimits(1), embeddings=table)
    assert lexical.to_dict()["schema"] == "decisiongraph.tool-memory-selection.v2"
    assert semantic.to_dict()["schema"] == "decisiongraph.tool-memory-selection.v3"
    assert (
        lexical.matches[0].entry.demonstration.episode_fingerprint
        == distractor.fingerprint
    )
    assert (
        semantic.matches[0].entry.demonstration.episode_fingerprint
        == source.fingerprint
    )
    assert semantic.matches[0].similarity == 1
    assert semantic.embeddings.table_fingerprint == table.fingerprint
    assert semantic.embeddings.query.components == (10, 0)
    assert store.path.read_bytes() == original
    assert (
        run_tool_episode(target, _ParaphraseQuote(), memory=lexical).summary()[
            "final_text"
        ]
        == "No usable catalog example."
    )
    trace = run_tool_episode(target, _ParaphraseQuote(), memory=semantic)
    assert trace.summary()["final_text"] == "The total is 120."
    assert [attempt.tool_results[0].value for attempt in trace.attempts[:2]] == [
        15,
        120,
    ]
    portable = ToolTranscript.from_dict(trace.to_dict())
    verify_tool_episode(target, portable)
    store.verify_selection(target, semantic, embeddings=table)
    with pytest.raises(FormatError, match="requires its original embedding table"):
        store.verify_selection(target, semantic)

    changed = table.to_dict()
    changed["model"] = "different-encoder"
    with pytest.raises(ReplayMismatch, match="embedding table identity differs"):
        store.verify_selection(
            target, semantic, embeddings=MemoryEmbeddingTable.from_dict(changed)
        )


def test_semantic_ranking_deduplicates_and_keeps_exact_cosine(tmp_path):
    store = MemoryStore(tmp_path / "tied.sqlite3")
    a = _catalog("original", "item quote")
    duplicate = _catalog("duplicate", "item quote")
    b = _catalog("second", "purchase subtotal")
    c = _catalog("third", "shopping estimate")
    negative = _catalog("negative", "negative angle")
    omitted = _catalog("omitted", "no vector")
    incompatible = _catalog("different-operation", "wrong operation", operation="add")
    target = _catalog("target", "buying budget")
    ratings = (
        (a, 0.75),
        (duplicate, 1.0),
        (b, 1.0),
        (c, 0.5),
        (negative, 1.0),
        (omitted, 1.0),
        (incompatible, 1.0),
        (target, 1.0),
    )
    for episode, quality in reversed(ratings):
        operation = episode.tools[1].operation.value
        store.learn(
            episode,
            _quote(episode, 6, operation=operation),
            MemoryFeedback("rating", quality),
        )
    doc = _embedding_rows(
        (a, [32_766, 2]),
        (b, [32_766, 2]),
        (c, [32_766, 2]),
        (negative, [-32_766, -2]),
        (incompatible, [32_767, 1]),
        (target, [32_767, 1]),
    )
    table = MemoryEmbeddingTable.from_dict(doc)
    selected = store.select(target, embeddings=table)
    actual = [match.entry for match in selected.matches]
    assert {entry.demonstration.episode_fingerprint for entry in actual} == {
        duplicate.fingerprint,
        b.fingerprint,
        c.fingerprint,
    }
    assert actual[:2] == sorted(actual[:2], key=lambda item: item.demonstration.id)
    assert actual[-1].quality == Fraction(1, 2)
    expected = Fraction((32_767 * 32_766 + 2) ** 2, (32_767**2 + 1) * (32_766**2 + 4))
    assert expected.denominator > 1_000_000
    assert [item.similarity for item in selected.matches] == [expected] * 3
    doc["vectors"].reverse()
    assert MemoryEmbeddingTable.from_dict(doc) == table
    assert (
        store.select(target, embeddings=MemoryEmbeddingTable.from_dict(doc)) == selected
    )
    assert MemorySelection.from_dict(selected.to_dict()) == selected
    empty = store.select(target, RetrievalLimits(max_bytes=1), embeddings=table)
    assert empty.matches == ()
    assert empty.embeddings.to_dict()["vectors"] == []
    empty.validate_for(target)


def test_semantic_evidence_checks_vectors_input_binding_and_scores(tmp_path):
    store, lesson, _, _, _ = _seed_catalog(tmp_path / "portable.sqlite3")
    target = ToolEpisode.from_dict(_read("catalog.heldout.tool-episode.json"))
    table = MemoryEmbeddingTable.from_dict(
        _embedding_rows((lesson, [5, 0]), (target, [3, 0]))
    )
    selection = store.select(target, embeddings=table)
    trace = run_tool_episode(
        target,
        FixtureTransport.from_dict(_read("catalog.heldout.tool-fixture.json")),
        memory=selection,
    )
    recorded = trace.to_dict()

    altered = deepcopy(recorded)
    memory = altered["memory"]
    row = memory["embeddings"]["vectors"][0]
    row["vector"] = [5, 4]
    with pytest.raises(FormatError, match="vector checksum differs"):
        ToolTranscript.from_dict(altered)

    del row["sha256"]
    row["sha256"] = document_hash(row)
    del memory["sha256"]
    memory["sha256"] = document_hash(memory)
    with pytest.raises(ReplayMismatch, match="match the episode and scores"):
        verify_tool_episode(target, ToolTranscript.from_dict(altered))

    modified = deepcopy(recorded)
    memory = modified["memory"]
    query = memory["embeddings"]["query"]
    query["input_sha256"] = "a" * 64
    del query["sha256"]
    query["sha256"] = document_hash(query)
    del memory["sha256"]
    memory["sha256"] = document_hash(memory)
    with pytest.raises(
        ReplayMismatch, match="does not match the episode user messages"
    ):
        verify_tool_episode(target, ToolTranscript.from_dict(modified))


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        ([0, 0], "nonzero norm"),
        ([1], "match encoder dimensions"),
        ([True, 2], "memory vector component"),
        ([32_768, 2], "memory vector component"),
        ([1.5, 2], "memory vector component"),
    ],
)
def test_fixed_embedding_vectors_validate_shape_and_values(vector, message):
    episode = _catalog("episode", "a request")
    with pytest.raises(FormatError, match=message):
        MemoryEmbeddingTable.from_dict(_embedding_rows((episode, vector)))


def test_embedding_table_rejects_duplicate_keys_and_missing_query(tmp_path):
    store, lesson, _, _, _ = _seed_catalog(tmp_path / "missing.sqlite3")
    target = ToolEpisode.from_dict(_read("catalog.heldout.tool-episode.json"))
    document = _embedding_rows((lesson, [1, 0]))
    with pytest.raises(FormatError, match="has no vector"):
        store.select(target, embeddings=MemoryEmbeddingTable.from_dict(document))
    document["vectors"] *= 2
    with pytest.raises(FormatError, match="must be unique"):
        MemoryEmbeddingTable.from_dict(document)


def test_embedding_input_hash_binds_exact_ordered_message_boundaries():
    assert memory_input_fingerprint(["ab", "c"]) != memory_input_fingerprint([
        "a",
        "bc",
    ])
    assert memory_input_fingerprint(["c", "ab"]) != memory_input_fingerprint([
        "ab",
        "c",
    ])
    assert memory_input_fingerprint(["ＣＡＦÉ"]) != memory_input_fingerprint([
        "cafe\u0301"
    ])
    with pytest.raises(FormatError, match="array of user messages"):
        memory_input_fingerprint("a request")


def test_semantic_cli_preserves_inputs_and_replays_portably(tmp_path, capsys):
    store, _, _, _, _ = _seed_catalog(tmp_path / "semantic-cli.sqlite3")
    embeddings = _EXAMPLES / "catalog.memory-embeddings.json"
    episode = _EXAMPLES / "catalog.heldout.tool-episode.json"
    fixture = _EXAMPLES / "catalog.heldout.tool-fixture.json"
    trace = tmp_path / "semantic.trace.json"
    table_flag = ("--memory-embeddings", str(embeddings))
    store_flag = ("--memory", str(store.path))
    arguments = (
        "tool-run",
        str(episode),
        str(trace),
        *store_flag,
        "--fixture",
        str(fixture),
        *table_flag,
    )
    assert main(("memory-search", str(store.path), str(episode), *table_flag)) == 0
    saved_selection = json.loads(capsys.readouterr().out)
    assert main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["final_text"] == "The total is 96."
    assert json.loads(trace.read_text())["memory"] == saved_selection
    assert main(("replay-tools", str(episode), str(trace))) == 0
    assert (
        main(("replay-tools", str(episode), str(trace), *store_flag, *table_flag)) == 0
    )
    capsys.readouterr()
    assert main(("replay-tools", str(episode), str(trace), *store_flag)) == 1
    assert "requires its original embedding table" in capsys.readouterr().err
    assert (
        main((
            "tool-run",
            str(episode),
            str(trace),
            "--base-url",
            "https://example.invalid",
            *store_flag,
            *table_flag,
        ))
        == 1
    )
    assert "require --fixture" in capsys.readouterr().err
    assert main(("tool-run", str(episode), str(embeddings), *arguments[3:])) == 1
    assert "overwrite input" in capsys.readouterr().err
