"""Exercise learned demonstrations through the CLI and tool episode pipeline."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pytest

from ldp.cli import main
from ldp.experiment import ReplayMismatch
from ldp.tooling import (
    FixtureTransport,
    MemoryFeedback,
    MemorySelection,
    MemoryStore,
    ModelErrorCode,
    ModelRequest,
    RetrievalLimits,
    ToolEpisode,
    ToolTranscript,
    run_tool_episode,
    verify_tool_episode,
)
from ldp.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name: str):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _fixture(*replies):
    return FixtureTransport.from_dict({
        "schema": "ldp.tool-fixture.v2",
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
    with pytest.raises(FormatError, match="not a supported LDP tool memory database"):
        store.learn(source, transcript, MemoryFeedback("label", 1.0))
    with pytest.raises(FormatError, match="not a supported LDP tool memory database"):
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
        assert result.err == ""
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
