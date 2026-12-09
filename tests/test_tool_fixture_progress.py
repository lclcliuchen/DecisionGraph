"""Conformance scenarios for interrupted fixture-only tool episodes."""

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from decisiongraph import FormatError, ReplayMismatch
from decisiongraph.tooling import (
    MemoryFeedback,
    MemoryStore,
    ModelErrorCode,
    StopReason,
    ToolEpisode,
    ToolFixture,
    ToolFixtureProgress,
    iter_tool_fixture,
    run_tool_episode,
    verify_tool_episode,
    verify_tool_fixture_progress,
)

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_QUOTE_DIGESTS = (
    "8c3c75706b630560544fbbb2c62118c7d7375d1669e8894951f086a3fcc3b88c",
    "42f7917e32e318b0124d9b6f838c58491d44c8a74184a2f59ff5e1d288a9ff33",
    "4081eb7be42e9d546a74e25814e0a5cf413d8ee990e661b42772047b83102cbd",
)


def _example(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _fixture(*steps):
    return ToolFixture.from_dict({
        "schema": "decisiongraph.tool-fixture.v2",
        "steps": list(steps),
    })


def _call(name, identifier, **arguments):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _batch(*calls):
    return {
        "reply": {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": list(calls),
            },
        },
    }


def _finish(text="Quote complete.", finish_reason="stop", **fields):
    return {
        "reply": {
            "finish_reason": finish_reason,
            "message": {"role": "assistant", "content": text, **fields},
        }
    }


def _episode(**limits):
    raw = _example("catalog.tool-episode.json")
    raw["limits"].update(limits)
    return ToolEpisode.from_dict(raw)


def _from_saved(progress):
    return ToolFixtureProgress.from_dict(json.loads(json.dumps(progress.to_dict())))


@pytest.mark.parametrize("cut", [0, 1, 2, 3])
def test_quote_checkpoint_at_every_boundary_proves_canonical_frozen_prefix(cut):
    episode = _episode()
    fixture = ToolFixture.from_dict(_example("catalog.tool-fixture.json"))
    stream = iter_tool_fixture(episode, fixture, max_new_attempts=cut)
    saved = list(stream)
    prefix = saved[-1]
    assert len(prefix.attempts) == cut
    assert prefix.complete is (cut == 3)
    assert [len(entry.attempts) for entry in saved] == (list(range(1, cut + 1)) or [0])
    assert (
        tuple(attempt.request_fingerprint for attempt in prefix.attempts)
        == _QUOTE_DIGESTS[:cut]
    )
    with pytest.raises(FrozenInstanceError):
        prefix.stop_reason = StopReason.COMPLETED

    original_bytes = json.dumps(prefix.to_dict(), sort_keys=True)
    restored = _from_saved(prefix)
    verify_tool_fixture_progress(episode, fixture, restored)
    resumed = list(iter_tool_fixture(episode, fixture, resume=restored))
    assert [len(entry.attempts) for entry in resumed] == (
        list(range(cut + 1, 4)) or [3]
    )
    assert json.dumps(prefix.to_dict(), sort_keys=True) == original_bytes
    terminal = resumed[-1].transcript()
    assert terminal.stop_reason is StopReason.COMPLETED
    assert terminal.summary()["final_text"] == "The total is 72."
    assert [attempt.tool_results[0].value for attempt in terminal.attempts[:-1]] == [
        12,
        72,
    ]
    assert (
        terminal.to_dict() == run_tool_episode(episode, fixture.transport()).to_dict()
    )
    verify_tool_episode(episode, terminal)
    if cut != 3:
        with pytest.raises(FormatError, match="incomplete"):
            prefix.transcript()


def test_cancelled_iterator_and_retries_keep_history_isolated():
    episode = _episode(model_turns=6, model_retries=2)
    fixture = _fixture(
        {"error": "http_error"},
        _batch(_call("unit_price", "price", key="starter-kit")),
        {"error": "transport_error"},
        _batch(_call("multiply", "total", left=12, right=6)),
        _finish("The total is 72."),
    )
    first_client = iter_tool_fixture(episode, fixture)
    failed = next(first_client)
    saved = next(first_client)
    first_client.close()
    with pytest.raises(StopIteration):
        next(first_client)
    assert failed.attempts[0].error is ModelErrorCode.HTTP
    assert failed.attempts[0].tool_results == ()
    assert (
        failed.attempts[0].request_fingerprint == saved.attempts[1].request_fingerprint
    )

    isolated_client = iter_tool_fixture(episode, fixture)
    assert next(isolated_client) == failed
    restarted = iter_tool_fixture(episode, fixture, resume=_from_saved(saved))
    retried = next(restarted)
    after_total = next(restarted)
    assert retried.attempts[-1].error is ModelErrorCode.TRANSPORT
    assert (
        retried.attempts[-1].request_fingerprint
        == after_total.attempts[-1].request_fingerprint
    )
    assert (
        retried.attempts[-1].request_fingerprint
        != saved.attempts[-1].request_fingerprint
    )
    assert after_total.attempts[-1].tool_results[0].value == 72
    assert next(isolated_client) == saved
    assert list(isolated_client)[-1].transcript() == next(restarted).transcript()


@pytest.mark.parametrize(
    ("limits", "stop", "attempt_lengths", "result_counts", "error_counts"),
    [
        ({"tool_calls": 0}, StopReason.TOOL_CALLS, [1], [0], [0]),
        ({"tool_calls": 1}, StopReason.TOOL_CALLS, [1], [0], [0]),
        ({"tool_calls": 2}, StopReason.TOOL_CALLS, [1], [0], [0]),
        ({"tool_errors": 1}, StopReason.TOOL_ERRORS, [1], [2], [1]),
        ({"tool_errors": 2}, StopReason.COMPLETED, [1, 2], [3, 0], [1, 0]),
        ({"tool_calls": 3, "tool_errors": 1}, StopReason.TOOL_ERRORS, [1], [2], [1]),
        ({"model_turns": 1, "tool_errors": 2}, StopReason.MODEL_TURNS, [1], [3], [1]),
        ({"model_turns": 1, "tool_errors": 1}, StopReason.TOOL_ERRORS, [1], [2], [1]),
    ],
    ids=[
        "no-calls",
        "one-call",
        "undersized-batch",
        "partial-error",
        "tolerated-error",
        "call-exhaustion-after-error",
        "turn-budget",
        "error-precedes-turn",
    ],
)
def test_batch_ceiling_and_partial_execution_are_stable_at_terminal_restore(
    limits,
    stop,
    attempt_lengths,
    result_counts,
    error_counts,
):
    episode = _episode(**limits)
    fixture = _fixture(
        _batch(
            _call("unit_price", "price", key="starter-kit"),
            _call("unit_price", "missing", key="unavailable"),
            _call("multiply", "later", left=12, right=6),
        ),
        _finish(),
    )
    snapshots = list(iter_tool_fixture(episode, fixture))
    assert [len(item.attempts) for item in snapshots] == attempt_lengths
    attempts = snapshots[-1].attempts
    assert snapshots[-1].stop_reason is stop
    assert [len(attempt.tool_results) for attempt in attempts] == result_counts
    assert [
        sum(result.error is not None for result in attempt.tool_results)
        for attempt in attempts
    ] == error_counts
    observed = [result.call_id for result in attempts[0].tool_results]
    assert observed == ["price", "missing", "later"][: result_counts[0]]
    terminal = _from_saved(snapshots[-1])
    assert list(iter_tool_fixture(episode, fixture, resume=terminal)) == [terminal]
    verify_tool_episode(episode, terminal.transcript())


@pytest.mark.parametrize(
    ("step", "stop"),
    [
        (_finish(), StopReason.COMPLETED),
        (_finish("Refused.", refusal="unsupported request"), StopReason.REFUSED),
        (_finish(finish_reason="length"), StopReason.LENGTH),
        (_finish(finish_reason="content_filter"), StopReason.FILTERED),
        ({"error": "invalid_response"}, StopReason.MODEL_ERRORS),
    ],
)
def test_terminal_attempt_precedes_last_turn_budget(step, stop):
    episode = _episode(model_turns=1)
    fixture = _fixture(step)
    progress = next(iter_tool_fixture(episode, fixture))
    assert len(progress.attempts) == 1
    assert progress.stop_reason is stop
    verify_tool_fixture_progress(episode, fixture, _from_saved(progress))


def test_modified_or_truncated_tape_cannot_yield_a_new_checkpoint():
    episode = _episode(model_retries=1)
    original_tape = _example("catalog.tool-fixture.json")
    original_steps = original_tape["steps"]
    original = ToolFixture.from_dict(original_tape)
    prefix = next(iter_tool_fixture(episode, original))
    modified = _fixture(*original_steps[:2], _finish(text="Different final answer."))
    with pytest.raises(ReplayMismatch, match="different episode, fixture, or memory"):
        next(iter_tool_fixture(episode, modified, resume=prefix))
    with pytest.raises(ReplayMismatch, match="different episode, fixture, or memory"):
        next(iter_tool_fixture(_episode(model_retries=2), original, resume=prefix))

    exhausted = _fixture(original_steps[0])
    mismatch = _fixture(
        original_steps[0], {**original_steps[1], "request_sha256": "0" * 64}
    )
    explicit_error = _fixture(original_steps[0], {"error": "fixture_exhausted"})
    for fixture, error in (
        (exhausted, "fixture_exhausted"),
        (mismatch, "fixture_request_mismatch"),
        (explicit_error, "fixture_exhausted"),
    ):
        partial = next(iter_tool_fixture(episode, fixture))
        assert partial.attempts == prefix.attempts
        with pytest.raises(ReplayMismatch, match=rf"attempt 2: {error}"):
            next(iter_tool_fixture(episode, fixture, resume=partial))
        assert not partial.complete
        assert len(partial.attempts) == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("request", "attempt 1 differs"),
        ("reply", "attempt 1 differs"),
        ("result", "attempt 1 differs"),
        ("premature-stop", "stopping point differs"),
        ("missing-stop", "stopping point differs"),
        ("extra-attempt", "attempt 4 differs"),
    ],
)
def test_changed_checkpoint_is_rejected_before_resume(change, message):
    episode = _episode()
    fixture = ToolFixture.from_dict(_example("catalog.tool-fixture.json"))
    prefix, _, terminal = list(iter_tool_fixture(episode, fixture))
    raw = (
        terminal if change in {"missing-stop", "extra-attempt"} else prefix
    ).to_dict()
    match change:
        case "request":
            raw["attempts"][0]["request_sha256"] = "0" * 64
        case "reply":
            raw["attempts"][0]["reply"]["message"]["content"] = (
                "Changed assistant text."
            )
        case "result":
            raw["attempts"][0]["tool_results"][0]["value"] = 13
        case "premature-stop":
            raw["stop_reason"] = "completed"
        case "missing-stop":
            raw["stop_reason"] = None
        case "extra-attempt":
            raw["attempts"].append(raw["attempts"][-1])
    with pytest.raises(ReplayMismatch, match=message):
        verify_tool_fixture_progress(
            episode, fixture, ToolFixtureProgress.from_dict(raw)
        )


def test_escaped_request_limit_records_no_fixture_consumption():
    raw = _example("catalog.tool-episode.json")
    raw["messages"] = [
        {"role": "user", "content": f"{index}" + "\0" * 12_000} for index in range(8)
    ]
    episode = ToolEpisode.from_dict(raw)
    # The tape binds to an intentionally impossible fingerprint. A request would fail.
    fixture = _fixture({**_finish(), "request_sha256": "0" * 64})
    progress = next(iter_tool_fixture(episode, fixture))
    assert progress.attempts == ()
    assert progress.stop_reason is StopReason.REQUEST_LIMIT
    verify_tool_fixture_progress(episode, fixture, _from_saved(progress))
    assert progress.transcript() == run_tool_episode(episode, fixture.transport())
    assert list(iter_tool_fixture(episode, fixture, resume=progress)) == [progress]


def test_memory_selection_binds_the_resume_to_the_original_augmented_request(tmp_path):
    lesson = _episode()
    learned_fixture = ToolFixture.from_dict(_example("catalog.tool-fixture.json"))
    learned = run_tool_episode(lesson, learned_fixture.transport())
    memory_store = MemoryStore(tmp_path / "memory.sqlite")
    memory_store.learn(
        lesson,
        learned,
        MemoryFeedback.from_dict(_example("catalog.tool-feedback.json")),
    )

    episode = ToolEpisode.from_dict(_example("catalog.heldout.tool-episode.json"))
    selection = memory_store.select(episode)
    assert selection.prompt_message() is not None
    plain_fixture = _fixture(
        _batch(_call("unit_price", "price", key="starter-kit")),
        _finish("The unit price is 12."),
    )
    plain = next(iter_tool_fixture(episode, plain_fixture))
    with_memory = next(iter_tool_fixture(episode, plain_fixture, memory=selection))
    assert (
        plain.attempts[0].request_fingerprint
        != with_memory.attempts[0].request_fingerprint
    )

    terminal = next(
        iter_tool_fixture(episode, plain_fixture, resume=_from_saved(with_memory))
    )
    assert terminal.memory == selection
    assert terminal.transcript() == run_tool_episode(
        episode, plain_fixture.transport(), memory=selection
    )
    assert terminal.stop_reason is StopReason.COMPLETED
    with pytest.raises(ReplayMismatch, match="different episode, fixture, or memory"):
        next(iter_tool_fixture(episode, plain_fixture, resume=plain, memory=selection))


@pytest.mark.parametrize("limit", [True, -1, 33, 1.0])
def test_work_quota_requires_a_bounded_integer(limit):
    with pytest.raises(FormatError, match="new fixture attempts must be an integer"):
        next(iter_tool_fixture(_episode(), _fixture(_finish()), max_new_attempts=limit))
