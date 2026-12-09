import asyncio
import json
import time
from contextlib import aclosing
from pathlib import Path

import pytest

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    AsyncToolTimeoutError,
    ModelError,
    ModelErrorCode,
    StopReason,
    ToolEpisode,
    ToolFixture,
    ToolFixtureProgress,
    iter_tool_fixture_async,
    run_tool_episode,
    run_tool_episode_async,
    verify_tool_episode,
)
from decisiongraph.tooling.async_episode import AsyncToolResultMismatchError
from decisiongraph.tooling.tools import ToolResult
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _call(call_id, key):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "price", "arguments": encode({"key": key})},
    }


def _input(calls, *, tool_budget=8, error_budget=2):
    episode = ToolEpisode.from_dict({
        "schema": "decisiongraph.tool-episode.v2",
        "id": "parallel-prices",
        "model": "fixture",
        "messages": [{"role": "user", "content": "Look up the requested prices."}],
        "tools": [
            {"name": "price", "operation": "lookup", "entries": {"a": 2, "b": 3}}
        ],
        "limits": {
            "model_turns": 2,
            "tool_calls": tool_budget,
            "tool_errors": error_budget,
            "model_retries": 0,
        },
    })
    fixture = ToolFixture.from_dict({
        "schema": "decisiongraph.tool-fixture.v2",
        "steps": [
            {
                "reply": {
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "tool_calls": calls},
                }
            },
            {
                "reply": {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Prices checked."},
                }
            },
        ],
    })
    return episode, fixture


def test_async_tool_results_remain_in_call_order_after_overlapping_execution():
    episode, fixture = _input([_call("first", "a"), _call("second", "b")])

    async def exercise():
        first_started = asyncio.Event()
        second_finished = asyncio.Event()
        ended = []

        class ReorderedExecutor:
            async def execute(self, tool, call):
                if call.id == "first":
                    first_started.set()
                    await second_finished.wait()
                else:
                    await first_started.wait()
                    second_finished.set()
                ended.append(call.id)
                return tool.execute(call)

        trace = await asyncio.wait_for(
            run_tool_episode_async(
                episode,
                fixture.async_transport(),
                executor=ReorderedExecutor(),
                tool_parallelism=2,
            ),
            timeout=2,
        )
        assert ended == ["second", "first"]
        return trace

    trace = asyncio.run(exercise())
    assert trace.stop_reason is StopReason.COMPLETED
    assert [(item.call_id, item.value) for item in trace.attempts[0].tool_results] == [
        ("first", 2),
        ("second", 3),
    ]
    assert trace == run_tool_episode(episode, fixture.transport())
    verify_tool_episode(episode, trace)


@pytest.mark.parametrize(
    ("budget", "results", "executed", "stop"),
    [
        (8, ["ok", "bad", "last-error"], ["ok"], StopReason.TOOL_ERRORS),
        (3, [], [], StopReason.TOOL_CALLS),
    ],
)
def test_async_budget_does_not_dispatch_calls_beyond_ordered_prefix(
    budget, results, executed, stop
):
    episode, fixture = _input(
        [
            _call("ok", "a"),
            _call("bad", "missing"),
            _call("last-error", "absent"),
            _call("excluded", "b"),
        ],
        tool_budget=budget,
    )
    invoked = []

    class TrackingExecutor:
        async def execute(self, tool, call):
            invoked.append(call.id)
            return tool.execute(call)

    trace = asyncio.run(
        run_tool_episode_async(
            episode,
            fixture.async_transport(),
            executor=TrackingExecutor(),
            tool_parallelism=4,
        )
    )
    assert trace.stop_reason is stop
    assert [item.call_id for item in trace.attempts[0].tool_results] == results
    assert invoked == executed
    assert trace == run_tool_episode(episode, fixture.transport())


@pytest.mark.parametrize("cancel", [False, True])
def test_async_failure_or_cancellation_drains_other_calls(cancel):
    episode, fixture = _input([_call("first", "a"), _call("second", "b")])

    async def exercise():
        second_started = asyncio.Event()
        stopped = asyncio.Event()
        parked = asyncio.Event()

        class InterruptibleExecutor:
            async def execute(self, tool, call):
                if call.id == "first":
                    await second_started.wait()
                    if not cancel:
                        return ToolResult(call.id, 999)
                else:
                    second_started.set()
                try:
                    await parked.wait()
                finally:
                    if call.id == "second":
                        stopped.set()
                return tool.execute(call)

        work = asyncio.create_task(
            run_tool_episode_async(
                episode,
                fixture.async_transport(),
                executor=InterruptibleExecutor(),
                tool_parallelism=2,
            )
        )
        await second_started.wait()
        if cancel:
            work.cancel()
            with pytest.raises(asyncio.CancelledError):
                await work
        else:
            with pytest.raises(ReplayMismatch, match="differs from its declaration"):
                await work
        assert stopped.is_set()

    asyncio.run(asyncio.wait_for(exercise(), timeout=2))


@pytest.mark.parametrize("payload", [None, ToolResult("first", float("nan"))])
def test_bad_async_executor_results_identify_the_original_call(payload):
    episode, fixture = _input([_call("first", "a")])

    class BadExecutor:
        async def execute(self, _tool, _call):
            return payload

    with pytest.raises(AsyncToolResultMismatchError) as caught:
        asyncio.run(
            run_tool_episode_async(
                episode, fixture.async_transport(), executor=BadExecutor()
            )
        )
    assert isinstance(caught.value, ReplayMismatch)
    assert caught.value.call_id == "first"


def test_async_fixture_resumes_a_serialized_prefix_without_redispatching_it():
    episode = ToolEpisode.from_dict(
        json.loads((_EXAMPLES / "catalog.tool-episode.json").read_text())
    )
    fixture = ToolFixture.from_dict(
        json.loads((_EXAMPLES / "catalog.tool-fixture.json").read_text())
    )
    invoked = []

    class TrackingExecutor:
        async def execute(self, tool, call):
            invoked.append(call.name)
            return tool.execute(call)

    async def exercise():
        async with aclosing(iter_tool_fixture_async(episode, fixture)) as steps:
            saved = await anext(steps)
        assert not saved.complete
        restored = ToolFixtureProgress.from_dict(json.loads(encode(saved.to_dict())))
        remaining = [
            step
            async for step in iter_tool_fixture_async(
                episode, fixture, resume=restored, executor=TrackingExecutor()
            )
        ]
        assert len(remaining) == 2
        assert invoked == ["multiply"]
        return remaining[-1].transcript()

    trace = asyncio.run(exercise())
    assert trace == run_tool_episode(episode, fixture.transport())
    verify_tool_episode(episode, trace)


def test_parallelism_without_a_tool_executor_fails_before_reading_a_reply():
    episode, fixture = _input([_call("ok", "a")])
    transport = fixture.async_transport()
    with pytest.raises(FormatError, match="parallelism requires a tool executor"):
        asyncio.run(run_tool_episode_async(episode, transport, tool_parallelism=2))
    assert (
        asyncio.run(run_tool_episode_async(episode, transport)).stop_reason
        is StopReason.COMPLETED
    )


def test_tool_deadline_cleans_every_pending_call_in_the_batch():
    episode, fixture = _input([_call("first", "a"), _call("second", "b")])
    started = set()
    settled = set()

    async def exercise():
        parked = asyncio.Event()

        class Waiting:
            async def execute(self, tool, call):
                started.add(call.id)
                try:
                    await parked.wait()
                    return tool.execute(call)
                finally:
                    settled.add(call.id)

        with pytest.raises(AsyncToolTimeoutError) as expired:
            await run_tool_episode_async(
                episode,
                fixture.async_transport(),
                executor=Waiting(),
                tool_parallelism=2,
                tool_timeout=0.02,
            )
        assert expired.value.call_id in {"first", "second"}
        assert expired.value.seconds == 0.02

    asyncio.run(asyncio.wait_for(exercise(), timeout=2))
    assert started == settled == {"first", "second"}


@pytest.mark.parametrize("behavior", ["returns-after-cancellation", "blocks-the-loop"])
def test_late_tool_results_do_not_enter_a_transcript(behavior):
    episode, fixture = _input([_call("first", "a")])

    class Late:
        async def execute(self, tool, call):
            if behavior == "blocks-the-loop":
                time.sleep(0.02)
            else:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    return tool.execute(call)
            return tool.execute(call)

    with pytest.raises(AsyncToolTimeoutError, match="'first' exceeded"):
        asyncio.run(
            asyncio.wait_for(
                run_tool_episode_async(
                    episode,
                    fixture.async_transport(),
                    executor=Late(),
                    tool_timeout=0.005,
                ),
                timeout=2,
            )
        )


def test_fixture_stage_preserves_checkpoint_after_a_tool_deadline():
    episode = ToolEpisode.from_dict(
        json.loads((_EXAMPLES / "catalog.tool-episode.json").read_text())
    )
    fixture = ToolFixture.from_dict(
        json.loads((_EXAMPLES / "catalog.tool-fixture.json").read_text())
    )

    class Stalled:
        async def execute(self, tool, call):
            await asyncio.Event().wait()
            return tool.execute(call)

    async def exercise():
        [saved] = [
            checkpoint
            async for checkpoint in iter_tool_fixture_async(
                episode, fixture, max_new_attempts=1
            )
        ]
        serialized = encode(saved.to_dict())
        received = iter_tool_fixture_async(
            episode,
            fixture,
            resume=saved,
            executor=Stalled(),
            tool_timeout=0.01,
        )
        with pytest.raises(AsyncToolTimeoutError, match="exceeded"):
            await anext(received)
        with pytest.raises(StopAsyncIteration):
            await anext(received)
        assert encode(saved.to_dict()) == serialized
        restored = ToolFixtureProgress.from_dict(json.loads(serialized))
        recovery = [
            checkpoint
            async for checkpoint in iter_tool_fixture_async(
                episode, fixture, resume=restored
            )
        ]
        return recovery[-1].transcript()

    outcome = asyncio.run(asyncio.wait_for(exercise(), timeout=2))
    assert outcome == run_tool_episode(episode, fixture.transport())


def test_deadline_validation_preserves_original_executor_failure():
    episode, fixture = _input([_call("first", "a")])
    original = TimeoutError("adapter failure before caller deadline")

    class Failure:
        async def execute(self, tool, call):
            raise original

    transport = fixture.async_transport()
    with pytest.raises(FormatError, match="timeout requires a tool executor"):
        asyncio.run(run_tool_episode_async(episode, transport, tool_timeout=1))
    with pytest.raises(FormatError, match="timeout must be positive"):
        asyncio.run(
            run_tool_episode_async(
                episode, transport, executor=Failure(), tool_timeout=0
            )
        )
    with pytest.raises(FormatError, match="finite number"):
        asyncio.run(
            run_tool_episode_async(
                episode, transport, executor=Failure(), tool_timeout=float("inf")
            )
        )
    with pytest.raises(TimeoutError, match="adapter failure") as failed:
        asyncio.run(
            run_tool_episode_async(
                episode, transport, executor=Failure(), tool_timeout=1
            )
        )
    assert failed.value is original


def test_awaited_transport_retry_preserves_request_and_attempt_limits():
    episode, fixture = _input([_call("ok", "a")])
    document = episode.to_dict()
    document["limits"] = {
        **episode.limits.to_dict(),
        "model_retries": 1,
        "model_turns": 3,
    }
    episode = ToolEpisode.from_dict(document)
    fixture_transport = fixture.async_transport()
    requests = []

    class RetryingTransport:
        async def complete(self, request):
            await asyncio.sleep(0)
            requests.append(request.fingerprint)
            if len(requests) == 1:
                raise ModelError(ModelErrorCode.TRANSPORT)
            return await fixture_transport.complete(request)

    trace = asyncio.run(run_tool_episode_async(episode, RetryingTransport()))
    assert trace.stop_reason is StopReason.COMPLETED
    assert [attempt.error for attempt in trace.attempts] == [
        ModelErrorCode.TRANSPORT,
        None,
        None,
    ]
    assert requests[0] == requests[1] != requests[2]
    verify_tool_episode(episode, trace)


def test_async_transport_records_an_invalid_reply_before_dispatch():
    episode, _ = _input([_call("ok", "a")])

    class InvalidTransport:
        async def complete(self, _request):
            return {"finish_reason": "tool_calls", "message": {"role": "assistant"}}

    trace = asyncio.run(run_tool_episode_async(episode, InvalidTransport()))
    assert trace.stop_reason is StopReason.MODEL_ERRORS
    assert len(trace.attempts) == 1
    assert trace.attempts[0].error is ModelErrorCode.INVALID_REPLY
    assert trace.attempts[0].tool_results == ()
    verify_tool_episode(episode, trace)
