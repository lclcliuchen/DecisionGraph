"""Run bounded tool episodes with awaitable model and tool transports."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Protocol, TypeVar

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.values import FormatError, integer, number

from .episode import (
    ModelAttempt,
    ToolEpisode,
    ToolTranscript,
    _execute_call,
    _execute_calls,
    _ToolEpisodeRunner,
    _validated_reply,
)
from .memory import MemorySelection
from .protocol import (
    MAX_CALLS_PER_REPLY,
    AssistantReply,
    AsyncModelTransport,
    ModelError,
    ModelErrorCode,
    ModelRequest,
    ToolCall,
)
from .tools import ToolResult, ToolSpec

_Result = TypeVar("_Result")


class AsyncToolExecutor(Protocol):
    async def execute(self, tool: ToolSpec, call: ToolCall, /) -> ToolResult:
        """Execute a validated tool call with the semantics of its declaration."""
        ...


class AsyncToolTimeoutError(TimeoutError):
    """An async tool executor exceeded the requested call deadline."""

    def __init__(self, call_id: str, seconds: float):
        self.call_id = call_id
        self.seconds = seconds
        super().__init__(f"async tool call {call_id!r} exceeded {seconds:g} seconds")


class AsyncToolResultMismatchError(ReplayMismatchError):
    """The executor returned a result that differs from its local declaration."""

    def __init__(self, call_id: str):
        self.call_id = call_id
        super().__init__(
            f"async result for call {call_id!r} differs from its declaration"
        )


def _executor_limits(
    executor: AsyncToolExecutor | None, limit: int, timeout: float | None
) -> tuple[int, float | None]:
    limit = integer(limit, "async tool parallelism", 1, MAX_CALLS_PER_REPLY)
    if executor is None and limit != 1:
        raise FormatError("async tool parallelism requires a tool executor")
    if timeout is None:
        return limit, None
    if executor is None:
        raise FormatError("async tool timeout requires a tool executor")
    seconds = number(timeout, "async tool timeout")
    if seconds <= 0:
        raise FormatError("async tool timeout must be positive")
    return limit, seconds


async def _reply_async(
    transport: AsyncModelTransport, request: ModelRequest, call_ids: set[str]
) -> tuple[AssistantReply | None, ModelErrorCode | None]:
    try:
        reply = _validated_reply(await transport.complete(request), call_ids)
    except ModelError as error:
        return None, error.code
    except FormatError:
        return None, ModelErrorCode.INVALID_REPLY
    else:
        return reply, None


async def _await_tool(
    executor: AsyncToolExecutor, tool: ToolSpec, call: ToolCall, timeout: float | None
) -> ToolResult:
    if timeout is None:
        return await executor.execute(tool, call)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    timer = asyncio.timeout_at(deadline)
    try:
        async with timer:
            result = await executor.execute(tool, call)
    except TimeoutError as error:
        if timer.expired():
            raise AsyncToolTimeoutError(call.id, timeout) from error
        raise
    if timer.expired() or loop.time() >= deadline:
        raise AsyncToolTimeoutError(call.id, timeout)
    return result


async def _dispatch(
    call: ToolCall,
    registry: Mapping[str, ToolSpec],
    executor: AsyncToolExecutor,
    timeout: float | None,
) -> ToolResult:
    expected = _execute_call(call, registry)
    if expected.error is not None:
        return expected
    observed = await _await_tool(executor, registry[call.name], call, timeout)
    if not isinstance(observed, ToolResult):
        raise AsyncToolResultMismatchError(call.id)
    try:
        recorded = encode(observed.to_dict())
    except (TypeError, ValueError, RecursionError) as error:
        raise AsyncToolResultMismatchError(call.id) from error
    if recorded != encode(expected.to_dict()):
        raise AsyncToolResultMismatchError(call.id)
    return expected


async def _dispatch_batch(
    calls: tuple[ToolCall, ...],
    registry: Mapping[str, ToolSpec],
    executor: AsyncToolExecutor,
    timeout: float | None,
) -> list[ToolResult]:
    if len(calls) == 1:
        return [await _dispatch(calls[0], registry, executor, timeout)]
    tasks = [
        asyncio.create_task(_dispatch(call, registry, executor, timeout))
        for call in calls
    ]
    return await _gather_or_cancel(tasks)


async def _gather_or_cancel(tasks: Sequence[asyncio.Task[_Result]]) -> list[_Result]:
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _execute_calls_async(
    calls: tuple[ToolCall, ...],
    registry: Mapping[str, ToolSpec],
    executor: AsyncToolExecutor,
    parallelism: int,
    remaining_errors: int,
    timeout: float | None,
) -> tuple[ToolResult, ...]:
    results: list[ToolResult] = []
    while remaining_errors and len(results) < len(calls):
        start = len(results)
        # Even if every dispatched call fails, this batch fits the error budget.
        end = start + min(parallelism, remaining_errors)
        batch = await _dispatch_batch(calls[start:end], registry, executor, timeout)
        results.extend(batch)
        remaining_errors -= sum(item.error is not None for item in batch)
    return tuple(results)


async def _advance_tool_episode_async(
    runner: _ToolEpisodeRunner,
    transport: AsyncModelTransport,
    executor: AsyncToolExecutor | None,
    parallelism: int,
    timeout: float | None,
) -> ModelAttempt | None:
    request = runner.request()
    if request is None:
        return None
    reply, error = await _reply_async(transport, request, runner.call_ids)
    results: tuple[ToolResult, ...] = ()
    if (
        reply is not None
        and reply.calls
        and (remaining := runner.remaining_tool_errors(reply))
    ):
        if executor is None:
            results, _ = _execute_calls(reply, runner.registry, remaining)
        else:
            results = await _execute_calls_async(
                reply.calls, runner.registry, executor, parallelism, remaining, timeout
            )
    return runner.record_attempt(request, reply, error, results)


async def run_tool_episode_async(
    episode: ToolEpisode,
    transport: AsyncModelTransport,
    *,
    memory: MemorySelection | None = None,
    executor: AsyncToolExecutor | None = None,
    tool_parallelism: int = 1,
    tool_timeout: float | None = None,
) -> ToolTranscript:
    """Await one episode and record results in the model's original call order."""
    parallelism, timeout = _executor_limits(executor, tool_parallelism, tool_timeout)
    runner = _ToolEpisodeRunner(episode, memory)
    return await _finish_tool_episode_async(
        runner, transport, executor, parallelism, timeout
    )


async def _finish_tool_episode_async(
    runner: _ToolEpisodeRunner,
    transport: AsyncModelTransport,
    executor: AsyncToolExecutor | None,
    parallelism: int,
    timeout: float | None,
) -> ToolTranscript:
    while await _advance_tool_episode_async(
        runner, transport, executor, parallelism, timeout
    ):
        pass
    return runner.transcript()
