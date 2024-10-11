"""Run bounded tool episodes with awaitable model and tool transports."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Protocol

from ldp.experiment import ReplayMismatch
from ldp.formats import encode
from ldp.values import FormatError, integer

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


class AsyncToolExecutor(Protocol):
    async def execute(self, tool: ToolSpec, call: ToolCall, /) -> ToolResult:
        """Execute a validated tool call with the semantics of its declaration."""
        ...


def _parallelism(executor: AsyncToolExecutor | None, limit: int) -> int:
    limit = integer(limit, "async tool parallelism", 1, MAX_CALLS_PER_REPLY)
    if executor is None and limit != 1:
        raise FormatError("async tool parallelism requires a tool executor")
    return limit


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


async def _dispatch(
    call: ToolCall, registry: Mapping[str, ToolSpec], executor: AsyncToolExecutor
) -> ToolResult:
    expected = _execute_call(call, registry)
    if expected.error is not None:
        return expected
    observed = await executor.execute(registry[call.name], call)
    if not isinstance(observed, ToolResult) or encode(observed.to_dict()) != encode(
        expected.to_dict()
    ):
        raise ReplayMismatch(
            f"async result for call {call.id!r} differs from its declaration"
        )
    return expected


async def _dispatch_batch(
    calls: tuple[ToolCall, ...],
    registry: Mapping[str, ToolSpec],
    executor: AsyncToolExecutor,
) -> list[ToolResult]:
    if len(calls) == 1:
        return [await _dispatch(calls[0], registry, executor)]
    tasks = [asyncio.create_task(_dispatch(call, registry, executor)) for call in calls]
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
) -> tuple[ToolResult, ...]:
    results: list[ToolResult] = []
    while remaining_errors and len(results) < len(calls):
        start = len(results)
        # Even if every dispatched call fails, this batch fits the error budget.
        end = start + min(parallelism, remaining_errors)
        batch = await _dispatch_batch(calls[start:end], registry, executor)
        results.extend(batch)
        remaining_errors -= sum(item.error is not None for item in batch)
    return tuple(results)


async def _advance_tool_episode_async(
    runner: _ToolEpisodeRunner,
    transport: AsyncModelTransport,
    executor: AsyncToolExecutor | None,
    parallelism: int,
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
                reply.calls, runner.registry, executor, parallelism, remaining
            )
    return runner.record_attempt(request, reply, error, results)


async def run_tool_episode_async(
    episode: ToolEpisode,
    transport: AsyncModelTransport,
    *,
    memory: MemorySelection | None = None,
    executor: AsyncToolExecutor | None = None,
    tool_parallelism: int = 1,
) -> ToolTranscript:
    """Await one episode and record results in the model's original call order."""
    parallelism = _parallelism(executor, tool_parallelism)
    runner = _ToolEpisodeRunner(episode, memory)
    while await _advance_tool_episode_async(runner, transport, executor, parallelism):
        pass
    return runner.transcript()
