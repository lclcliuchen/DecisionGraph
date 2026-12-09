"""Bounded asynchronous CPU microbatches for typed neural actor inference."""

from __future__ import annotations

import asyncio
import math
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from types import TracebackType
from typing import Self, cast

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.values import FormatError, Value, integer, number

from .actor import NeuralActor
from .async_timing import BatchTiming, BatchTimingStats, DispatchReason

_MAX_BATCH = 256
_MAX_PENDING = 4096
_SMALL_FEATURE_ROW = 32
_SCALAR_SNAPSHOT_WIDTH = 8

_Row = tuple[float, ...] | torch.Tensor
# The Torch stub declares only the out variant. The functional form returns rows.
_copy_logit_rows = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, ...]]", torch.unbind_copy
)


class ActorWorkerClosedError(RuntimeError):
    """An asynchronous actor stopped accepting or delivering requests."""


@dataclass(frozen=True, slots=True)
class MicrobatchStats:
    """Row outcomes and native work observed by a single worker."""

    accepted: int
    completed: int
    failed: int
    timed_out: int
    cancelled: int
    pending: int
    peak_pending: int
    model_calls: int
    batch_sizes: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "completed": self.completed,
            "failed": self.failed,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "pending": self.pending,
            "peak_pending": self.peak_pending,
            "model_calls": self.model_calls,
            "batch_sizes": [
                {"size": size, "count": count} for size, count in self.batch_sizes
            ],
        }


@dataclass(slots=True, eq=False)
class _Request:
    row: _Row
    enqueued_at: float
    deadline: float | None
    result: asyncio.Future[torch.Tensor]
    sequence: int


def _execution_error(cause: Exception) -> EvaluationError:
    error = EvaluationError("actor forward pass failed")
    error.__cause__ = cause
    return error


def _check_deadline(deadline: float | None, now: float) -> None:
    if deadline is not None and now >= deadline:
        raise TimeoutError("actor request deadline expired")


def _request_deadline(
    loop: asyncio.AbstractEventLoop, timeout: float | None
) -> float | None:
    if timeout is None:
        return None
    duration = number(timeout, "actor request timeout")
    if duration < 0:
        raise FormatError("actor request timeout must be nonnegative")
    return loop.time() + duration


def _collate(rows: tuple[_Row, ...]) -> torch.Tensor:
    first = rows[0]
    # Each worker chooses the representation once from its frozen input width.
    if isinstance(first, tuple):
        return torch.tensor(rows, dtype=torch.float64, device="cpu")
    if len(rows) == 1:
        return first.unsqueeze(0)
    return torch.stack(cast("tuple[torch.Tensor, ...]", rows))


def _infer(
    actor: NeuralActor, rows: tuple[_Row, ...]
) -> tuple[list[torch.Tensor | EvaluationError], int]:
    calls = 0

    def run(items: tuple[_Row, ...]) -> list[torch.Tensor | EvaluationError]:
        nonlocal calls
        try:
            inputs = _collate(items)
            calls += 1
            logits = actor(inputs)
        except Exception as cause:
            if len(items) == 1:
                return [_execution_error(cause)]
            middle = len(items) // 2
            return [*run(items[:middle]), *run(items[middle:])]
        if (
            not isinstance(logits, torch.Tensor)
            or tuple(logits.shape) != (len(items), len(actor.spec.actions))
            or logits.device.type != "cpu"
            or logits.dtype != torch.float64
            or logits.layout != torch.strided
        ):
            return [
                EvaluationError(
                    "actor must return one CPU float64 logit row per request"
                )
                for _ in items
            ]
        finite = logits.isfinite().all(dim=1).tolist()
        return [
            row if valid else EvaluationError("actor logits are not finite")
            for row, valid in zip(_copy_logit_rows(logits), finite, strict=True)
        ]

    with torch.no_grad():
        try:
            results = run(rows)
        except Exception as cause:
            results = [_execution_error(cause) for _ in rows]
    return results, calls


class AsyncNeuralActor:
    """Serve independent logits with one CPU worker and one owning event loop.

    By default the worker batches requests ready when it wakes. A numeric
    `max_wait_seconds` instead gives partial batches a fixed coalescing window.
    Within that window `preferred_batch_size` is the ready threshold and
    `max_batch_size` is the native forward limit.
    """

    def __init__(
        self,
        actor: NeuralActor,
        *,
        max_batch_size: int = 32,
        max_pending: int = 128,
        max_wait_seconds: float | None = None,
        preferred_batch_size: int | None = None,
        track_timing: bool = False,
    ):
        if any(
            parameter.device.type != "cpu" or parameter.dtype != torch.float64
            for parameter in actor.parameters()
        ):
            raise FormatError("asynchronous actor parameters must use CPU float64")
        self._batch_size = integer(max_batch_size, "microbatch size", 1, _MAX_BATCH)
        self._preferred_size = (
            self._batch_size
            if preferred_batch_size is None
            else integer(
                preferred_batch_size,
                "preferred microbatch size",
                1,
                self._batch_size,
            )
        )
        self._capacity = integer(
            max_pending, "microbatch pending limit", self._batch_size, _MAX_PENDING
        )
        self._wait = (
            None
            if max_wait_seconds is None
            else number(max_wait_seconds, "microbatch wait seconds")
        )
        if self._wait is not None and not 0 <= self._wait <= 1:
            raise FormatError("microbatch wait must be between 0 and 1 seconds")
        self._actor = deepcopy(actor).eval()
        self.spec = self._actor.spec
        self._input_width = self.spec.input_width
        self.actor_fingerprint = self._actor.fingerprint
        self._queue: OrderedDict[_Request, None] = OrderedDict()
        self._active: tuple[_Request, ...] = ()
        self._admissions: OrderedDict[asyncio.Future[None], int] = OrderedDict()
        self._drain_waiters: OrderedDict[asyncio.Future[None], int] = OrderedDict()
        self._changed = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._worker: asyncio.Task[None] | None = None
        self._closing = False
        self._accepted = self._completed = self._failed = 0
        self._timed_out = self._cancelled = self._peak = self._model_calls = 0
        self._histogram: Counter[int] = Counter()
        self._timing = BatchTiming() if track_timing else None

    def _bind_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("an asynchronous actor belongs to one event loop")
        return loop

    def _start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._check_open()
        if self._worker is None:
            lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decisiongraph-actor")
            self._worker = loop.create_task(
                self._run(loop, lane), name="decisiongraph-actor-microbatch"
            )

    def _check_open(self) -> None:
        if self._closing:
            raise ActorWorkerClosedError("asynchronous actor is closed")

    @property
    def _pending(self) -> int:
        return len(self._queue) + len(self._active)

    def _notify(self) -> None:
        if not self._pending:
            self._idle.set()
        self._changed.set()
        self._wake_admission()
        if self._drain_waiters:
            self._wake_drains()

    def _next_unfinished_sequence(self) -> int:
        if self._active:
            return self._active[0].sequence
        if self._queue:
            return next(iter(self._queue)).sequence
        return self._accepted + 1

    def _wake_drains(self) -> None:
        next_sequence = self._next_unfinished_sequence()
        while self._drain_waiters:
            waiter, last_admitted = next(iter(self._drain_waiters.items()))
            if last_admitted >= next_sequence:
                break
            self._drain_waiters.popitem(last=False)
            if not waiter.done():
                waiter.set_result(None)

    @staticmethod
    def _fail(request: _Request, error: Exception) -> None:
        if not request.result.done():
            request.result.set_exception(error)
            # The owner can cancel just after this assignment. Retrieve the
            # exception here so a lost waiter never triggers a spurious log.
            request.result.exception()

    def _discard(self, request: _Request | None) -> None:
        if request is not None:
            request.result.cancel()
            if request in self._queue:
                del self._queue[request]
                self._notify()

    def _discard_batch(self, requests: tuple[_Request, ...]) -> None:
        if requests:
            for item in requests:
                self._queue.pop(item, None)
                item.result.cancel()
            self._notify()

    def _wake_admission(self) -> None:
        if not self._admissions or self._closing:
            return
        turn, count = next(iter(self._admissions.items()))
        if self._pending + count <= self._capacity and not turn.done():
            turn.set_result(None)

    def _release_admission(self, turn: asyncio.Future[None] | None) -> None:
        if turn is not None:
            self._admissions.pop(turn, None)
            self._wake_admission()

    def _stop_admission(self) -> None:
        self._closing = True
        for turn in self._admissions:
            if not turn.done():
                turn.set_result(None)
        self._admissions.clear()

    async def _wait_for_capacity(self, count: int) -> asyncio.Future[None] | None:
        self._check_open()
        if not self._admissions and self._pending + count <= self._capacity:
            return None
        turn: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._admissions[turn] = count
        try:
            await turn
            self._check_open()
        except (asyncio.CancelledError, ActorWorkerClosedError):
            self._release_admission(turn)
            raise
        # Retain the granted turn until the caller adds its rows or fails.
        return turn

    def _admitted(self, count: int) -> None:
        self._accepted += count
        self._peak = max(self._peak, self._pending)
        self._idle.clear()
        self._changed.set()

    async def _admit(
        self,
        prepare: Callable[[bool], _Row],
        loop: asyncio.AbstractEventLoop,
        deadline: float | None,
    ) -> _Request:
        turn = await self._wait_for_capacity(1)
        try:
            _check_deadline(deadline, loop.time())
            row = prepare(turn is not None)
            now = loop.time()
            _check_deadline(deadline, now)
            request = _Request(
                row, now, deadline, loop.create_future(), self._accepted + 1
            )
            self._queue[request] = None
            self._admitted(1)
            return request
        finally:
            self._release_admission(turn)

    async def _submit(
        self, prepare: Callable[[bool], _Row], timeout: float | None
    ) -> torch.Tensor:
        loop = self._bind_loop()
        deadline = _request_deadline(loop, timeout)
        self._start(loop)
        request = None
        try:
            async with (
                asyncio.timeout_at(deadline) if deadline is not None else nullcontext()
            ):
                request = await self._admit(prepare, loop, deadline)
                result = await request.result
        except TimeoutError:
            self._timed_out += 1
            self._discard(request)
            raise
        except asyncio.CancelledError:
            self._cancelled += 1
            self._discard(request)
            raise
        except (ActorWorkerClosedError, EvaluationError):
            self._failed += request is not None
            raise
        self._completed += 1
        return result

    async def predict(
        self, inputs: Mapping[str, Value], *, timeout: float | None = None
    ) -> torch.Tensor:
        """Encode typed inputs and return an independent logit vector in action order."""

        def prepare(_waited: bool) -> _Row:
            row = self.spec.encode(inputs)
            if not all(map(math.isfinite, row)):
                raise FormatError("encoded actor features must be finite")
            if self._input_width <= _SCALAR_SNAPSHOT_WIDTH:
                return row
            return torch.tensor(row, dtype=torch.float64, device="cpu")

        return await self._submit(prepare, timeout)

    def _matches_encoded_row(self, row: object) -> bool:
        return (
            isinstance(row, torch.Tensor)
            and row.shape == (self._input_width,)
            and row.device.type == "cpu"
            and row.dtype == torch.float64
            and row.layout == torch.strided
        )

    async def predict_encoded(
        self, row: torch.Tensor, *, timeout: float | None = None
    ) -> torch.Tensor:
        """Copy and enqueue a finite one-dimensional CPU float64 feature row."""
        if not self._matches_encoded_row(row):
            raise FormatError(
                "encoded actor input must be one dense CPU float64 feature row"
            )

        def prepare(waited: bool) -> _Row:
            if waited and not self._matches_encoded_row(row):
                raise FormatError("encoded actor row metadata changed before admission")
            if self._input_width <= _SCALAR_SNAPSHOT_WIDTH:
                snapshot = tuple(row.tolist())
                if not all(map(math.isfinite, snapshot)):
                    raise FormatError("encoded actor features must be finite")
                return snapshot
            tensor = row.detach().clone()
            finite = (
                all(map(math.isfinite, tensor.tolist()))
                if self._input_width <= _SMALL_FEATURE_ROW
                else tensor.isfinite().all().item()
            )
            if not finite:
                raise FormatError("encoded actor features must be finite")
            return tensor

        return await self._submit(prepare, timeout)

    def _snapshot_matrix(self, matrix: torch.Tensor, count: int) -> tuple[_Row, ...]:
        if (
            matrix.shape != (count, self._input_width)
            or matrix.device.type != "cpu"
            or matrix.dtype != torch.float64
            or matrix.layout != torch.strided
        ):
            raise FormatError("encoded actor matrix metadata changed before admission")
        if self._input_width <= _SCALAR_SNAPSHOT_WIDTH:
            rows = tuple(tuple(row) for row in matrix.tolist())
            if all(all(map(math.isfinite, row)) for row in rows):
                return rows
        else:
            tensor = matrix.detach().clone()
            if tensor.isfinite().all().item():
                return tensor.unbind()
        raise FormatError("encoded actor features must be finite")

    async def _admit_matrix(
        self,
        matrix: torch.Tensor,
        count: int,
        loop: asyncio.AbstractEventLoop,
        deadline: float | None,
    ) -> tuple[_Request, ...]:
        turn = await self._wait_for_capacity(count)
        try:
            _check_deadline(deadline, loop.time())
            rows = self._snapshot_matrix(matrix, count)
            now = loop.time()
            _check_deadline(deadline, now)
            requests = tuple(
                _Request(row, now, deadline, loop.create_future(), sequence)
                for sequence, row in enumerate(rows, self._accepted + 1)
            )
            _check_deadline(deadline, loop.time())
            for request in requests:
                self._queue[request] = None
            self._admitted(count)
            return requests
        finally:
            self._release_admission(turn)

    async def predict_encoded_batch(
        self,
        matrix: torch.Tensor,
        *,
        timeout: float | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Admit a finite encoded matrix together and return independent logit rows."""
        if (
            not isinstance(matrix, torch.Tensor)
            or matrix.shape[1:] != (self._input_width,)
            or matrix.device.type != "cpu"
            or matrix.dtype != torch.float64
            or matrix.layout != torch.strided
        ):
            raise FormatError(
                "encoded actor batch must be a dense CPU float64 feature matrix"
            )
        count = integer(matrix.shape[0], "encoded actor batch rows", 1, self._capacity)
        loop = self._bind_loop()
        deadline = _request_deadline(loop, timeout)
        self._start(loop)
        requests: tuple[_Request, ...] = ()
        try:
            async with (
                asyncio.timeout_at(deadline) if deadline is not None else nullcontext()
            ):
                requests = await self._admit_matrix(matrix, count, loop, deadline)
                results = await asyncio.gather(*(item.result for item in requests))
        except TimeoutError:
            self._timed_out += count
            self._discard_batch(requests)
            raise
        except asyncio.CancelledError:
            self._cancelled += count
            self._discard_batch(requests)
            raise
        except (ActorWorkerClosedError, EvaluationError):
            self._failed += len(requests)
            self._discard_batch(requests)
            raise
        self._completed += count
        return tuple(results)

    def _dispatch_policy(self, now: float) -> DispatchReason | float:
        if self._closing:
            return "close"
        if len(self._queue) >= self._preferred_size:
            return "ready"
        if self._wait is None:
            return "immediate"
        cutoff = next(iter(self._queue)).enqueued_at + self._wait
        if now >= cutoff:
            return "window"
        if any(
            item.deadline is not None and item.deadline <= cutoff
            for item in self._queue
        ):
            return "deadline"
        return cutoff

    async def _take_batch(
        self, loop: asyncio.AbstractEventLoop
    ) -> tuple[tuple[_Request, ...], DispatchReason] | None:
        while True:
            self._changed.clear()
            if not self._queue:
                if self._closing:
                    return None
                await self._changed.wait()
                continue
            decision = self._dispatch_policy(loop.time())
            if isinstance(decision, float):
                try:
                    async with asyncio.timeout_at(decision):
                        await self._changed.wait()
                except TimeoutError:
                    pass
                continue
            batch: list[_Request] = []
            now = loop.time()
            while self._queue and len(batch) < self._batch_size:
                request, _ = self._queue.popitem(last=False)
                if request.deadline is not None and now >= request.deadline:
                    self._fail(request, TimeoutError("actor request deadline expired"))
                elif not request.result.done():
                    batch.append(request)
            self._active = tuple(batch)
            self._notify()
            if batch:
                return self._active, decision

    async def _run(
        self, loop: asyncio.AbstractEventLoop, lane: ThreadPoolExecutor
    ) -> None:
        timing = self._timing
        try:
            while scheduled := await self._take_batch(loop):
                batch, reason = scheduled
                self._histogram[len(batch)] += 1
                rows = tuple(request.row for request in batch)
                started = 0.0
                if timing is not None:
                    started = loop.time()
                    timing.dispatch(
                        reason, (item.enqueued_at for item in batch), started
                    )
                try:
                    values, calls = await loop.run_in_executor(
                        lane, _infer, self._actor, rows
                    )
                except Exception as cause:
                    values = [_execution_error(cause) for _ in batch]
                    calls = 0
                self._model_calls += calls
                now = loop.time()
                if timing is not None:
                    timing.finish(now - started)
                for request, value in zip(batch, values, strict=True):
                    if request.deadline is not None and now >= request.deadline:
                        self._fail(
                            request, TimeoutError("actor request deadline expired")
                        )
                    elif isinstance(value, EvaluationError):
                        self._fail(request, value)
                    elif not request.result.done():
                        request.result.set_result(value)
                self._active = ()
                self._notify()
        finally:
            self._stop_admission()
            self._fail_pending()
            self._active = ()
            self._notify()
            lane.shutdown(wait=False, cancel_futures=True)

    def _fail_pending(self) -> None:
        for request in (*self._queue, *self._active):
            self._fail(
                request,
                ActorWorkerClosedError(
                    "asynchronous actor closed before delivering the request"
                ),
            )
        self._queue.clear()
        self._notify()

    def stats(self) -> MicrobatchStats:
        return MicrobatchStats(
            self._accepted,
            self._completed,
            self._failed,
            self._timed_out,
            self._cancelled,
            self._pending,
            self._peak,
            self._model_calls,
            tuple(sorted(self._histogram.items())),
        )

    def batch_timing(self) -> BatchTimingStats | None:
        """Snapshot opt-in scheduling times without storing individual requests."""
        return self._timing.snapshot() if self._timing is not None else None

    async def drain(self, *, admitted_only: bool = False) -> None:
        """Wait for idle, or for the rows already admitted when this call starts."""
        loop = self._bind_loop()
        if not admitted_only:
            await self._idle.wait()
            return
        last_admitted = self._accepted
        if last_admitted < self._next_unfinished_sequence():
            return
        waiter: asyncio.Future[None] = loop.create_future()
        self._drain_waiters[waiter] = last_admitted
        try:
            await waiter
        finally:
            self._drain_waiters.pop(waiter, None)

    async def close(self, *, drain: bool = True) -> None:
        """Stop admission and join the worker, optionally rejecting pending requests."""
        self._bind_loop()
        self._stop_admission()
        if not drain:
            self._fail_pending()
        self._changed.set()
        if self._worker is not None:
            await asyncio.shield(self._worker)

    async def __aenter__(self) -> Self:
        self._start(self._bind_loop())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close(drain=exc_type is None)
