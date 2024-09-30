"""Bounded asynchronous CPU microbatches for typed neural actor inference."""

from __future__ import annotations

import asyncio
import math
from collections import Counter, deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import torch

from ldp.decision import EvaluationError
from ldp.values import FormatError, Value, integer, number

from .actor import NeuralActor

_MAX_BATCH = 256
_MAX_PENDING = 4096
_SMALL_FEATURE_ROW = 32


class ActorWorkerClosedError(RuntimeError):
    """An asynchronous actor stopped accepting or delivering requests."""


@dataclass(frozen=True, slots=True)
class MicrobatchStats:
    """Request outcomes and native work observed by a single worker."""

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
    row: torch.Tensor
    enqueued_at: float
    deadline: float | None
    result: asyncio.Future[torch.Tensor]


def _execution_error(cause: Exception) -> EvaluationError:
    error = EvaluationError("actor forward pass failed")
    error.__cause__ = cause
    return error


def _check_deadline(deadline: float | None, now: float) -> None:
    if deadline is not None and now >= deadline:
        raise TimeoutError("actor request deadline expired")


def _infer(
    actor: NeuralActor, rows: tuple[torch.Tensor, ...]
) -> tuple[list[torch.Tensor | EvaluationError], int]:
    calls = 0

    def run(items: tuple[torch.Tensor, ...]) -> list[torch.Tensor | EvaluationError]:
        nonlocal calls
        calls += 1
        try:
            batch = items[0].unsqueeze(0) if len(items) == 1 else torch.stack(items)
            logits = actor(batch)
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
            row.clone() if valid else EvaluationError("actor logits are not finite")
            for row, valid in zip(logits.unbind(), finite, strict=True)
        ]

    with torch.no_grad():
        results = run(rows)
    return results, calls


class AsyncNeuralActor:
    """Serve independent logits with one CPU worker and one owning event loop.

    By default the worker batches requests ready when it wakes. A numeric
    `max_wait_seconds` instead gives partial batches a fixed coalescing window.
    """

    def __init__(
        self,
        actor: NeuralActor,
        *,
        max_batch_size: int = 32,
        max_pending: int = 128,
        max_wait_seconds: float | None = None,
    ):
        if any(
            parameter.device.type != "cpu" or parameter.dtype != torch.float64
            for parameter in actor.parameters()
        ):
            raise FormatError("asynchronous actor parameters must use CPU float64")
        self._batch_size = integer(max_batch_size, "microbatch size", 1, _MAX_BATCH)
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
        self.actor_fingerprint = self._actor.fingerprint
        self._queue: deque[_Request] = deque()
        self._active: tuple[_Request, ...] = ()
        self._changed = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._worker: asyncio.Task[None] | None = None
        self._closing = False
        self._accepted = self._completed = self._failed = 0
        self._timed_out = self._cancelled = self._peak = self._model_calls = 0
        self._histogram: Counter[int] = Counter()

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
            lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ldp-actor")
            self._worker = loop.create_task(
                self._run(loop, lane), name="ldp-actor-microbatch"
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
                self._queue.remove(request)
                self._notify()

    async def _admit(
        self,
        prepare: Callable[[], torch.Tensor],
        loop: asyncio.AbstractEventLoop,
        deadline: float | None,
    ) -> _Request:
        while self._pending >= self._capacity and not self._closing:
            self._changed.clear()
            await self._changed.wait()
        self._check_open()
        _check_deadline(deadline, loop.time())
        row = prepare()
        now = loop.time()
        _check_deadline(deadline, now)
        request = _Request(row, now, deadline, loop.create_future())
        self._queue.append(request)
        self._accepted += 1
        self._peak = max(self._peak, self._pending)
        self._idle.clear()
        self._changed.set()
        return request

    async def _submit(
        self, prepare: Callable[[], torch.Tensor], timeout: float | None
    ) -> torch.Tensor:
        loop = self._bind_loop()
        duration = (
            number(timeout, "actor request timeout") if timeout is not None else None
        )
        if duration is not None and duration < 0:
            raise FormatError("actor request timeout must be nonnegative")
        deadline = loop.time() + duration if duration is not None else None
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

        def prepare() -> torch.Tensor:
            row = self.spec.encode(inputs)
            if not all(map(math.isfinite, row)):
                raise FormatError("encoded actor features must be finite")
            return torch.tensor(row, dtype=torch.float64, device="cpu")

        return await self._submit(prepare, timeout)

    async def predict_encoded(
        self, row: torch.Tensor, *, timeout: float | None = None
    ) -> torch.Tensor:
        """Copy and enqueue a finite one-dimensional CPU float64 feature row."""
        if (
            not isinstance(row, torch.Tensor)
            or tuple(row.shape) != (self.spec.input_width,)
            or row.device.type != "cpu"
            or row.dtype != torch.float64
            or row.layout != torch.strided
        ):
            raise FormatError(
                "encoded actor input must be one dense CPU float64 feature row"
            )

        def prepare() -> torch.Tensor:
            snapshot = row.detach().clone()
            finite = (
                all(map(math.isfinite, snapshot.tolist()))
                if self.spec.input_width <= _SMALL_FEATURE_ROW
                else snapshot.isfinite().all().item()
            )
            if not finite:
                raise FormatError("encoded actor features must be finite")
            return snapshot

        return await self._submit(prepare, timeout)

    def _coalescing_cutoff(self, now: float) -> float | None:
        if self._wait is None or self._closing or len(self._queue) >= self._batch_size:
            return None
        cutoff = self._queue[0].enqueued_at + self._wait
        if now >= cutoff or any(
            item.deadline is not None and item.deadline <= cutoff
            for item in self._queue
        ):
            return None
        return cutoff

    async def _take_batch(
        self, loop: asyncio.AbstractEventLoop
    ) -> tuple[_Request, ...]:
        while True:
            self._changed.clear()
            if not self._queue:
                if self._closing:
                    return ()
                await self._changed.wait()
                continue
            cutoff = self._coalescing_cutoff(loop.time())
            if cutoff is not None:
                try:
                    async with asyncio.timeout_at(cutoff):
                        await self._changed.wait()
                except TimeoutError:
                    pass
                continue
            batch: list[_Request] = []
            now = loop.time()
            for _ in range(min(len(self._queue), self._batch_size)):
                request = self._queue.popleft()
                if request.deadline is not None and now >= request.deadline:
                    self._fail(request, TimeoutError("actor request deadline expired"))
                elif not request.result.done():
                    batch.append(request)
            self._active = tuple(batch)
            self._notify()
            if batch:
                return self._active

    async def _run(
        self, loop: asyncio.AbstractEventLoop, lane: ThreadPoolExecutor
    ) -> None:
        try:
            while batch := await self._take_batch(loop):
                self._histogram[len(batch)] += 1
                rows = tuple(request.row for request in batch)
                try:
                    values, calls = await loop.run_in_executor(
                        lane, _infer, self._actor, rows
                    )
                except Exception as cause:
                    values = [_execution_error(cause) for _ in batch]
                    calls = 0
                self._model_calls += calls
                now = loop.time()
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
            self._closing = True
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

    async def drain(self) -> None:
        """Wait until the accepted queue and in-flight computation become idle."""
        self._bind_loop()
        await self._idle.wait()

    async def close(self, *, drain: bool = True) -> None:
        """Stop admission and join the worker, optionally rejecting pending requests."""
        self._bind_loop()
        self._closing = True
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
