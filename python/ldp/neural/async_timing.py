"""Bounded aggregate timing for the asynchronous actor worker."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

DispatchReason = Literal["ready", "immediate", "window", "deadline", "close"]


@dataclass(frozen=True, slots=True)
class BatchTimingStats:
    """Dispatched-row waits and finished-batch service times in seconds."""

    dispatches_by_reason: tuple[tuple[DispatchReason, int], ...]
    dispatched_rows: int
    finished_batches: int
    mean_queue_wait_seconds: float | None
    max_queue_wait_seconds: float | None
    mean_service_seconds: float | None
    max_service_seconds: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "dispatches_by_reason": dict(self.dispatches_by_reason),
            "dispatched_rows": self.dispatched_rows,
            "finished_batches": self.finished_batches,
            "mean_queue_wait_seconds": self.mean_queue_wait_seconds,
            "max_queue_wait_seconds": self.max_queue_wait_seconds,
            "mean_service_seconds": self.mean_service_seconds,
            "max_service_seconds": self.max_service_seconds,
        }


class BatchTiming:
    """Accumulate observed times without retaining per-row data."""

    def __init__(self) -> None:
        self._reasons: Counter[DispatchReason] = Counter()
        self._rows = self._finished = 0
        self._queue_total = self._queue_max = 0.0
        self._service_total = self._service_max = 0.0

    def dispatch(
        self, reason: DispatchReason, admitted: Iterable[float], now: float
    ) -> None:
        self._reasons[reason] += 1
        for instant in admitted:
            wait = now - instant
            self._rows += 1
            self._queue_total += wait
            self._queue_max = max(self._queue_max, wait)

    def finish(self, seconds: float) -> None:
        self._finished += 1
        self._service_total += seconds
        self._service_max = max(self._service_max, seconds)

    def snapshot(self) -> BatchTimingStats:
        return BatchTimingStats(
            tuple(sorted(self._reasons.items())),
            self._rows,
            self._finished,
            self._queue_total / self._rows if self._rows else None,
            self._queue_max if self._rows else None,
            self._service_total / self._finished if self._finished else None,
            self._service_max if self._finished else None,
        )
