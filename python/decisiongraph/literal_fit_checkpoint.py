"""Store deterministic literal-fitting progress at accepted updates."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

from .experiment import ReplayMismatchError
from .formats import document_hash, encode, fields
from .literal_fit import (
    _MAX_ITERATIONS,
    LiteralFitReport,
    LiteralFitStop,
    _finished_report,
    _FitProblem,
    _FitRun,
    _prepare,
)
from .literal_fit_objective import _BINARY_LOG_LOSS, _WEIGHTED_OUTPUT_LOSS
from .records import _SHA256, Case
from .values import FormatError, integer, number

_SCHEMA = "decisiongraph.literal-fit-checkpoint.v2"
_METRICS = {"mean_squared_error", "huber_loss", _BINARY_LOG_LOSS, _WEIGHTED_OUTPUT_LOSS}


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise FormatError(f"literal fit {label} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True)
class LiteralFitCheckpoint:
    """A verified prefix bound to the source graph, training cases and settings."""

    binding_fingerprint: str
    baseline_fingerprint: str
    update_fingerprints: tuple[str, ...]
    metric: str
    selected_loss: float
    stop: LiteralFitStop | None

    @classmethod
    def from_dict(cls, raw: object) -> LiteralFitCheckpoint:
        document = fields(
            raw,
            "literal fit checkpoint",
            required={
                "schema",
                "binding_sha256",
                "baseline_sha256",
                "updates",
                "metric",
                "loss",
                "stop_reason",
            },
        )
        if document["schema"] != _SCHEMA:
            raise FormatError(f"literal fit checkpoint schema must be {_SCHEMA!r}")
        updates = document["updates"]
        if not isinstance(updates, list) or len(updates) > _MAX_ITERATIONS:
            raise FormatError("literal fit checkpoint updates must be a bounded array")
        metric = document["metric"]
        if not isinstance(metric, str) or metric not in _METRICS:
            raise FormatError("literal fit checkpoint has an unknown loss metric")
        loss = number(document["loss"], "literal fit checkpoint loss")
        if loss < 0:
            raise FormatError("literal fit checkpoint loss must be nonnegative")
        stop = document["stop_reason"]
        try:
            reason = LiteralFitStop(stop) if stop is not None else None
        except ValueError as error:
            raise FormatError(
                "literal fit checkpoint has an unknown stopping reason"
            ) from error
        return cls(
            _digest(document["binding_sha256"], "binding SHA-256"),
            _digest(document["baseline_sha256"], "baseline SHA-256"),
            tuple(_digest(value, "update SHA-256") for value in updates),
            metric,
            loss,
            reason,
        )

    @property
    def complete(self) -> bool:
        return self.stop is not None

    def summary(self) -> dict[str, object]:
        return {
            "binding_sha256": self.binding_fingerprint,
            "completed_updates": len(self.update_fingerprints),
            self.metric: self.selected_loss,
            "stop_reason": self.stop,
            "complete": self.complete,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "binding_sha256": self.binding_fingerprint,
            "baseline_sha256": self.baseline_fingerprint,
            "updates": list(self.update_fingerprints),
            "metric": self.metric,
            "loss": self.selected_loss,
            "stop_reason": self.stop,
        }


def _binding(problem: _FitProblem) -> str:
    return document_hash({
        "schema": _SCHEMA,
        "graph_sha256": problem.graph.fingerprint,
        "training_sha256": problem.training.fingerprint,
        "settings": problem.settings.to_dict(),
    })


def _restore(
    problem: _FitProblem, binding: str, saved: LiteralFitCheckpoint | None
) -> _FitRun:
    if saved is not None and (
        saved.binding_fingerprint != binding
        or len(saved.update_fingerprints) > problem.settings.iterations
    ):
        raise ReplayMismatchError("literal fit checkpoint inputs differ")
    run = _FitRun(problem)
    if saved is None:
        return run
    if document_hash(run.baseline.to_dict()) != saved.baseline_fingerprint:
        raise ReplayMismatchError("literal fit checkpoint baseline differs")
    for expected in saved.update_fingerprints:
        next_point = run.advance()
        if next_point is None or document_hash(next_point.to_dict()) != expected:
            raise ReplayMismatchError("literal fit checkpoint update differs")
    if saved.stop is LiteralFitStop.NO_IMPROVEMENT and run.stop is None:
        run.advance()
    if (
        len(run.updates) != len(saved.update_fingerprints)
        or saved.stop != run.stop
        or saved.metric != run.current.metric
        or encode(saved.selected_loss) != encode(run.current.loss)
    ):
        raise ReplayMismatchError("literal fit checkpoint progress differs")
    return run


def _snapshot(
    run: _FitRun, binding: str, baseline: str, digests: Sequence[str]
) -> LiteralFitCheckpoint:
    return LiteralFitCheckpoint(
        binding,
        baseline,
        tuple(digests),
        run.current.metric,
        run.current.loss,
        run.stop,
    )


def iter_literal_fit(
    graph: object,
    training: Iterable[Case],
    settings: object,
    *,
    resume: LiteralFitCheckpoint | None = None,
    max_new_updates: int = 1,
) -> Iterator[LiteralFitCheckpoint]:
    """Verify prior updates and yield progress after each new accepted update."""
    remaining = integer(max_new_updates, "new literal fit updates", 0, _MAX_ITERATIONS)
    problem = _prepare(graph, training, settings, None)
    binding = _binding(problem)
    run = _restore(problem, binding, resume)
    baseline = document_hash(run.baseline.to_dict())
    digests = list(resume.update_fingerprints) if resume is not None else []
    if remaining == 0 or run.stop is not None:
        yield _snapshot(run, binding, baseline, digests)
        return
    for _ in range(remaining):
        if (point := run.advance()) is not None:
            digests.append(document_hash(point.to_dict()))
        yield _snapshot(run, binding, baseline, digests)
        if run.stop is not None:
            return


def complete_literal_fit(
    graph: object,
    training: Iterable[Case],
    settings: object,
    checkpoint: LiteralFitCheckpoint,
    *,
    holdout: Iterable[Case] | None = None,
) -> LiteralFitReport:
    """Verify a completed training checkpoint and score its frozen fitted graph."""
    if not checkpoint.complete:
        raise FormatError("literal fit checkpoint is incomplete")
    problem = _prepare(graph, training, settings, holdout)
    run = _restore(problem, _binding(problem), checkpoint)
    return _finished_report(run)
