"""Bounded, replay-verified checkpoints for offline tool evaluation suites."""

from __future__ import annotations

from dataclasses import dataclass

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import encode, fields
from decisiongraph.values import FormatError, integer

from .evaluation import (
    EvaluatedCase,
    ToolEvaluation,
    _check_report_size,
    _EvaluationRun,
    _verify_case,
)
from .evaluation_data import BASELINE, MAX_CASES, ToolReplyCache, ToolSuite
from .protocol import digest, token

_SCHEMA = "decisiongraph.tool-evaluation-checkpoint.v2"


@dataclass(frozen=True, slots=True)
class ToolEvaluationCheckpoint:
    """An ordered prefix of evaluated cases bound to its suite and reply cache."""

    suite_id: str
    suite_fingerprint: str
    cache_fingerprint: str
    total_cases: int
    records: tuple[EvaluatedCase, ...]

    @classmethod
    def from_dict(cls, raw: object) -> ToolEvaluationCheckpoint:
        document = fields(
            raw,
            "tool evaluation checkpoint",
            required={
                "schema",
                "suite",
                "suite_sha256",
                "cache_sha256",
                "total_cases",
                "cases",
            },
        )
        if document["schema"] != _SCHEMA:
            raise FormatError(f"tool evaluation checkpoint schema must be {_SCHEMA!r}")
        total = integer(document["total_cases"], "checkpoint total cases", 1, MAX_CASES)
        cases = document["cases"]
        if not isinstance(cases, list) or len(cases) > total:
            raise FormatError("tool evaluation checkpoint must contain a case prefix")
        return cls(
            token(document["suite"], "checkpoint tool suite ID"),
            digest(document["suite_sha256"], "checkpoint suite SHA-256"),
            digest(document["cache_sha256"], "checkpoint reply cache SHA-256"),
            total,
            tuple(EvaluatedCase.from_dict(case) for case in cases),
        )

    @property
    def complete(self) -> bool:
        return len(self.records) == self.total_cases

    def summary(self) -> dict[str, object]:
        return {
            "suite": self.suite_id,
            "suite_sha256": self.suite_fingerprint,
            "evaluated_cases": len(self.records),
            "total_cases": self.total_cases,
            "complete": self.complete,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "suite": self.suite_id,
            "suite_sha256": self.suite_fingerprint,
            "cache_sha256": self.cache_fingerprint,
            "total_cases": self.total_cases,
            "cases": [item.to_dict() for item in self.records],
        }

    def report(self) -> ToolEvaluation:
        """Convert a completed, verified checkpoint to an ordinary evaluation."""
        if not self.complete:
            raise FormatError("tool evaluation checkpoint is incomplete")
        report = ToolEvaluation(
            self.suite_id,
            self.suite_fingerprint,
            self.cache_fingerprint,
            BASELINE,
            self.records,
        )
        _check_report_size(report.to_dict())
        return report


def verify_tool_evaluation_checkpoint(
    suite: ToolSuite, fixtures: ToolReplyCache, checkpoint: ToolEvaluationCheckpoint
) -> None:
    """Prove each saved case against its original inputs and exact cached replies."""
    if (
        checkpoint.suite_id != suite.id
        or checkpoint.suite_fingerprint != suite.fingerprint
        or checkpoint.cache_fingerprint != fixtures.fingerprint
        or checkpoint.total_cases != len(suite.cases)
        or len(checkpoint.records) > checkpoint.total_cases
    ):
        raise ReplayMismatch("tool evaluation checkpoint suite or reply cache differs")
    _check_report_size(checkpoint.to_dict())
    for case, record in zip(suite.cases, checkpoint.records, strict=False):
        _verify_case(case, BASELINE, record.to_dict(), fixtures)


def advance_tool_evaluation(
    suite: ToolSuite,
    fixtures: ToolReplyCache,
    *,
    resume: ToolEvaluationCheckpoint | None = None,
    max_new_cases: int = 1,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> ToolEvaluationCheckpoint:
    """Verify the prefix and evaluate at most the next requested number of cases."""
    limit = integer(max_new_cases, "new evaluation cases", 0, MAX_CASES)
    total = integer(len(suite.cases), "evaluation case count", 1, MAX_CASES)
    run = _EvaluationRun(fixtures, workers=workers, max_in_flight=max_in_flight)
    previous: tuple[EvaluatedCase, ...] = ()
    if resume is not None:
        verify_tool_evaluation_checkpoint(suite, fixtures, resume)
        previous = resume.records
        run.evidence_bytes = sum(len(encode(item.to_dict())) for item in previous)
    start = len(previous)
    fresh = tuple(
        run.records((case, BASELINE) for case in suite.cases[start : start + limit])
    )
    checkpoint = ToolEvaluationCheckpoint(
        suite.id, suite.fingerprint, fixtures.fingerprint, total, previous + fresh
    )
    _check_report_size(checkpoint.to_dict())
    return checkpoint
