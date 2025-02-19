"""Portable completed-case checkpoints for asynchronous workflow evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from ldp.formats import fields
from ldp.values import FormatError, integer

from .evaluation import _check_report_size
from .evaluation_data import MAX_CASES
from .protocol import digest
from .workflow import ToolWorkflowTrace

_SCHEMA = "ldp.tool-workflow-async-checkpoint.v2"


@dataclass(frozen=True, slots=True)
class AsyncWorkflowSuiteCheckpoint:
    episode_fingerprint: str
    workflow_fingerprint: str
    suite_fingerprint: str
    total_cases: int
    cases: tuple[tuple[int, ToolWorkflowTrace], ...]

    def __post_init__(self) -> None:
        integer(self.total_cases, "checkpoint total cases", 1, MAX_CASES)
        indices = tuple(
            integer(index, "checkpoint case index", 0, self.total_cases - 1)
            for index, _ in self.cases
        )
        if indices != tuple(sorted(set(indices))):
            raise FormatError("checkpoint case indices must be unique and ordered")

    @classmethod
    def from_dict(cls, raw: object) -> AsyncWorkflowSuiteCheckpoint:
        value = fields(
            raw,
            "asynchronous workflow checkpoint",
            required={
                "schema",
                "episode_sha256",
                "workflow_sha256",
                "suite_sha256",
                "total_cases",
                "cases",
            },
        )
        if value["schema"] != _SCHEMA:
            raise FormatError(
                f"asynchronous workflow checkpoint schema must be {_SCHEMA!r}"
            )
        total = integer(value["total_cases"], "checkpoint total cases", 1, MAX_CASES)
        cases = value["cases"]
        if not isinstance(cases, list) or len(cases) > total:
            raise FormatError("checkpoint cases must be a bounded array")
        completed = []
        for case in cases:
            row = fields(case, "checkpoint case", required={"index", "trace"})
            index = integer(row["index"], "checkpoint case index", 0, total - 1)
            completed.append((index, ToolWorkflowTrace.from_dict(row["trace"])))
        checkpoint = cls(
            digest(value["episode_sha256"], "workflow episode SHA-256"),
            digest(value["workflow_sha256"], "workflow program SHA-256"),
            digest(value["suite_sha256"], "workflow suite SHA-256"),
            total,
            tuple(completed),
        )
        _check_report_size(checkpoint.to_dict())
        return checkpoint

    @property
    def complete(self) -> bool:
        return len(self.cases) == self.total_cases

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "episode_sha256": self.episode_fingerprint,
            "workflow_sha256": self.workflow_fingerprint,
            "suite_sha256": self.suite_fingerprint,
            "total_cases": self.total_cases,
            "cases": [
                {"index": index, "trace": trace.to_dict()}
                for index, trace in self.cases
            ],
        }
