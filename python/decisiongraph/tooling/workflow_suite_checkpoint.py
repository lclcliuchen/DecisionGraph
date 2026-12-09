"""Portable completed cases and verified attempt prefixes for workflow evaluation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from decisiongraph.formats import fields
from decisiongraph.values import FormatError, integer

from .evaluation import _check_report_size
from .evaluation_data import MAX_CASES
from .protocol import digest
from .workflow import ToolWorkflowTrace
from .workflow_progress import ToolWorkflowProgress

_SCHEMA = "decisiongraph.tool-workflow-async-checkpoint.v2"


def _case_indices(values: Iterable[int], total: int, label: str) -> set[int]:
    indices = tuple(
        integer(index, f"checkpoint {label} index", 0, total - 1) for index in values
    )
    unique = set(indices)
    if indices != tuple(sorted(unique)):
        raise FormatError(f"checkpoint {label} indices must be unique and ordered")
    return unique


@dataclass(frozen=True, slots=True)
class AsyncWorkflowSuiteCheckpoint:
    episode_fingerprint: str
    workflow_fingerprint: str
    suite_fingerprint: str
    total_cases: int
    cases: tuple[tuple[int, ToolWorkflowTrace], ...]
    partial_cases: tuple[tuple[int, ToolWorkflowProgress], ...] = ()

    def __post_init__(self) -> None:
        integer(self.total_cases, "checkpoint total cases", 1, MAX_CASES)
        completed = _case_indices(
            (index for index, _ in self.cases), self.total_cases, "case"
        )
        partial = _case_indices(
            (index for index, _ in self.partial_cases), self.total_cases, "partial case"
        )
        if completed & partial:
            raise FormatError(
                "checkpoint completed and partial case indices must be disjoint"
            )
        if any(
            progress.complete or not progress.attempts or progress.outputs is not None
            for _, progress in self.partial_cases
        ):
            raise FormatError(
                "checkpoint partial cases require nonempty incomplete attempts"
            )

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
            optional={"partial_cases"},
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
        partials = value.get("partial_cases", [])
        if not isinstance(partials, list) or len(partials) > total:
            raise FormatError("checkpoint partial cases must be a bounded array")
        partial = []
        for row in partials:
            value_at_index = fields(
                row, "checkpoint partial case", required={"index", "progress"}
            )
            index = integer(
                value_at_index["index"], "checkpoint partial case index", 0, total - 1
            )
            partial.append((
                index,
                ToolWorkflowProgress.from_dict(value_at_index["progress"]),
            ))
        checkpoint = cls(
            digest(value["episode_sha256"], "workflow episode SHA-256"),
            digest(value["workflow_sha256"], "workflow program SHA-256"),
            digest(value["suite_sha256"], "workflow suite SHA-256"),
            total,
            tuple(completed),
            tuple(partial),
        )
        _check_report_size(checkpoint.to_dict())
        return checkpoint

    @property
    def complete(self) -> bool:
        return len(self.cases) == self.total_cases

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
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
        if self.partial_cases:
            document["partial_cases"] = [
                {"index": index, "progress": progress.to_dict()}
                for index, progress in self.partial_cases
            ]
        return document
