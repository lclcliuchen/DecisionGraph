"""Checkpoint all the observed attempts of an ordered local workflow suite."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import fields
from decisiongraph.values import FormatError, integer

from .episode import MAX_MODEL_TURNS, ToolEpisode
from .evaluation import _check_report_size
from .evaluation_data import MAX_CASES
from .protocol import digest
from .workflow_data import ToolWorkflow
from .workflow_progress import (
    ToolWorkflowProgress,
    iter_tool_workflow,
    verify_tool_workflow_progress,
)
from .workflow_suite import (
    ToolWorkflowEvaluation,
    ToolWorkflowSuite,
    _bind_cases,
    _case_result,
)

_SCHEMA = "decisiongraph.tool-workflow-suite-progress.v2"
MAX_SUITE_ATTEMPTS = MAX_CASES * MAX_MODEL_TURNS


@dataclass(frozen=True, slots=True)
class ToolWorkflowSuiteProgress:
    suite_fingerprint: str
    episode_fingerprint: str
    workflow_fingerprint: str
    total_cases: int
    cases: tuple[ToolWorkflowProgress, ...]

    @classmethod
    def from_dict(cls, raw: object) -> ToolWorkflowSuiteProgress:
        value = fields(
            raw,
            "workflow suite checkpoint",
            required={
                "schema",
                "suite_sha256",
                "episode_sha256",
                "workflow_sha256",
                "total_cases",
                "cases",
            },
        )
        if value["schema"] != _SCHEMA:
            raise FormatError(f"workflow suite checkpoint schema must be {_SCHEMA!r}")
        total = integer(value["total_cases"], "checkpoint total cases", 1, MAX_CASES)
        cases = value["cases"]
        if not isinstance(cases, list) or len(cases) > total:
            raise FormatError(
                "workflow suite checkpoint must contain an ordered case prefix"
            )
        parsed = tuple(ToolWorkflowProgress.from_dict(case) for case in cases)
        if any(not case.complete for case in parsed[:-1]):
            raise FormatError("only the last saved workflow case can be incomplete")
        return cls(
            digest(value["suite_sha256"], "workflow suite SHA-256"),
            digest(value["episode_sha256"], "workflow base episode SHA-256"),
            digest(value["workflow_sha256"], "workflow program SHA-256"),
            total,
            parsed,
        )

    @property
    def complete(self) -> bool:
        return len(self.cases) == self.total_cases and all(
            case.complete for case in self.cases
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "suite_sha256": self.suite_fingerprint,
            "episode_sha256": self.episode_fingerprint,
            "workflow_sha256": self.workflow_fingerprint,
            "total_cases": self.total_cases,
            "cases": [case.to_dict() for case in self.cases],
        }

    def summary(self) -> dict[str, object]:
        return {
            "suite_sha256": self.suite_fingerprint,
            "total_cases": self.total_cases,
            "completed_cases": sum(case.complete for case in self.cases),
            "attempts": sum(len(case.attempts) for case in self.cases),
            "complete": self.complete,
        }


def _verify_binding(
    expected: ToolWorkflowSuiteProgress, saved: ToolWorkflowSuiteProgress
) -> None:
    if replace(saved, cases=()) != expected:
        raise ReplayMismatchError("workflow suite checkpoint inputs differ")
    if len(saved.cases) > saved.total_cases or any(
        not case.complete for case in saved.cases[:-1]
    ):
        raise ReplayMismatchError(
            "workflow suite checkpoint is not a valid ordered prefix"
        )
    _check_report_size(saved.to_dict())


def iter_tool_workflow_suite(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    *,
    resume: ToolWorkflowSuiteProgress | None = None,
    max_new_attempts: int = 1,
) -> Iterator[ToolWorkflowSuiteProgress]:
    """Replay the saved prefix and yield an updated checkpoint after each new attempt."""
    remaining = integer(
        max_new_attempts, "new workflow suite attempts", 0, MAX_SUITE_ATTEMPTS
    )
    total = integer(len(suite.cases), "workflow suite cases", 1, MAX_CASES)
    header = ToolWorkflowSuiteProgress(
        suite.fingerprint, episode.fingerprint, workflow.fingerprint, total, ()
    )
    prepared = _bind_cases(episode, workflow, suite)
    saved = resume.cases if resume is not None else ()
    if resume is not None:
        _verify_binding(header, resume)
        for bound, case in zip(prepared, saved, strict=False):
            if case.complete or remaining == 0:
                verify_tool_workflow_progress(bound, case)

    if remaining == 0 or (resume is not None and resume.complete):
        yield resume if resume is not None else header
        return

    partial = None
    if saved and not saved[-1].complete:
        saved, partial = saved[:-1], saved[-1]

    for bound in prepared[len(saved) :]:
        count = len(partial.attempts) if partial is not None else 0
        for case in iter_tool_workflow(
            bound, resume=partial, max_new_attempts=min(remaining, MAX_MODEL_TURNS)
        ):
            remaining -= len(case.attempts) - count
            count = len(case.attempts)
            checkpoint = replace(header, cases=(*saved, case))
            _check_report_size(checkpoint.to_dict())
            yield checkpoint
            if remaining == 0:
                return
            if case.complete:
                saved = checkpoint.cases
        partial = None


def verify_tool_workflow_suite_progress(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    progress: ToolWorkflowSuiteProgress,
) -> None:
    """Verify saved observations with no new attempts."""
    next(
        iter_tool_workflow_suite(
            episode, workflow, suite, resume=progress, max_new_attempts=0
        )
    )


def complete_tool_workflow_suite(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    progress: ToolWorkflowSuiteProgress,
) -> ToolWorkflowEvaluation:
    """Grade a completed checkpoint after independently replaying its saved cases."""
    verify_tool_workflow_suite_progress(episode, workflow, suite, progress)
    if not progress.complete:
        raise FormatError("workflow suite checkpoint is incomplete")
    results = tuple(
        _case_result(case, record.trace())
        for case, record in zip(suite.cases, progress.cases, strict=True)
    )
    report = ToolWorkflowEvaluation(suite, episode, workflow, results)
    _check_report_size(report.to_dict())
    return report
