"""Compare two local workflow programs on the same ordered task contracts."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, encode, fields
from decisiongraph.values import FormatError

from .episode import ToolEpisode
from .evaluation import ToolMetrics, _check_report_size
from .workflow_data import ToolWorkflow
from .workflow_suite import (
    ToolWorkflowEvaluation,
    ToolWorkflowSuite,
    WorkflowCaseResult,
    evaluate_tool_workflow,
)

_SCHEMA = "decisiongraph.tool-workflow-comparison.v2"


def _changed(matches: Iterable[tuple[bool, bool]]) -> dict[str, int]:
    improved = regressed = unchanged = 0
    for previous, current in matches:
        if previous == current:
            unchanged += 1
        elif current:
            improved += 1
        else:
            regressed += 1
    return {"improved": improved, "regressed": regressed, "unchanged": unchanged}


def _resource_delta(previous: ToolMetrics, current: ToolMetrics) -> dict[str, int]:
    return {
        "model_turns": current.model_turns - previous.model_turns,
        "model_errors": current.model_errors - previous.model_errors,
        "tool_calls": current.tool_calls - previous.tool_calls,
        "tool_errors": current.tool_errors - previous.tool_errors,
    }


def _observation(case: WorkflowCaseResult) -> dict[str, object]:
    result = {
        **case.trace.transcript.summary(),
        "trace_sha256": document_hash(case.trace.to_dict()),
        "matched": case.matched,
        "outcome_matched": case.outcome_matched,
        "calls_matched": case.calls_matched,
    }
    if case.trace.outputs is not None:
        result["outputs"] = dict(case.trace.outputs)
    return result


@dataclass(frozen=True, slots=True)
class ToolWorkflowComparison:
    baseline: ToolWorkflowEvaluation
    candidate: ToolWorkflowEvaluation

    def __post_init__(self) -> None:
        if (
            self.baseline.episode.fingerprint != self.candidate.episode.fingerprint
            or self.baseline.suite.fingerprint != self.candidate.suite.fingerprint
            or tuple(case.case_fingerprint for case in self.baseline.results)
            != tuple(case.case_fingerprint for case in self.candidate.results)
        ):
            raise FormatError(
                "workflow comparison requires the same ordered task contracts"
            )

    def summary(self) -> dict[str, object]:
        paired = tuple(zip(self.baseline.results, self.candidate.results, strict=True))
        return {
            "suite": self.baseline.suite.id,
            "cases": len(paired),
            "baseline": self.baseline.summary(),
            "candidate": self.candidate.summary(),
            "task_matches": _changed(
                (before.matched, after.matched) for before, after in paired
            ),
            "outcomes": _changed(
                (before.outcome_matched, after.outcome_matched)
                for before, after in paired
            ),
            "call_sequences": _changed(
                (before.calls_matched, after.calls_matched) for before, after in paired
            ),
            "resource_delta": _resource_delta(
                self.baseline.metrics(), self.candidate.metrics()
            ),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "episode_sha256": self.baseline.episode.fingerprint,
            "suite_sha256": self.baseline.suite.fingerprint,
            "baseline_workflow_sha256": self.baseline.workflow.fingerprint,
            "candidate_workflow_sha256": self.candidate.workflow.fingerprint,
            "summary": self.summary(),
            "cases": [
                {
                    "case_sha256": before.case_fingerprint,
                    "baseline": _observation(before),
                    "candidate": _observation(after),
                }
                for before, after in zip(
                    self.baseline.results, self.candidate.results, strict=True
                )
            ],
        }


def compare_tool_workflows(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidate: ToolWorkflow,
    suite: ToolWorkflowSuite,
) -> ToolWorkflowComparison:
    """Measure changes per task using the same inputs, tools, and stopping limits."""
    before = evaluate_tool_workflow(episode, baseline, suite)
    after = (
        before
        if candidate.fingerprint == baseline.fingerprint
        else evaluate_tool_workflow(episode, candidate, suite)
    )
    comparison = ToolWorkflowComparison(before, after)
    _check_report_size(comparison.to_dict())
    return comparison


def verify_tool_workflow_comparison(
    episode: ToolEpisode,
    baseline: ToolWorkflow,
    candidate: ToolWorkflow,
    suite: ToolWorkflowSuite,
    raw: object,
) -> ToolWorkflowComparison:
    """Replay both programs and verify each paired observation and summary count."""
    value = fields(
        raw,
        "workflow comparison",
        required={
            "schema",
            "episode_sha256",
            "suite_sha256",
            "baseline_workflow_sha256",
            "candidate_workflow_sha256",
            "summary",
            "cases",
        },
    )
    if value["schema"] != _SCHEMA:
        raise FormatError(f"workflow comparison schema must be {_SCHEMA!r}")
    if (
        value["episode_sha256"] != episode.fingerprint
        or value["suite_sha256"] != suite.fingerprint
        or value["baseline_workflow_sha256"] != baseline.fingerprint
        or value["candidate_workflow_sha256"] != candidate.fingerprint
    ):
        raise ReplayMismatchError("workflow comparison inputs differ")
    comparison = compare_tool_workflows(episode, baseline, candidate, suite)
    if encode(value) != encode(comparison.to_dict()):
        raise ReplayMismatchError(
            "workflow comparison differs from deterministic replay"
        )
    return comparison
