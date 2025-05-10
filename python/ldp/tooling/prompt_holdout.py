"""Review paired holdout observations from a verified prompt search."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import repeat, starmap

from ldp.decision import DecisionGraph
from ldp.experiment import ReplayMismatchError
from ldp.formats import document_hash, encode, fields
from ldp.records import Trace
from ldp.values import FormatError, number

from .episode import StopReason
from .evaluation import (
    EvaluatedCase,
    ToolEvaluation,
    ToolMetrics,
    _check_report_size,
    _final_answer,
    verify_tool_prompt_search,
)
from .evaluation_data import PromptSearchSettings, ToolCase, ToolReplyCache, ToolSuite
from .json_answer import JsonAnswerContract, JsonAnswerMismatch
from .prompt_objective import PromptUtility, verify_tool_prompt_optimization
from .tool_expectations import WorkflowCallMismatch, _first_tool_mismatch
from .workflow_comparison import _changed, _resource_delta

_SCHEMA = "ldp.tool-prompt-holdout-review.v2"


@dataclass(frozen=True, slots=True)
class PromptHoldoutObservation:
    """The verified response and case outcome for one prompt."""

    trace_fingerprint: str
    stop_reason: StopReason
    matched: bool
    answer: str | None
    answer_matched: bool
    calls_matched: bool | None
    call_mismatch: WorkflowCallMismatch | None
    metrics: ToolMetrics
    objective: Trace | None
    json_mismatch: JsonAnswerMismatch | None = None

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "trace_sha256": self.trace_fingerprint,
            "stop_reason": self.stop_reason,
            "matched": self.matched,
            "answer": self.answer,
            "answer_matched": self.answer_matched,
            "calls_matched": self.calls_matched,
            "call_mismatch": self.call_mismatch.to_dict()
            if self.call_mismatch
            else None,
            "model_turns": self.metrics.model_turns,
            "model_errors": self.metrics.model_errors,
            "tool_calls": self.metrics.tool_calls,
            "tool_errors": self.metrics.tool_errors,
            "objective": _objective_evidence(self.objective)
            if self.objective
            else None,
        }
        if self.json_mismatch is not None:
            document["json_answer_mismatch"] = self.json_mismatch.to_dict()
        return document


def _objective_evidence(trace: Trace) -> dict[str, object]:
    outputs = trace.evaluation.outputs
    return {
        "trace_sha256": document_hash(trace.to_dict()),
        "utility": number(outputs["utility"], "case utility"),
        "eligible": outputs.get("eligible", True),
    }


def _observe(
    case: ToolCase, record: EvaluatedCase, objective: Trace | None
) -> PromptHoldoutObservation:
    trace = record.transcript
    answer = _final_answer(trace)
    json_mismatch = (
        case.json_answer.first_mismatch(answer) if case.json_answer else None
    )
    contract = case.call_contract
    mismatch = None if contract is None else _first_tool_mismatch(contract, trace)
    return PromptHoldoutObservation(
        document_hash(trace.to_dict()),
        trace.stop_reason,
        record.matched,
        answer,
        json_mismatch is None if case.json_answer else case.answer_matches(answer),
        None if contract is None else mismatch is None,
        mismatch,
        ToolMetrics.measure((record,)),
        objective,
        json_mismatch,
    )


def _observations(
    suite: ToolSuite, report: ToolEvaluation, scores: PromptUtility | None
) -> tuple[PromptHoldoutObservation, ...]:
    traces = repeat(None, len(suite.cases)) if scores is None else iter(scores.traces)
    return tuple(
        starmap(_observe, zip(suite.cases, report.records, traces, strict=True))
    )


@dataclass(frozen=True, slots=True)
class PromptHoldoutCase:
    case_id: str
    case_fingerprint: str
    expected_answer: str | None
    baseline: PromptHoldoutObservation
    candidate: PromptHoldoutObservation | None
    json_answer: JsonAnswerContract | None = None

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "id": self.case_id,
            "case_sha256": self.case_fingerprint,
            "expected_answer": self.expected_answer,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict() if self.candidate else None,
        }
        if self.json_answer is not None:
            document.update(self.json_answer.to_dict())
        return document


@dataclass(frozen=True, slots=True)
class ToolPromptHoldoutReview:
    suite_fingerprint: str
    source_fingerprint: str
    graph_fingerprint: str | None
    selected_id: str
    baseline_metrics: ToolMetrics
    candidate_metrics: ToolMetrics | None
    cases: tuple[PromptHoldoutCase, ...]

    def summary(self) -> dict[str, object]:
        paired = [
            (row.baseline, row.candidate)
            for row in self.cases
            if row.candidate is not None
        ]
        return {
            "selected": self.selected_id,
            "cases": len(self.cases),
            "paired_cases": len(paired),
            "matches": _changed(
                (before.matched, after.matched) for before, after in paired
            ),
            "answers": _changed(
                (before.answer_matched, after.answer_matched)
                for before, after in paired
            ),
            "tool_contracts": _changed(
                (before.calls_matched, after.calls_matched)
                for before, after in paired
                if before.calls_matched is not None and after.calls_matched is not None
            ),
            "resources_delta": (
                _resource_delta(self.baseline_metrics, self.candidate_metrics)
                if self.candidate_metrics is not None
                else None
            ),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "holdout_sha256": self.suite_fingerprint,
            "source_report_sha256": self.source_fingerprint,
            "graph_sha256": self.graph_fingerprint,
            "summary": self.summary(),
            "cases": [case.to_dict() for case in self.cases],
        }


def review_tool_prompt_holdout(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    raw_report: object,
    *,
    objective: DecisionGraph | None = None,
) -> ToolPromptHoldoutReview:
    """Verify the source and explain held-out changes for the frozen choice."""
    scores: tuple[PromptUtility, ...] = ()
    if objective is None:
        search = verify_tool_prompt_search(
            settings, training, holdout, raw_report, fixtures=fixtures
        )
        source = search.to_dict()
    else:
        optimized = verify_tool_prompt_optimization(
            objective, settings, training, holdout, fixtures, raw_report
        )
        search = optimized.search
        source = optimized.to_dict()
        scores = optimized.heldout
    baseline = search.heldout[0]
    candidate = search.heldout[1] if len(search.heldout) > 1 else None
    baseline_rows = _observations(holdout, baseline, scores[0] if scores else None)
    candidate_rows = (
        repeat(None, len(holdout.cases))
        if candidate is None
        else iter(_observations(holdout, candidate, scores[1] if scores else None))
    )
    cases = tuple(
        PromptHoldoutCase(
            case.episode.id,
            case.fingerprint,
            case.expected_final,
            before,
            after,
            case.json_answer,
        )
        for case, before, after in zip(
            holdout.cases, baseline_rows, candidate_rows, strict=True
        )
    )
    review = ToolPromptHoldoutReview(
        holdout.fingerprint,
        document_hash(source),
        objective.fingerprint if objective is not None else None,
        search.selected_id,
        baseline.metrics,
        candidate.metrics if candidate is not None else None,
        cases,
    )
    _check_report_size(review.to_dict())
    return review


def verify_tool_prompt_holdout_review(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    raw_report: object,
    raw_review: object,
    *,
    objective: DecisionGraph | None = None,
) -> ToolPromptHoldoutReview:
    """Replay the same review and reject any changed pair or source binding."""
    document = fields(
        raw_review,
        "prompt holdout review",
        required={
            "schema",
            "holdout_sha256",
            "source_report_sha256",
            "graph_sha256",
            "summary",
            "cases",
        },
    )
    if document["schema"] != _SCHEMA:
        raise FormatError(f"prompt holdout review schema must be {_SCHEMA!r}")
    _check_report_size(document)
    computed = review_tool_prompt_holdout(
        settings, training, holdout, fixtures, raw_report, objective=objective
    )
    if encode(document) != encode(computed.to_dict()):
        raise ReplayMismatchError(
            "prompt holdout review differs from verified source observations"
        )
    return computed
