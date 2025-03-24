"""Evaluate local workflows on bounded cases with expected tool outcomes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import MappingProxyType

from ldp.experiment import ReplayMismatchError, _matches_expected
from ldp.formats import document_hash, encode, fields
from ldp.values import FormatError, Value, integer, kind_of, number, scalar_fields

from .episode import StopReason, ToolEpisode
from .evaluation import (
    _MAX_REPORT_BYTES,
    EvaluatedCase,
    ToolMetrics,
    _check_report_size,
)
from .evaluation_data import MAX_CASES
from .protocol import (
    MAX_EPISODE_TOOL_CALLS,
    MAX_MESSAGE_BYTES,
    bounded_text,
    token,
)
from .tool_expectations import ExpectedToolResult, _first_tool_mismatch
from .workflow import (
    BoundToolWorkflow,
    ToolWorkflowTrace,
    bind_tool_workflow,
    run_tool_workflow,
)
from .workflow_data import ToolWorkflow, _output_values

_SUITE_SCHEMA = "ldp.tool-workflow-suite.v2"
_REPORT_SCHEMA = "ldp.tool-workflow-suite-report.v2"


@dataclass(frozen=True, slots=True)
class _OutputTolerance:
    abs_tol: float = 0.0
    rel_tol: float = 0.0

    @classmethod
    def from_dict(cls, raw: object) -> _OutputTolerance:
        limits = fields(
            raw,
            "workflow numeric tolerance",
            required=set(),
            optional={"abs_tol", "rel_tol"},
        )
        absolute = number(
            limits.get("abs_tol", 0), "absolute workflow output tolerance"
        )
        relative = number(
            limits.get("rel_tol", 0), "relative workflow output tolerance"
        )
        if absolute < 0 or relative < 0:
            raise FormatError("workflow output tolerances must be nonnegative")
        return cls(absolute, relative)

    def to_dict(self) -> dict[str, float]:
        return {"abs_tol": self.abs_tol, "rel_tol": self.rel_tol}


_EXACT = _OutputTolerance()


def _output_tolerances(
    raw: object, expected: Mapping[str, Value] | None
) -> Mapping[str, _OutputTolerance]:
    numeric_outputs = {
        name for name, value in (expected or {}).items() if isinstance(value, float)
    }
    limits = fields(
        raw,
        "workflow tolerances for numeric outputs",
        required=set(),
        optional=numeric_outputs,
    )
    return MappingProxyType({
        name: _OutputTolerance.from_dict(item) for name, item in limits.items()
    })


@dataclass(frozen=True, slots=True)
class WorkflowCase:
    id: str
    inputs: Mapping[str, Value]
    expected_stop: StopReason
    expected_final: str | None
    expected_calls: tuple[ExpectedToolResult, ...]
    expected_outputs: Mapping[str, Value] | None = None
    output_tolerances: Mapping[str, _OutputTolerance] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @classmethod
    def from_dict(cls, raw: object) -> WorkflowCase:
        value = fields(
            raw,
            "workflow task case",
            required={"id", "inputs", "expected_calls"},
            optional={
                "expected_stop",
                "expected_final",
                "expected_outputs",
                "output_tolerances",
            },
        )
        try:
            stop = StopReason(value.get("expected_stop", StopReason.COMPLETED))
        except ValueError as error:
            raise FormatError("unknown expected workflow stopping reason") from error
        expects_answer = "expected_final" in value or "expected_outputs" in value
        if (stop is StopReason.COMPLETED) != expects_answer:
            raise FormatError(
                "a workflow case expects final text or typed outputs when it requires completion"
            )
        answer = (
            bounded_text(
                value["expected_final"],
                "expected workflow answer",
                MAX_MESSAGE_BYTES,
                nonempty=True,
            )
            if "expected_final" in value
            else None
        )
        calls = value["expected_calls"]
        if not isinstance(calls, list) or len(calls) > MAX_EPISODE_TOOL_CALLS:
            raise FormatError("expected workflow calls must be a bounded array")
        outputs = (
            _output_values(value["expected_outputs"], "expected workflow outputs")
            if "expected_outputs" in value
            else None
        )
        return cls(
            token(value["id"], "workflow case ID"),
            scalar_fields(value["inputs"], "workflow case inputs"),
            stop,
            answer,
            tuple(ExpectedToolResult.from_dict(item) for item in calls),
            outputs,
            _output_tolerances(value.get("output_tolerances", {}), outputs),
        )

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "id": self.id,
            "inputs": dict(self.inputs),
            "expected_stop": self.expected_stop,
            "expected_calls": [item.to_dict() for item in self.expected_calls],
        }
        if self.expected_final is not None:
            document["expected_final"] = self.expected_final
        if self.expected_outputs is not None:
            document["expected_outputs"] = dict(self.expected_outputs)
        if self.output_tolerances:
            document["output_tolerances"] = {
                name: limit.to_dict() for name, limit in self.output_tolerances.items()
            }
        return document

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class ToolWorkflowSuite:
    id: str
    cases: tuple[WorkflowCase, ...]

    @classmethod
    def from_dict(cls, raw: object) -> ToolWorkflowSuite:
        value = fields(raw, "tool workflow suite", required={"schema", "id", "cases"})
        if value["schema"] != _SUITE_SCHEMA:
            raise FormatError(f"tool workflow suite schema must be {_SUITE_SCHEMA!r}")
        raw_cases = value["cases"]
        if not isinstance(raw_cases, list) or not 1 <= len(raw_cases) <= MAX_CASES:
            raise FormatError(f"tool workflow suite must have 1 to {MAX_CASES} cases")
        cases = tuple(WorkflowCase.from_dict(item) for item in raw_cases)
        if len({case.id for case in cases}) != len(cases):
            raise FormatError("tool workflow case IDs must be unique")
        return cls(token(value["id"], "tool workflow suite ID"), cases)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SUITE_SCHEMA,
            "id": self.id,
            "cases": [case.to_dict() for case in self.cases],
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class WorkflowCaseResult:
    case_fingerprint: str
    trace: ToolWorkflowTrace
    outcome_matched: bool
    calls_matched: bool

    @property
    def matched(self) -> bool:
        return self.outcome_matched and self.calls_matched

    def _as_evaluated_case(self) -> EvaluatedCase:
        return EvaluatedCase(self.case_fingerprint, self.trace.transcript, self.matched)

    def to_dict(self) -> dict[str, object]:
        return {
            "case_sha256": self.case_fingerprint,
            "outcome_matched": self.outcome_matched,
            "calls_matched": self.calls_matched,
            "matched": self.matched,
            "workflow_trace": self.trace.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ToolWorkflowEvaluation:
    suite: ToolWorkflowSuite
    episode: ToolEpisode
    workflow: ToolWorkflow
    results: tuple[WorkflowCaseResult, ...]

    def metrics(self) -> ToolMetrics:
        return ToolMetrics.measure(
            tuple(item._as_evaluated_case() for item in self.results)
        )

    def summary(self) -> dict[str, object]:
        return {
            "suite": self.suite.id,
            **self.metrics().to_dict(),
            "outcomes_matched": sum(item.outcome_matched for item in self.results),
            "call_sequences_matched": sum(item.calls_matched for item in self.results),
            "reserved_model_turns": len(self.suite.cases)
            * self.episode.limits.model_turns,
            "reserved_tool_calls": len(self.suite.cases)
            * self.episode.limits.tool_calls,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "suite_sha256": self.suite.fingerprint,
            "episode_sha256": self.episode.fingerprint,
            "workflow_sha256": self.workflow.fingerprint,
            "summary": self.summary(),
            "cases": [item.to_dict() for item in self.results],
        }


class WorkflowOutcomeIssue(StrEnum):
    STOP_REASON = "stop_reason"
    FINAL_TEXT = "final_text"
    MISSING_OUTPUT = "missing_output"
    OUTPUT_TYPE = "output_type"
    OUTPUT_VALUE = "output_value"


@dataclass(frozen=True, slots=True)
class WorkflowOutcomeMismatch:
    issue: WorkflowOutcomeIssue
    expected: Value
    actual: Value | None
    output: str | None = None
    tolerance: _OutputTolerance | None = None

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "issue": self.issue,
            "expected": self.expected,
            "actual": self.actual,
        }
        if self.output is not None:
            document["output"] = self.output
        if self.tolerance is not None:
            document["tolerance"] = self.tolerance.to_dict()
        return document


def _outcome_mismatches(
    case: WorkflowCase, trace: ToolWorkflowTrace
) -> Iterator[WorkflowOutcomeMismatch]:
    transcript = trace.transcript
    if transcript.stop_reason is not case.expected_stop:
        yield WorkflowOutcomeMismatch(
            WorkflowOutcomeIssue.STOP_REASON, case.expected_stop, transcript.stop_reason
        )
        return
    if case.expected_final is not None:
        final = transcript.attempts[-1].reply if transcript.attempts else None
        text = final.content if final is not None else None
        if text != case.expected_final:
            yield WorkflowOutcomeMismatch(
                WorkflowOutcomeIssue.FINAL_TEXT, case.expected_final, text
            )
    yield from _output_mismatches(case, trace.outputs or {})


def _output_mismatches(
    case: WorkflowCase, outputs: Mapping[str, Value]
) -> Iterator[WorkflowOutcomeMismatch]:
    for name, value in sorted((case.expected_outputs or {}).items()):
        actual = outputs.get(name)
        tolerance = case.output_tolerances.get(name, _EXACT)
        if actual is None:
            yield WorkflowOutcomeMismatch(
                WorkflowOutcomeIssue.MISSING_OUTPUT, value, None, name
            )
        elif kind_of(actual) is not kind_of(value):
            yield WorkflowOutcomeMismatch(
                WorkflowOutcomeIssue.OUTPUT_TYPE, value, actual, name
            )
        elif not _matches_expected(
            actual,
            value,
            abs_tol=tolerance.abs_tol,
            rel_tol=tolerance.rel_tol,
        ):
            yield WorkflowOutcomeMismatch(
                WorkflowOutcomeIssue.OUTPUT_VALUE,
                value,
                actual,
                name,
                tolerance if isinstance(value, float) else None,
            )


def _case_result(case: WorkflowCase, trace: ToolWorkflowTrace) -> WorkflowCaseResult:
    outcome = next(_outcome_mismatches(case, trace), None) is None
    calls = _first_tool_mismatch(case.expected_calls, trace.transcript) is None
    return WorkflowCaseResult(case.fingerprint, trace, outcome, calls)


def _bind_cases(
    episode: ToolEpisode, workflow: ToolWorkflow, suite: ToolWorkflowSuite
) -> tuple[BoundToolWorkflow, ...]:
    total = integer(len(suite.cases), "workflow suite cases", 1, MAX_CASES)
    if len({case.id for case in suite.cases}) != total:
        raise FormatError("tool workflow case IDs must be unique")
    return tuple(
        bind_tool_workflow(replace(episode, id=case.id), workflow, dict(case.inputs))
        for case in suite.cases
    )


def evaluate_tool_workflow(
    episode: ToolEpisode, workflow: ToolWorkflow, suite: ToolWorkflowSuite
) -> ToolWorkflowEvaluation:
    """Execute each task with its real local tools and check the expected outcomes."""
    prepared = _bind_cases(episode, workflow, suite)
    results = []
    size = 0
    for case, bound in zip(suite.cases, prepared, strict=True):
        observed = _case_result(case, run_tool_workflow(bound))
        size = _evaluation_size(size, observed)
        results.append(observed)
    report = ToolWorkflowEvaluation(suite, episode, workflow, tuple(results))
    _check_report_size(report.to_dict())
    return report


def _evaluation_size(size: int, observed: WorkflowCaseResult) -> int:
    accumulated = size + len(encode(observed.to_dict()))
    if accumulated > _MAX_REPORT_BYTES:
        raise FormatError("tool workflow evaluation exceeds its report size limit")
    return accumulated


def verify_tool_workflow_evaluation(
    episode: ToolEpisode, workflow: ToolWorkflow, suite: ToolWorkflowSuite, raw: object
) -> ToolWorkflowEvaluation:
    """Recompute the workflow's observed trajectories, matches and resource counts."""
    value = fields(
        raw,
        "tool workflow evaluation report",
        required={
            "schema",
            "suite_sha256",
            "episode_sha256",
            "workflow_sha256",
            "summary",
            "cases",
        },
    )
    if value["schema"] != _REPORT_SCHEMA:
        raise FormatError(f"tool workflow evaluation schema must be {_REPORT_SCHEMA!r}")
    if (
        value["suite_sha256"] != suite.fingerprint
        or value["episode_sha256"] != episode.fingerprint
        or value["workflow_sha256"] != workflow.fingerprint
    ):
        raise ReplayMismatchError("workflow evaluation inputs differ")
    report = evaluate_tool_workflow(episode, workflow, suite)
    if encode(value) != encode(report.to_dict()):
        raise ReplayMismatchError(
            "workflow evaluation differs from deterministic replay"
        )
    return report
