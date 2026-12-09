"""Project verified workflow observations into typed graph cases."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import islice
from types import MappingProxyType

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, encode, fields
from decisiongraph.records import Case
from decisiongraph.tuning import _case_set_sha256
from decisiongraph.values import FormatError, identifier

from .episode import ToolEpisode
from .evaluation_data import MAX_CASES
from .workflow_data import _MAX_OBJECT_FIELDS, ToolWorkflow
from .workflow_suite import (
    ToolWorkflowSuite,
    WorkflowCase,
    WorkflowCaseResult,
    verify_tool_workflow_evaluation,
)

_SCHEMA = "decisiongraph.tool-workflow-case-projection.v2"
_METRICS = {"model_turns", "model_errors", "tool_calls", "tool_errors"}
_GRADES = {"matched", "outcome_matched", "calls_matched"}


class _Source(StrEnum):
    INPUT = "input"
    OUTPUT = "output"
    EXPECTED = "expected_output"
    METRIC = "metric"
    GRADE = "grade"


@dataclass(frozen=True, slots=True)
class _Column:
    source: _Source
    name: str
    omit_missing: bool = False

    @classmethod
    def from_dict(cls, raw: object) -> _Column:
        value = fields(
            raw,
            "workflow case column",
            required={"source", "name"},
            optional={"on_missing"},
        )
        try:
            source = _Source(value["source"])
        except ValueError as error:
            raise FormatError("unknown workflow case column source") from error
        name = identifier(value["name"], "workflow case column name")
        if source is _Source.METRIC and name not in _METRICS:
            raise FormatError(f"unknown workflow case metric {name!r}")
        if source is _Source.GRADE and name not in _GRADES:
            raise FormatError(f"unknown workflow case grade {name!r}")
        if "on_missing" in value and value["on_missing"] != "omit":
            raise FormatError("workflow case column on_missing must be 'omit'")
        return cls(source, name, "on_missing" in value)

    def to_dict(self) -> dict[str, object]:
        value: dict[str, object] = {"source": self.source, "name": self.name}
        if self.omit_missing:
            value["on_missing"] = "omit"
        return value


def _columns(raw: object, label: str, minimum: int) -> Mapping[str, _Column]:
    if not isinstance(raw, dict) or not minimum <= len(raw) <= _MAX_OBJECT_FIELDS:
        raise FormatError(f"workflow case projection {label} must be a bounded object")
    return MappingProxyType({
        identifier(alias, f"workflow {label} alias"): _Column.from_dict(column)
        for alias, column in raw.items()
    })


@dataclass(frozen=True, slots=True)
class WorkflowCaseProjection:
    """Named graph features and targets drawn from a workflow evaluation."""

    features: Mapping[str, _Column]
    targets: Mapping[str, _Column]

    @classmethod
    def from_dict(cls, raw: object) -> WorkflowCaseProjection:
        value = fields(
            raw, "workflow case projection", required={"schema", "features", "targets"}
        )
        if value["schema"] != _SCHEMA:
            raise FormatError(f"workflow case projection schema must be {_SCHEMA!r}")
        features = _columns(value["features"], "features", 0)
        targets = _columns(value["targets"], "targets", 1)
        if any(
            column.source in {_Source.EXPECTED, _Source.GRADE}
            for column in features.values()
        ):
            raise FormatError(
                "workflow features require observed inputs, outputs or metrics"
            )
        if any(column.omit_missing for column in features.values()):
            raise FormatError("on_missing is only valid on projected targets")
        return cls(features, targets)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "features": {
                alias: column.to_dict() for alias, column in self.features.items()
            },
            "targets": {
                alias: column.to_dict() for alias, column in self.targets.items()
            },
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class ProjectedWorkflowCases:
    report_fingerprint: str
    projection_fingerprint: str
    cases: tuple[Case, ...]

    def summary(self) -> dict[str, object]:
        return {
            "workflow_report_sha256": self.report_fingerprint,
            "projection_sha256": self.projection_fingerprint,
            "cases_sha256": _case_set_sha256(self.cases),
            "cases": len(self.cases),
        }


def _project_case(
    projection: WorkflowCaseProjection, case: WorkflowCase, result: WorkflowCaseResult
) -> Case:
    observed = {
        _Source.INPUT: case.inputs,
        _Source.OUTPUT: result.trace.outputs or {},
        _Source.EXPECTED: case.expected_outputs or {},
        _Source.METRIC: result.trace.transcript.summary(),
        _Source.GRADE: {
            "matched": result.matched,
            "outcome_matched": result.outcome_matched,
            "calls_matched": result.calls_matched,
        },
    }

    def project(columns: Mapping[str, _Column]) -> dict[str, object]:
        values = {}
        for alias, column in columns.items():
            origin = observed[column.source]
            if column.name in origin:
                values[alias] = origin[column.name]
            elif not column.omit_missing:
                raise FormatError(
                    f"workflow case {case.id!r} has no {column.source} {column.name!r}"
                )
        return values

    inputs = project(projection.features)
    targets = project(projection.targets)
    if not targets:
        raise FormatError(f"workflow case {case.id!r} has no projected targets")
    return Case.from_dict({
        "id": case.id,
        "inputs": inputs,
        "expected": targets,
    })


def project_tool_workflow_cases(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    projection: WorkflowCaseProjection,
    recorded: object,
) -> ProjectedWorkflowCases:
    """Verify a workflow report before projecting its ordered cases and labels."""
    if any(
        column.source is _Source.INPUT and column.name not in workflow.inputs
        for column in (*projection.features.values(), *projection.targets.values())
    ):
        raise FormatError("workflow case projection names an undeclared workflow input")
    report = verify_tool_workflow_evaluation(episode, workflow, suite, recorded)
    cases = tuple(
        _project_case(projection, case, result)
        for case, result in zip(suite.cases, report.results, strict=True)
    )
    return ProjectedWorkflowCases(
        document_hash(report.to_dict()), projection.fingerprint, cases
    )


def verify_projected_workflow_cases(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    projection: WorkflowCaseProjection,
    recorded: object,
    cases: Iterable[Case],
) -> ProjectedWorkflowCases:
    """Check a projected dataset against the exact source suite and report."""
    expected = project_tool_workflow_cases(
        episode, workflow, suite, projection, recorded
    )
    supplied = tuple(islice(cases, MAX_CASES + 1))
    if encode([case.to_dict() for case in supplied]) != encode([
        case.to_dict() for case in expected.cases
    ]):
        raise ReplayMismatchError(
            "workflow projected cases differ from the verified source"
        )
    return expected
