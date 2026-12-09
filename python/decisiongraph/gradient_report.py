"""Reproducible batched reverse-gradient evidence for decision graph cases."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .decision import DecisionGraph
from .experiment import ReplayMismatch
from .formats import document_hash, encode, fields
from .gradients import GraphAdjoints, ReverseGradient
from .values import FormatError, Value, identifier, number, scalar_fields

_REQUEST_SCHEMA = "decisiongraph.graph-gradient.v2"
_REPORT_SCHEMA = "decisiongraph.graph-gradient-report.v2"
_MAX_CASES = 128
_MAX_NAMES = 64
_MAX_ROWS = 32
_MAX_GRADIENT_CELLS = 256_000


def _name_array(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > _MAX_NAMES:
        raise FormatError(f"{where} must be an array of at most {_MAX_NAMES} names")
    names = tuple(identifier(name, where) for name in value)
    if len(set(names)) != len(names):
        raise FormatError(f"{where} must be unique")
    return tuple(sorted(names))


def _cotangents(raw: object) -> Mapping[str, float]:
    if not isinstance(raw, dict) or len(raw) > _MAX_NAMES:
        raise FormatError(
            f"cotangent row must be an object of at most {_MAX_NAMES} outputs"
        )
    return MappingProxyType({
        identifier(name, "cotangent output ID"): number(
            weight, f"output {name!r} cotangent"
        )
        for name, weight in raw.items()
    })


@dataclass(frozen=True, slots=True)
class GradientCase:
    id: str
    values: Mapping[str, Value]
    cotangents: tuple[Mapping[str, float], ...]
    jacobian: bool

    @classmethod
    def from_dict(cls, raw: object) -> GradientCase:
        document = fields(
            raw,
            "gradient case",
            required={"id", "inputs"},
            optional={"cotangents", "jacobian"},
        )
        rows = document.get("cotangents", [])
        if not isinstance(rows, list) or len(rows) > _MAX_ROWS:
            raise FormatError(
                f"gradient case cotangents must be an array of at most {_MAX_ROWS} rows"
            )
        jacobian = document.get("jacobian", False)
        if not isinstance(jacobian, bool):
            raise FormatError("gradient case jacobian must be a boolean")
        if not rows and not jacobian:
            raise FormatError("gradient case must request cotangents or a Jacobian")
        return cls(
            identifier(document["id"], "gradient case ID"),
            scalar_fields(document["inputs"], "gradient case inputs"),
            tuple(_cotangents(item) for item in rows),
            jacobian,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "inputs": dict(self.values),
            "cotangents": [dict(row) for row in self.cotangents],
            "jacobian": self.jacobian,
        }


@dataclass(frozen=True, slots=True)
class GradientRequest:
    inputs: tuple[str, ...]
    literals: tuple[str, ...]
    outputs: tuple[str, ...] | None
    cases: tuple[GradientCase, ...]

    @classmethod
    def from_dict(cls, raw: object) -> GradientRequest:
        document = fields(
            raw,
            "gradient request",
            required={"schema", "inputs", "literals", "cases"},
            optional={"outputs"},
        )
        if document["schema"] != _REQUEST_SCHEMA:
            raise FormatError(f"gradient request schema must be {_REQUEST_SCHEMA!r}")
        cases = document["cases"]
        if not isinstance(cases, list) or not 1 <= len(cases) <= _MAX_CASES:
            raise FormatError(f"gradient request needs 1 to {_MAX_CASES} cases")
        parsed = tuple(GradientCase.from_dict(case) for case in cases)
        if len({case.id for case in parsed}) != len(parsed):
            raise FormatError("gradient case IDs must be unique")
        inputs = _name_array(document["inputs"], "gradient input IDs")
        literals = _name_array(document["literals"], "gradient literal IDs")
        if not inputs and not literals:
            raise FormatError(
                "gradient request requires at least one differentiated input or literal"
            )
        outputs = (
            _name_array(document["outputs"], "gradient output IDs")
            if "outputs" in document
            else None
        )
        return cls(inputs, literals, outputs, parsed)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": _REQUEST_SCHEMA,
            "inputs": list(self.inputs),
            "literals": list(self.literals),
            "cases": [case.to_dict() for case in self.cases],
        }
        if self.outputs is not None:
            result["outputs"] = list(self.outputs)
        return result

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class GradientCaseResult:
    id: str
    outputs: Mapping[str, float]
    branches: Mapping[str, str]
    pullbacks: tuple[GraphAdjoints, ...]
    jacobian: Mapping[str, GraphAdjoints] | None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "outputs": dict(self.outputs),
            "branches": dict(self.branches),
            "pullbacks": [row.to_dict() for row in self.pullbacks],
            "jacobian": {name: row.to_dict() for name, row in self.jacobian.items()}
            if self.jacobian is not None
            else None,
        }


@dataclass(frozen=True, slots=True)
class GradientReport:
    graph_fingerprint: str
    request_fingerprint: str
    plan_fingerprint: str
    cases: tuple[GradientCaseResult, ...]

    def summary(self) -> dict[str, object]:
        return {
            "cases": len(self.cases),
            "weighted_pullbacks": sum(len(case.pullbacks) for case in self.cases),
            "jacobians": sum(case.jacobian is not None for case in self.cases),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "graph_sha256": self.graph_fingerprint,
            "request_sha256": self.request_fingerprint,
            "plan_sha256": self.plan_fingerprint,
            "summary": self.summary(),
            "cases": [case.to_dict() for case in self.cases],
        }


def evaluate_gradient(graph: DecisionGraph, request: GradientRequest) -> GradientReport:
    """Generate ordered gradient rows with one primal evaluation per case."""
    plan = ReverseGradient(
        graph, inputs=request.inputs, literals=request.literals, outputs=request.outputs
    )
    if not 1 <= len(plan.outputs) <= _MAX_NAMES:
        raise FormatError(f"gradient request needs 1 to {_MAX_NAMES} numeric outputs")
    rows = sum(
        len(case.cotangents) + (len(plan.outputs) if case.jacobian else 0)
        for case in request.cases
    )
    if rows * (len(plan.inputs) + len(plan.literals)) > _MAX_GRADIENT_CELLS:
        raise FormatError(
            f"gradient request exceeds {_MAX_GRADIENT_CELLS:,} gradient cells"
        )

    records = []
    for case in request.cases:
        recorded = plan.evaluate(case.values)
        records.append(
            GradientCaseResult(
                case.id,
                recorded.outputs,
                recorded.branches,
                recorded.pullbacks(case.cotangents),
                MappingProxyType(recorded.jacobian()) if case.jacobian else None,
            )
        )
    return GradientReport(
        graph.fingerprint, request.fingerprint, plan.fingerprint, tuple(records)
    )


def verify_gradient_report(
    graph: DecisionGraph, request: GradientRequest, raw_report: object
) -> GradientReport:
    """Check all gradient evidence by reproducing the same traces and rows."""
    expected = evaluate_gradient(graph, request)
    try:
        recorded = encode(raw_report)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatch("gradient report is not a finite JSON document") from error
    if recorded != encode(expected.to_dict()):
        raise ReplayMismatch("gradient report differs from deterministic replay")
    return expected
