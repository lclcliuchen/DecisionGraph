"""Measure a bounded batch of tool episodes with an exact graph utility."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import run_case
from decisiongraph.formats import encode
from decisiongraph.records import Case, Trace
from decisiongraph.values import FormatError, Kind, Value, number

from .episode import StopReason
from .evaluation import _MAX_REPORT_BYTES, EvaluatedCase, ToolMetrics

_INPUTS = {
    "matched": Kind.BOOLEAN,
    "completed": Kind.BOOLEAN,
    "model_turns": Kind.NUMBER,
    "model_errors": Kind.NUMBER,
    "tool_calls": Kind.NUMBER,
    "tool_errors": Kind.NUMBER,
}


def _case_inputs(record: EvaluatedCase) -> dict[str, Value]:
    totals = ToolMetrics.measure((record,))
    return {
        "matched": record.matched,
        "completed": record.transcript.stop_reason is StopReason.COMPLETED,
        "model_turns": float(totals.model_turns),
        "model_errors": float(totals.model_errors),
        "tool_calls": float(totals.tool_calls),
        "tool_errors": float(totals.tool_errors),
    }


class _ObjectiveScorer:
    def __init__(
        self,
        graph: DecisionGraph,
        purpose: str,
        *,
        extra_inputs: Mapping[str, Kind] | None = None,
    ):
        allowed = {**_INPUTS, **(extra_inputs or {})}
        for name, kind in graph.input_kinds.items():
            if allowed.get(name) != kind:
                raise FormatError(
                    f"unknown or mistyped {purpose} objective input {name!r}"
                )
        outputs = {"utility": Kind.NUMBER}
        if "eligible" in graph.output_kinds:
            outputs["eligible"] = Kind.BOOLEAN
        if graph.output_kinds != outputs:
            raise FormatError(
                f"{purpose} objective must output numeric utility and optional boolean eligible"
            )
        self.graph = graph
        self.purpose = purpose
        self.evidence_bytes = 0

    def case(
        self,
        record: EvaluatedCase,
        extra: Mapping[str, Value] | None = None,
    ) -> Trace:
        observed = {**_case_inputs(record), **(extra or {})}
        case = Case.from_dict({
            "id": record.transcript.id,
            "inputs": {name: observed[name] for name in self.graph.input_kinds},
        })
        trace = run_case(self.graph, case)
        self.evidence_bytes += len(encode(trace.to_dict()))
        if self.evidence_bytes > _MAX_REPORT_BYTES:
            raise FormatError(
                f"{self.purpose} objective graph traces exceed the report size limit"
            )
        return trace


def _trial_utility(traces: tuple[Trace, ...]) -> tuple[Fraction, bool]:
    outputs = tuple(trace.evaluation.outputs for trace in traces)
    utility = sum(
        (Fraction(number(item["utility"], "case utility")) for item in outputs),
        Fraction(),
    ) / len(outputs)
    return utility, all(item.get("eligible", True) is True for item in outputs)
