"""Generate, check, and score traces without external state."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from .decision import DecisionGraph
from .records import Case, Trace, validate_expectations
from .values import FormatError, Value


class ReplayMismatchError(ValueError):
    """A saved trace differs from its graph's deterministic evaluation."""


ReplayMismatch = ReplayMismatchError


def run_case(graph: DecisionGraph, case: Case) -> Trace:
    evaluation = graph.evaluate(case.inputs)
    validate_expectations(case, evaluation.outputs)
    return Trace(graph.fingerprint, case, evaluation)


def _same(left: Value, right: Value) -> bool:
    if isinstance(left, (bool, str)) or isinstance(right, (bool, str)):
        return type(left) is type(right) and left == right
    return left == right


def _matches_expected(
    actual: Value, expected: Value, *, abs_tol: float, rel_tol: float
) -> bool:
    if isinstance(actual, float) and isinstance(expected, float):
        return math.isclose(actual, expected, abs_tol=abs_tol, rel_tol=rel_tol)
    return _same(actual, expected)


def _same_replay_value(left: Value, right: Value) -> bool:
    left_kind = type(left)
    right_kind = type(right)
    if left_kind is right_kind:
        if left_kind is float:
            return left == right and (
                left != 0.0
                or math.copysign(1.0, left) == math.copysign(1.0, right)
            )
        if left_kind is bool or left_kind is str:
            return left == right
    if isinstance(left, float) and isinstance(right, float):
        return left.hex() == right.hex()
    return _same(left, right)


def verify_trace(graph: DecisionGraph, trace: Trace) -> None:
    if trace.graph_fingerprint != graph.fingerprint:
        raise ReplayMismatch(
            f"case {trace.case.id!r} has a different graph fingerprint"
        )
    recorded = trace.evaluation
    current = run_case(graph, trace.case).evaluation
    if recorded.outputs.keys() != current.outputs.keys():
        raise ReplayMismatch(f"case {trace.case.id!r} has different output names")
    for name, value in current.outputs.items():
        saved = recorded.outputs[name]
        if type(saved) is type(value):
            if type(value) is float:
                same = saved == value and (
                    value != 0.0
                    or math.copysign(1.0, saved) == math.copysign(1.0, value)
                )
            else:
                same = saved == value
        else:
            same = _same_replay_value(saved, value)
        if not same:
            raise ReplayMismatch(f"case {trace.case.id!r} output {name!r} differs")
    if len(recorded.steps) != len(current.steps):
        raise ReplayMismatch(f"case {trace.case.id!r} has a different number of steps")
    for saved, computed in zip(recorded.steps, current.steps, strict=True):
        if saved.node != computed.node:
            raise ReplayMismatch(
                f"case {trace.case.id!r} step {computed.node!r} differs"
            )
        left, right = saved.value, computed.value
        if type(left) is type(right):
            if type(left) is float:
                same = left == right and (
                    right != 0.0
                    or math.copysign(1.0, left) == math.copysign(1.0, right)
                )
            else:
                same = left == right
        else:
            same = _same_replay_value(left, right)
        if not same:
            raise ReplayMismatch(
                f"case {trace.case.id!r} step {computed.node!r} differs"
            )


@dataclass(frozen=True, slots=True)
class Score:
    cases: int
    labeled_cases: int
    matched_cases: int
    matched_outputs: int
    compared_outputs: int

    @property
    def case_accuracy(self) -> float | None:
        return self.matched_cases / self.labeled_cases if self.labeled_cases else None

    @property
    def output_accuracy(self) -> float | None:
        return (
            self.matched_outputs / self.compared_outputs
            if self.compared_outputs
            else None
        )

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "cases": self.cases,
            "labeled_cases": self.labeled_cases,
            "matched_cases": self.matched_cases,
            "case_accuracy": self.case_accuracy,
            "matched_outputs": self.matched_outputs,
            "compared_outputs": self.compared_outputs,
            "output_accuracy": self.output_accuracy,
        }


def score_traces(
    traces: Iterable[Trace], *, abs_tol: float = 0.0, rel_tol: float = 0.0
) -> Score:
    if any(
        not math.isfinite(tolerance) or tolerance < 0
        for tolerance in (abs_tol, rel_tol)
    ):
        raise ValueError("score tolerances must be finite and nonnegative")
    cases = labeled = matched_cases = matched_outputs = compared = 0
    fingerprint: str | None = None
    for trace in traces:
        if fingerprint is None:
            fingerprint = trace.graph_fingerprint
        elif trace.graph_fingerprint != fingerprint:
            raise FormatError(
                f"case {trace.case.id!r} has a different graph fingerprint"
            )
        cases += 1
        expected = trace.case.expected
        if not expected:
            continue
        labeled += 1
        passed = 0
        outputs = trace.evaluation.outputs
        validate_expectations(trace.case, outputs)
        for name, target in expected.items():
            passed += _matches_expected(
                outputs[name], target, abs_tol=abs_tol, rel_tol=rel_tol
            )
        matched_cases += passed == len(expected)
        matched_outputs += passed
        compared += len(expected)
    return Score(cases, labeled, matched_cases, matched_outputs, compared)
