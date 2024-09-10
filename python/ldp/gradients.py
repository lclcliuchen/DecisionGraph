"""Reverse differentiation of a scalar decision graph's numeric literals."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from .decision import DecisionGraph, Evaluation, EvaluationError
from .values import FormatError, Value, identifier


def _numeric(value: Value) -> float:
    assert isinstance(value, float)
    return value


class LiteralGradient:
    """Propagate output cotangents to named numeric literals on a fixed graph."""

    def __init__(self, graph: DecisionGraph, parameters: Iterable[str]):
        if isinstance(parameters, str):
            raise FormatError("parameter IDs must be an iterable of names")
        supplied = tuple(identifier(name, "parameter ID") for name in parameters)
        names = set(supplied)
        if len(names) != len(supplied):
            raise FormatError("parameter IDs must be unique")
        literals = {
            node.name: node.literal
            for node in graph._nodes
            if node.operation == "literal"
        }
        initial = {}
        for name in sorted(names):
            value = literals.get(name)
            if not isinstance(value, float):
                raise FormatError(f"parameter {name!r} must be a numeric graph literal")
            initial[name] = value
        self.initial = MappingProxyType(initial)

        # A discrete branch condition can vary between states, but cannot vary
        # with an optimized parameter. Unrelated comparison nodes are harmless.
        ancestors = set(graph._outputs.values())
        for node in reversed(graph._nodes):
            if node.name in ancestors:
                ancestors.update(node.dependencies)
        active = names.intersection(ancestors)
        nodes = []
        for node in graph._nodes:
            if node.name not in ancestors or active.isdisjoint(node.dependencies):
                continue
            if node.operation == "select" and node.dependencies[0] in active:
                raise FormatError(
                    f"parameter-dependent branch condition at node {node.name!r}"
                )
            active.add(node.name)
            nodes.append(node)
        self._active = active
        self._nodes = tuple(reversed(nodes))
        self._outputs = tuple(sorted(graph._outputs.items()))

    def apply(
        self, evaluation: Evaluation, outputs: Mapping[str, float]
    ) -> dict[str, float]:
        values = {step.node: step.value for step in evaluation.steps}
        adjoints: dict[str, float] = defaultdict(float)

        def add(name: str, contribution: float) -> None:
            value = adjoints[name] + contribution
            if not math.isfinite(value):
                raise EvaluationError(f"non-finite gradient at node {name!r}")
            adjoints[name] = value

        for alias, target in self._outputs:
            if target in self._active:
                add(target, outputs[alias])

        for node in self._nodes:
            upstream = adjoints[node.name]
            if not upstream:
                continue
            if node.operation == "select":
                condition, yes, no = node.dependencies
                chosen = yes if values[condition] else no
                if chosen in self._active:
                    add(chosen, upstream)
                continue

            left, right = node.dependencies
            operation = node.operation
            if operation == "add":
                if left in self._active:
                    add(left, upstream)
                if right in self._active:
                    add(right, upstream)
            elif operation == "subtract":
                if left in self._active:
                    add(left, upstream)
                if right in self._active:
                    add(right, -upstream)
            elif operation == "multiply":
                if left in self._active:
                    add(left, upstream * _numeric(values[right]))
                if right in self._active:
                    add(right, upstream * _numeric(values[left]))
            elif operation == "divide":
                denominator = _numeric(values[right])
                if left in self._active:
                    add(left, upstream / denominator)
                if right in self._active:
                    result = _numeric(values[node.name])
                    # Reuse x/y rather than forming y*y, which can underflow
                    # even when both derivatives are representable.
                    add(right, -(upstream / denominator) * result if result else 0.0)
            else:
                raise EvaluationError(
                    f"operation {operation!r} cannot pass a numeric gradient"
                )
        return {name: adjoints[name] for name in self.initial}
