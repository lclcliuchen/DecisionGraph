"""Reverse and directional differentiation for scalar decision graphs."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from .decision import _RULES, DecisionGraph, Evaluation, EvaluationError, _Node
from .values import FormatError, Kind, Value, identifier, number


def _literal_values(graph: DecisionGraph, names: Iterable[str]) -> dict[str, float]:
    literals = {
        node.name: node.literal for node in graph._nodes if node.operation == "literal"
    }
    parameters = {}
    for name in sorted(names):
        value = literals.get(name)
        if not isinstance(value, float):
            raise FormatError(f"parameter {name!r} must be a numeric graph literal")
        parameters[name] = value
    return parameters


def _active_subgraph(
    graph: DecisionGraph,
    seeds: set[str],
    targets: Iterable[str],
    *,
    seed_description: str,
) -> tuple[set[str], tuple[_Node, ...]]:
    ancestors = set(targets)
    for node in reversed(graph._nodes):
        if node.name in ancestors:
            ancestors.update(node.dependencies)
    active = seeds & ancestors
    nodes = []
    for node in graph._nodes:
        if node.name not in ancestors or active.isdisjoint(node.dependencies):
            continue
        if (
            _RULES[node.operation].selector is not None
            and node.dependencies[0] in active
        ):
            raise FormatError(
                f"{seed_description}-dependent branch condition at node {node.name!r}"
            )
        active.add(node.name)
        nodes.append(node)
    return active, tuple(nodes)


def _operands(node: _Node, values: Mapping[str, Value]) -> Iterable[tuple[int, str]]:
    selector = _RULES[node.operation].selector
    if selector is not None:
        index = selector(values[node.dependencies[0]])
        return ((index, node.dependencies[index]),)
    return enumerate(node.dependencies)


def _contribution(
    node: _Node, values: Mapping[str, Value], index: int, scale: float
) -> float:
    rule = _RULES[node.operation]
    if rule.selector is not None:
        return scale
    if rule.pullback is None:
        raise EvaluationError(
            f"operation {node.operation!r} cannot pass a numeric gradient"
        )
    try:
        return rule.pullback(
            tuple(values[name] for name in node.dependencies),
            values[node.name],
            index,
            scale,
        )
    except (ArithmeticError, FormatError) as error:
        raise EvaluationError(
            f"gradient at node {node.name!r} failed: {error}"
        ) from error


class LiteralGradient:
    """Propagate output cotangents to named numeric literals on a fixed graph."""

    def __init__(self, graph: DecisionGraph, parameters: Iterable[str]):
        if isinstance(parameters, str):
            raise FormatError("parameter IDs must be an iterable of names")
        supplied = tuple(identifier(name, "parameter ID") for name in parameters)
        names = set(supplied)
        if len(names) != len(supplied):
            raise FormatError("parameter IDs must be unique")
        self.initial = MappingProxyType(_literal_values(graph, names))
        active, nodes = _active_subgraph(
            graph,
            names,
            graph._outputs.values(),
            seed_description="parameter",
        )
        self._active = active
        self._nodes = tuple(reversed(nodes))
        self._outputs = tuple(
            (alias, target)
            for alias, target in sorted(graph._outputs.items())
            if target in active
        )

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
            add(target, outputs[alias])

        for node in self._nodes:
            upstream = adjoints[node.name]
            if not upstream:
                continue
            for index, target in _operands(node, values):
                if target in self._active:
                    add(target, _contribution(node, values, index, upstream))
        return {name: adjoints[name] for name in self.initial}


def _direction_seeds(
    graph: DecisionGraph,
    input_directions: Mapping[str, object],
    literal_directions: Mapping[str, object],
) -> dict[str, float]:
    if not isinstance(input_directions, Mapping) or not isinstance(
        literal_directions, Mapping
    ):
        raise FormatError("input and literal directions must be objects")
    input_nodes = {
        node.input_name: node.name
        for node in graph._nodes
        if node.input_kind is Kind.NUMBER
    }
    seeds = {}
    for name, value in input_directions.items():
        if not isinstance(name, str) or name not in input_nodes:
            raise FormatError(
                f"direction input {name!r} must name a numeric graph input"
            )
        seeds[input_nodes[name]] = number(value, f"input {name!r} direction")
    _literal_values(
        graph, (identifier(name, "literal direction ID") for name in literal_directions)
    )
    for name, value in literal_directions.items():
        seeds[name] = number(value, f"literal {name!r} direction")
    return {name: value for name, value in seeds.items() if value}


def _direction_outputs(
    graph: DecisionGraph, names: Iterable[str] | None
) -> dict[str, str]:
    if names is None:
        return {
            alias: target
            for alias, target in graph._outputs.items()
            if graph.output_kinds[alias] is Kind.NUMBER
        }
    if isinstance(names, str):
        raise FormatError("direction output IDs must be an iterable of names")
    outputs = {}
    for alias in names:
        if (
            not isinstance(alias, str)
            or graph.output_kinds.get(alias) is not Kind.NUMBER
        ):
            raise FormatError(
                f"direction output {alias!r} must name a numeric graph output"
            )
        if alias in outputs:
            raise FormatError("direction output IDs must be unique")
        outputs[alias] = graph._outputs[alias]
    return outputs


def directional_derivatives(
    graph: DecisionGraph,
    inputs: Mapping[str, object],
    *,
    input_directions: Mapping[str, object] | None = None,
    literal_directions: Mapping[str, object] | None = None,
    outputs: Iterable[str] | None = None,
) -> dict[str, float]:
    """Propagate one mixed input/literal direction to the chosen numeric outputs."""
    selected = _direction_outputs(graph, outputs)
    directions = _direction_seeds(
        graph,
        {} if input_directions is None else input_directions,
        {} if literal_directions is None else literal_directions,
    )
    _, nodes = _active_subgraph(
        graph, set(directions), selected.values(), seed_description="direction"
    )
    values = {step.node: step.value for step in graph.evaluate(inputs).steps}
    for node in nodes:
        tangent = sum(
            (
                _contribution(node, values, index, scale)
                for index, source in _operands(node, values)
                if (scale := directions.get(source, 0.0))
            ),
            0.0,
        )
        if not math.isfinite(tangent):
            raise EvaluationError(f"non-finite direction at node {node.name!r}")
        directions[node.name] = tangent
    return {alias: directions.get(target, 0.0) for alias, target in selected.items()}
