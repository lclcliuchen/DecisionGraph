"""Reverse and directional differentiation for scalar decision graphs."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .decision import _RULES, DecisionGraph, Evaluation, EvaluationError, _Node
from .formats import document_hash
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
    seed_description: str | None,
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
            seed_description is not None
            and _RULES[node.operation].selector is not None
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


def _compile_pullback_nodes(nodes: Iterable[_Node]) -> tuple:
    compiled = []
    for node in nodes:
        rule = _RULES[node.operation]
        pullback = rule.pullback
        dependencies = node.dependencies
        compiled.append(
            (
                node.name,
                node.operation,
                dependencies,
                rule.selector,
                pullback,
                getattr(pullback, "scalar", None),
                len(dependencies),
            )
        )
    return tuple(compiled)


def _run_pullback(
    nodes: tuple,
    active: set[str] | frozenset[str],
    values: Mapping[str, Value],
    injections: Iterable[tuple[str, float]],
) -> dict[str, float]:
    adjoints: dict[str, float] = defaultdict(float)
    isfinite = math.isfinite
    for target, weight in injections:
        value = adjoints[target] + weight
        if not isfinite(value):
            raise EvaluationError(f"non-finite gradient at node {target!r}")
        adjoints[target] = value
    for (
        name,
        operation,
        dependencies,
        selector,
        pullback,
        scalar,
        arity,
    ) in nodes:
        upstream = adjoints[name]
        if not upstream:
            continue
        if selector is not None:
            index = selector(values[dependencies[0]])
            target = dependencies[index]
            if target in active:
                value = adjoints[target] + upstream
                if not isfinite(value):
                    raise EvaluationError(
                        f"non-finite gradient at node {target!r}"
                    )
                adjoints[target] = value
            continue
        if arity == 2:
            first, second = dependencies
            first_active = first in active
            second_active = second in active
            if not (first_active or second_active):
                continue
            if pullback is None:
                raise EvaluationError(
                    f"operation {operation!r} cannot pass a numeric gradient"
                )
            node_values = (values[first], values[second])
            result = values[name]
            for index, target, enabled in (
                (0, first, first_active),
                (1, second, second_active),
            ):
                if not enabled:
                    continue
                try:
                    contribution = pullback(
                        node_values, result, index, upstream
                    )
                except (ArithmeticError, FormatError) as error:
                    raise EvaluationError(
                        f"gradient at node {name!r} failed: {error}"
                    ) from error
                value = adjoints[target] + contribution
                if not isfinite(value):
                    raise EvaluationError(
                        f"non-finite gradient at node {target!r}"
                    )
                adjoints[target] = value
            continue
        result = values[name]
        if arity == 1:
            target = dependencies[0]
            if target not in active:
                continue
            if pullback is None:
                raise EvaluationError(
                    f"operation {operation!r} cannot pass a numeric gradient"
                )
            try:
                if scalar is not None:
                    contribution = scalar(values[target], result, upstream)
                else:
                    contribution = pullback(
                        (values[target],), result, 0, upstream
                    )
            except (ArithmeticError, FormatError) as error:
                raise EvaluationError(
                    f"gradient at node {name!r} failed: {error}"
                ) from error
            value = adjoints[target] + contribution
            if not isfinite(value):
                raise EvaluationError(f"non-finite gradient at node {target!r}")
            adjoints[target] = value
            continue
        if not dependencies:
            continue
        node_values = None
        for index, target in enumerate(dependencies):
            if target not in active:
                continue
            if pullback is None:
                raise EvaluationError(
                    f"operation {operation!r} cannot pass a numeric gradient"
                )
            if node_values is None:
                node_values = tuple(values[name] for name in dependencies)
            try:
                contribution = pullback(
                    node_values, result, index, upstream
                )
            except (ArithmeticError, FormatError) as error:
                raise EvaluationError(
                    f"gradient at node {name!r} failed: {error}"
                ) from error
            value = adjoints[target] + contribution
            if not isfinite(value):
                raise EvaluationError(f"non-finite gradient at node {target!r}")
            adjoints[target] = value
    return adjoints


def _pullback(
    nodes: tuple[_Node, ...],
    active: set[str] | frozenset[str],
    values: Mapping[str, Value],
    injections: Iterable[tuple[str, float]],
) -> dict[str, float]:
    return _run_pullback(
        _compile_pullback_nodes(nodes), active, values, injections
    )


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
        self._pullback_nodes = _compile_pullback_nodes(self._nodes)
        self._outputs = tuple(
            (alias, target)
            for alias, target in sorted(graph._outputs.items())
            if target in active
        )

    def apply(
        self, evaluation: Evaluation, outputs: Mapping[str, float]
    ) -> dict[str, float]:
        adjoints = _run_pullback(
            self._pullback_nodes,
            self._active,
            {step.node: step.value for step in evaluation.steps},
            ((target, outputs[alias]) for alias, target in self._outputs),
        )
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
    graph: DecisionGraph, names: Iterable[str] | None, *, description: str = "direction"
) -> dict[str, str]:
    if names is None:
        return {
            alias: target
            for alias, target in graph._outputs.items()
            if graph.output_kinds[alias] is Kind.NUMBER
        }
    if isinstance(names, str):
        raise FormatError(f"{description} output IDs must be an iterable of names")
    outputs = {}
    for alias in names:
        if (
            not isinstance(alias, str)
            or graph.output_kinds.get(alias) is not Kind.NUMBER
        ):
            raise FormatError(
                f"{description} output {alias!r} must name a numeric graph output"
            )
        if alias in outputs:
            raise FormatError(f"{description} output IDs must be unique")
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
    cache_key = (frozenset(directions), frozenset(selected.values()))
    cache = graph._direction_cache
    nodes = cache.get(cache_key)
    if nodes is None:
        _, active_nodes = _active_subgraph(
            graph, set(directions), selected.values(), seed_description="direction"
        )
        nodes = _compile_pullback_nodes(active_nodes)
        if len(cache) >= 16:
            cache.pop(next(iter(cache)), None)
        cache[cache_key] = nodes
    values = {step.node: step.value for step in graph.evaluate(inputs).steps}
    isfinite = math.isfinite
    for (
        name,
        operation,
        dependencies,
        selector,
        pullback,
        scalar_pullback,
        arity,
    ) in nodes:
        if selector is not None:
            source = dependencies[selector(values[dependencies[0]])]
            tangent = directions.get(source, 0.0)
        else:
            result = values[name]
            tangent = 0.0
            if arity == 1:
                source = dependencies[0]
                scale = directions.get(source, 0.0)
                if scale:
                    if pullback is None:
                        raise EvaluationError(
                            f"operation {operation!r} cannot pass a numeric gradient"
                        )
                    try:
                        if scalar_pullback is not None:
                            tangent = scalar_pullback(
                                values[source], result, scale
                            )
                        else:
                            tangent = pullback(
                                (values[source],), result, 0, scale
                            )
                    except (ArithmeticError, FormatError) as error:
                        raise EvaluationError(
                            f"gradient at node {name!r} failed: {error}"
                        ) from error
            else:
                node_values = None
                for index, source in enumerate(dependencies):
                    scale = directions.get(source, 0.0)
                    if not scale:
                        continue
                    if pullback is None:
                        raise EvaluationError(
                            f"operation {operation!r} cannot pass a numeric gradient"
                        )
                    if node_values is None:
                        node_values = tuple(values[item] for item in dependencies)
                    try:
                        contribution = pullback(
                            node_values, result, index, scale
                        )
                    except (ArithmeticError, FormatError) as error:
                        raise EvaluationError(
                            f"gradient at node {name!r} failed: {error}"
                        ) from error
                    tangent += contribution
        if not isfinite(tangent):
            raise EvaluationError(f"non-finite direction at node {name!r}")
        directions[name] = tangent
    return {alias: directions.get(target, 0.0) for alias, target in selected.items()}


@dataclass(frozen=True, slots=True)
class GraphAdjoints:
    """Cotangents separated by external input name and literal node ID."""

    inputs: Mapping[str, float]
    literals: Mapping[str, float]

    def to_dict(self) -> dict[str, object]:
        return {"inputs": dict(self.inputs), "literals": dict(self.literals)}


def _gradient_names(names: Iterable[str], where: str) -> tuple[str, ...]:
    if isinstance(names, str):
        raise FormatError(f"{where} must be an iterable of names")
    selected = tuple(identifier(name, where) for name in names)
    if len(set(selected)) != len(selected):
        raise FormatError(f"{where} must be unique")
    return tuple(sorted(selected))


@dataclass(frozen=True, slots=True, init=False)
class ReverseGradient:
    """Compile a mixed numeric input/literal pullback for a fixed graph."""

    graph: DecisionGraph
    inputs: Mapping[str, str]
    literals: tuple[str, ...]
    outputs: Mapping[str, str]
    _nodes: tuple[_Node, ...]
    _seeds: frozenset[str]
    _pullback_nodes: tuple
    _dependency_nodes: tuple
    _relevant_active: frozenset[str]
    _branch_nodes: tuple
    _branchless: bool

    def __init__(
        self,
        graph: DecisionGraph,
        *,
        inputs: Iterable[str] = (),
        literals: Iterable[str] = (),
        outputs: Iterable[str] | None = None,
    ):
        available = {
            node.input_name: node.name
            for node in graph._nodes
            if node.input_name is not None and node.input_kind is Kind.NUMBER
        }
        named_inputs = _gradient_names(inputs, "gradient input IDs")
        if missing := set(named_inputs).difference(available):
            raise FormatError(
                f"gradient input {min(missing)!r} must name a numeric graph input"
            )
        selected = {name: available[name] for name in named_inputs}
        parameters = _gradient_names(literals, "gradient literal IDs")
        _literal_values(graph, parameters)
        targets = dict(
            sorted(_direction_outputs(graph, outputs, description="gradient").items())
        )
        seeds = frozenset((*selected.values(), *parameters))
        relevant, nodes = _active_subgraph(
            graph, set(seeds), targets.values(), seed_description=None
        )
        object.__setattr__(self, "graph", graph)
        object.__setattr__(self, "inputs", MappingProxyType(selected))
        object.__setattr__(self, "literals", parameters)
        object.__setattr__(self, "outputs", MappingProxyType(targets))
        reversed_nodes = tuple(reversed(nodes))
        object.__setattr__(self, "_nodes", reversed_nodes)
        object.__setattr__(self, "_seeds", seeds.intersection(relevant))
        object.__setattr__(
            self, "_pullback_nodes", _compile_pullback_nodes(reversed_nodes)
        )
        dependency_nodes = _compile_dependency_nodes(nodes)
        object.__setattr__(self, "_dependency_nodes", dependency_nodes)
        object.__setattr__(self, "_relevant_active", frozenset(relevant))
        object.__setattr__(
            self,
            "_branch_nodes",
            tuple(
                (node.name, node.dependencies, selector)
                for node in graph._nodes
                if node.dependencies
                and (selector := _RULES[node.operation].selector) is not None
            ),
        )
        object.__setattr__(
            self,
            "_branchless",
            all(selector is None for _, _, selector, _ in dependency_nodes),
        )

    @property
    def fingerprint(self) -> str:
        return document_hash({
            "schema": "decisiongraph.reverse-gradient-plan.v2",
            "graph_sha256": self.graph.fingerprint,
            "inputs": list(self.inputs),
            "literals": list(self.literals),
            "outputs": list(self.outputs),
        })

    def evaluate(self, inputs: Mapping[str, object]) -> EvaluatedGradient:
        """Bind one trace for subsequent weighted pullbacks or a Jacobian."""
        evaluation = self.graph.evaluate(inputs)
        values = {step.node: step.value for step in evaluation.steps}
        if self._branchless:
            active = self._relevant_active
            blockers = {}
        else:
            active, blockers = _run_realized_dependencies(
                self._dependency_nodes, values, self._seeds
            )
        return EvaluatedGradient(
            self,
            MappingProxyType(values),
            active,
            MappingProxyType(blockers),
            MappingProxyType({
                name: number(evaluation.outputs[name], f"numeric output {name!r}")
                for name in self.outputs
            }),
            MappingProxyType({
                name: dependencies[selector(values[dependencies[0]])]
                for name, dependencies, selector in self._branch_nodes
            }),
        )

    def apply(
        self, inputs: Mapping[str, object], cotangents: Mapping[str, object]
    ) -> GraphAdjoints:
        """Evaluate one case and propagate a weighted combination of outputs."""
        return self.evaluate(inputs).pullback(cotangents)


def _compile_dependency_nodes(nodes: Iterable[_Node]) -> tuple:
    return tuple(
        (
            node.name,
            node.dependencies,
            _RULES[node.operation].selector,
            len(node.dependencies),
        )
        for node in nodes
    )


def _run_realized_dependencies(
    nodes: tuple,
    values: Mapping[str, Value],
    seeds: frozenset[str],
) -> tuple[frozenset[str], dict[str, str]]:
    active = set(seeds)
    blockers: dict[str, str] = {}
    for name, dependencies, selector, arity in nodes:
        if selector is not None:
            selected = dependencies[selector(values[dependencies[0]])]
            if dependencies[0] in active:
                active.add(name)
                blockers[name] = name
            elif selected in active:
                active.add(name)
                blocker = blockers.get(selected)
                if blocker is not None:
                    blockers[name] = blocker
            continue
        if arity == 1:
            source = dependencies[0]
            if source not in active:
                continue
            active.add(name)
            blocker = blockers.get(source)
            if blocker is not None:
                blockers[name] = blocker
            continue
        if arity == 2:
            first, second = dependencies
            first_active = first in active
            second_active = second in active
            if not (first_active or second_active):
                continue
            active.add(name)
            blocker = blockers.get(first) if first_active else None
            if blocker is None and second_active:
                blocker = blockers.get(second)
            if blocker is not None:
                blockers[name] = blocker
            continue
        found = False
        blocker = None
        for source in dependencies:
            if source in active:
                found = True
                blocker = blockers.get(source)
                if blocker is not None:
                    break
        if found:
            active.add(name)
            if blocker is not None:
                blockers[name] = blocker
    return frozenset(active), blockers


def _realized_dependencies(
    nodes: Iterable[_Node],
    values: Mapping[str, Value],
    seeds: frozenset[str],
) -> tuple[frozenset[str], dict[str, str]]:
    return _run_realized_dependencies(
        _compile_dependency_nodes(nodes), values, seeds
    )


@dataclass(frozen=True, slots=True)
class EvaluatedGradient:
    """Reusable primal values and branch dependencies for a reverse plan."""

    _plan: ReverseGradient
    _values: Mapping[str, Value]
    _active: frozenset[str]
    _blockers: Mapping[str, str]
    outputs: Mapping[str, float]
    branches: Mapping[str, str]

    def pullback(self, cotangents: Mapping[str, object]) -> GraphAdjoints:
        """Apply sparse numeric output cotangents to the saved primal values."""
        if not isinstance(cotangents, Mapping):
            raise FormatError("output cotangents must be an object")
        weights = {}
        for alias, raw in cotangents.items():
            if not isinstance(alias, str) or alias not in self._plan.outputs:
                raise FormatError(
                    f"cotangent output {alias!r} must name a selected numeric graph output"
                )
            if weight := number(raw, f"output {alias!r} cotangent"):
                weights[alias] = weight
        injections = []
        for alias, weight in sorted(weights.items()):
            target = self._plan.outputs[alias]
            if blocker := self._blockers.get(target):
                raise FormatError(
                    f"gradient-dependent branch condition at node {blocker!r} for output {alias!r}"
                )
            if target in self._active:
                injections.append((target, weight))
        adjoints = _run_pullback(
            self._plan._pullback_nodes,
            self._active,
            self._values,
            injections,
        )
        return GraphAdjoints(
            MappingProxyType({
                alias: adjoints.get(node, 0.0)
                for alias, node in self._plan.inputs.items()
            }),
            MappingProxyType({
                node: adjoints.get(node, 0.0) for node in self._plan.literals
            }),
        )

    def pullbacks(
        self, rows: Iterable[Mapping[str, object]]
    ) -> tuple[GraphAdjoints, ...]:
        """Apply multiple cotangent rows without repeating graph evaluation."""
        if isinstance(rows, (str, Mapping)):
            raise FormatError("cotangent rows must be an iterable of objects")
        return tuple(self.pullback(row) for row in rows)

    def jacobian(self) -> dict[str, GraphAdjoints]:
        """Return one reverse gradient row per selected numeric graph output."""
        return {alias: self.pullback({alias: 1.0}) for alias in self._plan.outputs}
