"""Compile and evaluate pure scalar decision graphs."""

from __future__ import annotations

import hashlib
import math
import operator
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

from . import scalar_operations as numeric
from .formats import decode, encode, fields
from .values import (
    FormatError,
    Kind,
    Value,
    _is_name,
    identifier,
    kind_of,
    scalar,
    scalar_fields,
)

GRAPH_SCHEMA = "decisiongraph.graph.v2"
_GRAPH_FIELDS = frozenset({"schema", "nodes", "outputs"})
_INPUT_NODE_FIELDS = frozenset({"id", "op", "name", "type"})
_LITERAL_NODE_FIELDS = frozenset({"id", "op", "value"})
_OPERATION_NODE_FIELDS = frozenset({"id", "op", "args"})
_LOAD_CACHE = {}
_LOAD_CACHE_LIMIT = 8


def _file_revision(path):
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


class EvaluationError(ValueError):
    """An input or operation could not be evaluated."""


class Step(NamedTuple):
    node: str
    value: Value

    def __eq__(self, other):
        if other.__class__ is not self.__class__:
            return False
        return self.node == other.node and self.value == other.value

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self.node, self.value))


def _make_steps(names, values):
    new = tuple.__new__
    return tuple([new(Step, pair) for pair in zip(names, values)])


@dataclass(frozen=True, slots=True)
class Evaluation:
    outputs: Mapping[str, Value]
    steps: tuple[Step, ...]


@dataclass(frozen=True, slots=True)
class _Rule:
    # None denotes a single kind variable shared across the signature.
    parameters: tuple[Kind | None, ...]
    returns: Kind | None
    apply: Callable[..., Value]
    pullback: numeric.Pullback | None = None
    selector: Callable[[Value], int] | None = None

    def result_kind(self, actual: tuple[Kind, ...], where: str) -> Kind:
        if len(actual) != len(self.parameters):
            raise FormatError(f"{where} expects {len(self.parameters)} arguments")
        variable = None
        for index, (expected, received) in enumerate(
            zip(self.parameters, actual, strict=True), 1
        ):
            if expected is None:
                if variable is None:
                    variable = received
                expected = variable
            if received != expected:
                raise FormatError(
                    f"{where} argument {index} expects {expected}, got {received}"
                )
        result = self.returns if self.returns is not None else variable
        assert result is not None
        return result


def _numeric_rule(
    arity: int, apply: Callable[..., float], pullback: numeric.Pullback
) -> _Rule:
    return _Rule((Kind.NUMBER,) * arity, Kind.NUMBER, apply, pullback=pullback)


def _select_index(test: Value) -> int:
    return 1 if test else 2


def _select(test: Value, yes: Value, no: Value) -> Value:
    return (test, yes, no)[_select_index(test)]


_NUMBERS = (Kind.NUMBER, Kind.NUMBER)
_BOOLEANS = (Kind.BOOLEAN, Kind.BOOLEAN)
_RULES = {
    "add": _numeric_rule(2, operator.add, numeric.add_pullback),
    "subtract": _numeric_rule(2, operator.sub, numeric.subtract_pullback),
    "multiply": _numeric_rule(2, operator.mul, numeric.multiply_pullback),
    "divide": _numeric_rule(2, operator.truediv, numeric.divide_pullback),
    "exp": _numeric_rule(1, math.exp, numeric.exp_pullback),
    "log": _numeric_rule(1, numeric.log, numeric.log_pullback),
    "sigmoid": _numeric_rule(1, numeric.sigmoid, numeric.sigmoid_pullback),
    "softplus": _numeric_rule(1, numeric.softplus, numeric.softplus_pullback),
    "tanh": _numeric_rule(1, math.tanh, numeric.tanh_pullback),
    "sqrt": _numeric_rule(1, numeric.sqrt, numeric.sqrt_pullback),
    "less_than": _Rule(_NUMBERS, Kind.BOOLEAN, operator.lt),
    "at_least": _Rule(_NUMBERS, Kind.BOOLEAN, operator.ge),
    "equals": _Rule((None, None), Kind.BOOLEAN, operator.eq),
    "both": _Rule(_BOOLEANS, Kind.BOOLEAN, operator.and_),
    "either": _Rule(_BOOLEANS, Kind.BOOLEAN, operator.or_),
    "negate": _Rule((Kind.BOOLEAN,), Kind.BOOLEAN, operator.not_),
    "select": _Rule((Kind.BOOLEAN, None, None), None, _select, selector=_select_index),
}


@dataclass(frozen=True, slots=True)
class _Node:
    name: str
    operation: str
    dependencies: tuple[str, ...] = ()
    literal: Value | None = None
    input_name: str | None = None
    input_kind: Kind | None = None
    reused_from: str | None = field(default=None, compare=False, repr=False)


def _parse_node(raw: object) -> _Node:
    if not isinstance(raw, dict):
        raise FormatError("graph node must be an object")
    name = raw.get("id")
    if type(name) is not str or not _is_name(name):
        name = identifier(name, "node.id")
    operation = raw.get("op")
    if type(operation) is not str or not _is_name(operation):
        operation = identifier(operation, f"node {name!r}.op")
    if operation == "input":
        if raw.keys() != _INPUT_NODE_FIELDS:
            node = fields(raw, f"node {name!r}", required=_INPUT_NODE_FIELDS)
        else:
            node = raw
        try:
            kind = Kind(node["type"])
        except ValueError as error:
            raise FormatError(
                f"node {name!r} has an unknown input type {node['type']!r}"
            ) from error
        return _Node(
            name,
            operation,
            input_name=identifier(node["name"], f"node {name!r}.name"),
            input_kind=kind,
        )
    if operation == "literal":
        if raw.keys() != _LITERAL_NODE_FIELDS:
            node = fields(raw, f"node {name!r}", required=_LITERAL_NODE_FIELDS)
        else:
            node = raw
        return _Node(
            name,
            operation,
            literal=scalar(node["value"], f"node {name!r}.value"),
        )
    if operation not in _RULES:
        raise FormatError(f"node {name!r} uses unknown operation {operation!r}")
    if raw.keys() != _OPERATION_NODE_FIELDS:
        node = fields(raw, f"node {name!r}", required=_OPERATION_NODE_FIELDS)
    else:
        node = raw
    args = node["args"]
    if not isinstance(args, list):
        raise FormatError(f"node {name!r}.args must be an array of node names")
    dependencies = []
    append = dependencies.append
    for arg in args:
        if type(arg) is str and _is_name(arg):
            append(arg)
        else:
            append(identifier(arg, f"node {name!r}.args"))
    return _Node(name, operation, tuple(dependencies))


def _topological_order(nodes: Mapping[str, _Node]) -> tuple[_Node, ...]:
    edges: dict[str, list[str]] = {name: [] for name in nodes}
    remaining = {name: len(node.dependencies) for name, node in nodes.items()}
    for node in nodes.values():
        for dependency in node.dependencies:
            if dependency not in nodes:
                raise FormatError(
                    f"node {node.name!r} references unknown node {dependency!r}"
                )
            edges[dependency].append(node.name)

    ready = [name for name, count in remaining.items() if count == 0]
    position = 0
    ordered: list[_Node] = []
    append = ordered.append
    while position < len(ready):
        name = ready[position]
        position += 1
        append(nodes[name])
        for child in edges[name]:
            remaining[child] -= 1
            if remaining[child] == 0:
                ready.append(child)
    if len(ordered) != len(nodes):
        blocked = next(name for name, count in remaining.items() if count)
        raise FormatError(f"graph contains a cycle blocking node {blocked!r}")
    return tuple(ordered)


def _infer_node_kinds(
    ordered: tuple[_Node, ...],
) -> tuple[dict[str, Kind], dict[str, Kind]]:
    inputs: dict[str, Kind] = {}
    kinds: dict[str, Kind] = {}
    inferred: dict[tuple[str, tuple[Kind, ...]], Kind] = {}
    rules = _RULES
    for node in ordered:
        if node.input_name is not None:
            assert node.input_kind is not None
            if node.input_name in inputs:
                raise FormatError(f"duplicate input name {node.input_name!r}")
            kinds[node.name] = inputs[node.input_name] = node.input_kind
        elif node.literal is not None:
            kinds[node.name] = kind_of(node.literal)
        else:
            dependencies = node.dependencies
            if len(dependencies) == 1:
                arguments = (kinds[dependencies[0]],)
            elif len(dependencies) == 2:
                arguments = (kinds[dependencies[0]], kinds[dependencies[1]])
            else:
                arguments = tuple(kinds[dep] for dep in dependencies)
            key = (node.operation, arguments)
            result = inferred.get(key)
            if result is None:
                result = rules[node.operation].result_kind(
                    arguments, f"node {node.name!r}"
                )
                inferred[key] = result
            kinds[node.name] = result
    return inputs, kinds


def _share_numeric_operations(ordered: tuple[_Node, ...]) -> tuple[_Node, ...]:
    expressions: dict[tuple[str, tuple[str, ...]], str] = {}
    aliases: dict[str, str] = {}
    rules = _RULES
    aliases_get = aliases.get
    setdefault = expressions.setdefault
    compiled = []
    append = compiled.append
    for node in ordered:
        dependencies = node.dependencies
        if dependencies and rules[node.operation].returns is Kind.NUMBER:
            if len(dependencies) == 1:
                first = dependencies[0]
                key = (node.operation, (aliases_get(first, first),))
            elif len(dependencies) == 2:
                first, second = dependencies
                key = (
                    node.operation,
                    (aliases_get(first, first), aliases_get(second, second)),
                )
            else:
                key = (
                    node.operation,
                    tuple(aliases_get(name, name) for name in dependencies),
                )
            representative = setdefault(key, node.name)
            if representative != node.name:
                aliases[node.name] = representative
                node = replace(node, reused_from=representative)
        append(node)
    return tuple(compiled)


def _with_literals(
    spec: dict[str, Any], parameters: Mapping[str, Value]
) -> dict[str, Any]:
    return {
        **spec,
        "nodes": [
            {**node, "value": parameters[node["id"]]}
            if node["id"] in parameters
            else node
            for node in spec["nodes"]
        ],
    }


def _compile_program(nodes, outputs):
    positions = {node.name: index for index, node in enumerate(nodes)}
    program = []
    bindings = {}
    append = program.append
    rules = _RULES
    for node in nodes:
        if node.input_name is not None:
            append((0, node.name, None, node.input_name, None))
        elif node.literal is not None:
            append((1, node.name, None, node.literal, None))
        elif node.reused_from is not None:
            append((2, node.name, None, positions[node.reused_from], None))
        else:
            dependencies = node.dependencies
            if len(dependencies) == 1:
                positions_tuple = (positions[dependencies[0]],)
            elif len(dependencies) == 2:
                positions_tuple = (
                    positions[dependencies[0]],
                    positions[dependencies[1]],
                )
            else:
                positions_tuple = tuple(positions[name] for name in dependencies)
            rule = rules[node.operation]
            bindings[node.operation] = rule
            if len(positions_tuple) == 1:
                append(
                    (3, node.name, node.operation, rule.apply, positions_tuple[0])
                )
            elif len(positions_tuple) == 2:
                append(
                    (4, node.name, node.operation, rule.apply, positions_tuple)
                )
            else:
                append(
                    (
                        5,
                        node.name,
                        node.operation,
                        rule.apply,
                        operator.itemgetter(*positions_tuple),
                    )
                )
    output_indices = tuple(
        (alias, positions[target]) for alias, target in outputs.items()
    )
    return (
        tuple(program),
        tuple(node.name for node in nodes),
        output_indices,
        tuple(bindings.items()),
    )


@dataclass(frozen=True, slots=True)
class DecisionGraph:
    """A compiled graph whose nodes have fixed scalar input and output types."""

    fingerprint: str
    input_kinds: Mapping[str, Kind]
    output_kinds: Mapping[str, Kind]
    _nodes: tuple[_Node, ...]
    _outputs: Mapping[str, str]
    _program: tuple = field(init=False, repr=False, compare=False)
    _node_names: tuple = field(init=False, repr=False, compare=False)
    _output_indices: tuple = field(init=False, repr=False, compare=False)
    _rule_bindings: tuple = field(init=False, repr=False, compare=False)
    _input_items: tuple = field(init=False, repr=False, compare=False)
    _input_keys: frozenset = field(init=False, repr=False, compare=False)
    _direction_cache: dict = field(
        init=False, default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self):
        program, names, outputs, bindings = _compile_program(
            self._nodes, self._outputs
        )
        object.__setattr__(self, "_program", program)
        object.__setattr__(self, "_node_names", names)
        object.__setattr__(self, "_output_indices", outputs)
        object.__setattr__(self, "_rule_bindings", bindings)
        items = tuple(self.input_kinds.items())
        object.__setattr__(self, "_input_items", items)
        object.__setattr__(self, "_input_keys", frozenset(self.input_kinds))

    @classmethod
    def from_dict(cls, value: object) -> DecisionGraph:
        if not isinstance(value, dict) or value.keys() != _GRAPH_FIELDS:
            value = fields(value, "graph", required=_GRAPH_FIELDS)
        spec = value
        if spec["schema"] != GRAPH_SCHEMA:
            raise FormatError(f"graph schema must be {GRAPH_SCHEMA!r}")
        if not isinstance(spec["nodes"], list) or not spec["nodes"]:
            raise FormatError("graph.nodes must be a nonempty array")
        if not isinstance(spec["outputs"], dict) or not spec["outputs"]:
            raise FormatError("graph.outputs must be a nonempty object")

        nodes: dict[str, _Node] = {}
        for raw in spec["nodes"]:
            node = _parse_node(raw)
            if node.name in nodes:
                raise FormatError(f"duplicate node ID {node.name!r}")
            nodes[node.name] = node
        ordered = _topological_order(nodes)

        inputs, kinds = _infer_node_kinds(ordered)

        outputs: dict[str, str] = {}
        for alias, target in spec["outputs"].items():
            alias = identifier(alias, "graph.outputs key")
            target = identifier(target, f"graph.outputs.{alias}")
            if target not in nodes:
                raise FormatError(
                    f"output {alias!r} references unknown node {target!r}"
                )
            outputs[alias] = target
        fingerprint = hashlib.sha256(encode(spec).encode("ascii")).hexdigest()
        return cls(
            fingerprint,
            MappingProxyType(inputs),
            MappingProxyType({
                alias: kinds[node_id] for alias, node_id in outputs.items()
            }),
            _share_numeric_operations(ordered),
            MappingProxyType(outputs),
        )

    @classmethod
    def load(cls, path: str | Path) -> DecisionGraph:
        path = Path(path)
        cache_key = None
        revision = _file_revision(path)
        if revision is not None:
            cache_key = (os.path.abspath(path), revision)
            cached = _LOAD_CACHE.get(cache_key)
            if cached is not None:
                return cached
        try:
            graph = cls.from_dict(decode(path.read_bytes()))
        except FormatError as error:
            raise FormatError(f"{path}: {error}") from error
        if cache_key is not None and _file_revision(path) == revision:
            if len(_LOAD_CACHE) >= _LOAD_CACHE_LIMIT:
                _LOAD_CACHE.pop(next(iter(_LOAD_CACHE)), None)
            _LOAD_CACHE[cache_key] = graph
        return graph

    def _validated_inputs(self, inputs: Mapping[str, object]) -> Mapping[str, Value]:
        if (
            type(inputs) is dict
            or type(inputs) is MappingProxyType
            or isinstance(inputs, Mapping)
        ) and inputs.keys() == self._input_keys:
            supplied: dict[str, Value] = {}
            finite = math.isfinite
            for key, value in inputs.items():
                kind = type(value)
                if kind is float:
                    if finite(value):
                        supplied[key] = value
                        continue
                elif kind is bool or kind is str:
                    supplied[key] = value
                    continue
                elif kind is int:
                    try:
                        number = float(value)
                    except OverflowError:
                        pass
                    else:
                        if finite(number):
                            supplied[key] = number
                            continue
                supplied[key] = scalar(value, f"inputs.{key}")
            for name, expected_kind in self._input_items:
                actual = kind_of(supplied[name])
                if actual != expected_kind:
                    raise EvaluationError(
                        f"input {name!r} expects {expected_kind}, got {actual}"
                    )
            return supplied
        expected = self.input_kinds
        supplied = scalar_fields(inputs, "inputs")
        if missing := self._input_keys - supplied.keys():
            raise EvaluationError(f"missing inputs: {', '.join(sorted(missing))}")
        if unknown := supplied.keys() - self._input_keys:
            raise EvaluationError(f"unknown inputs: {', '.join(sorted(unknown))}")
        for name, expected_kind in self._input_items:
            actual = kind_of(supplied[name])
            if actual != expected_kind:
                raise EvaluationError(
                    f"input {name!r} expects {expected_kind}, got {actual}"
                )
        return supplied

    def evaluate(self, inputs: Mapping[str, object]) -> Evaluation:
        supplied = self._validated_inputs(inputs)
        values: list[Value] = []
        append = values.append
        rules = _RULES
        bindings = self._rule_bindings
        if len(bindings) == 1:
            operation, rule = bindings[0]
            changed = rules.get(operation) is not rule
        elif bindings:
            changed = any(
                rules.get(operation) is not rule for operation, rule in bindings
            )
        else:
            changed = False
        if changed:
            program = tuple(
                (kind, name, operation, rules[operation].apply, second)
                if kind >= 3
                else (kind, name, operation, first, second)
                for kind, name, operation, first, second in self._program
            )
        else:
            program = self._program
        isfinite = math.isfinite
        scalar_value = scalar
        for kind, name, operation, first, second in program:
            if kind >= 3:
                try:
                    if kind == 4:
                        left, right = second
                        result = first(values[left], values[right])
                    elif kind == 3:
                        result = first(values[second])
                    else:
                        result = first(*second(values))
                    if type(result) is float and not isfinite(result):
                        result = scalar_value(result, f"node {name!r} result")
                except (ArithmeticError, FormatError) as error:
                    raise EvaluationError(
                        f"node {name!r} failed: {error}"
                    ) from error
            elif kind == 0:
                result = supplied[first]
            elif kind == 1:
                result = first
            else:
                result = values[first]
            append(result)

        return Evaluation(
            MappingProxyType({
                alias: values[index]
                for alias, index in self._output_indices
            }),
            _make_steps(self._node_names, values),
        )
