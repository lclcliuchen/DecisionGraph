"""Link reusable typed modules into an ordinary scalar decision graph."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .decision import GRAPH_SCHEMA, DecisionGraph, Evaluation
from .formats import decode, encode, fields
from .gradients import LiteralGradient, directional_derivatives
from .values import FormatError, Kind, identifier, number, scalar

MODULE_SCHEMA = "decisiongraph.modules.v2"
_MAX_MODULES = 64
_MAX_DECLARATIONS = 4096
_MAX_CALLS = 4096
_MAX_NODES = 4096
_MAX_PORTS = 16_384
_MAX_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ModuleOrigin:
    """Identify a generated input, parameter, or operation."""

    module: str
    path: tuple[str, ...]
    local: str
    kind: str

    def to_dict(self) -> dict[str, object]:
        return {
            "module": self.module,
            "path": list(self.path),
            "local": self.local,
            "kind": self.kind,
        }


@dataclass(frozen=True, slots=True)
class _Reference:
    name: str
    output: str | None = None

    @classmethod
    def parse(cls, raw: object, where: str) -> _Reference:
        if isinstance(raw, str):
            return cls(identifier(raw, where))
        value = fields(raw, where, required={"call", "output"})
        return cls(
            identifier(value["call"], f"{where}.call"),
            identifier(value["output"], f"{where}.output"),
        )

    def flat_id(
        self,
        local_ids: Mapping[str, str],
        call_outputs: Mapping[str, Mapping[str, str]],
    ) -> str:
        if self.output is None:
            return local_ids[self.name]
        resolved = call_outputs[self.name]
        if self.output not in resolved:
            raise FormatError(f"call {self.name!r} has no output {self.output!r}")
        return resolved[self.output]


@dataclass(frozen=True, slots=True)
class _Primitive:
    name: str
    operation: str
    arguments: tuple[_Reference, ...]
    value: object = None

    @classmethod
    def parse(cls, raw: object) -> _Primitive:
        if not isinstance(raw, dict):
            raise FormatError("module node must be an object")
        name = identifier(raw.get("id"), "module node ID")
        where = f"module node {name!r}"
        operation = identifier(raw.get("op"), f"{where}.op")
        if operation == "input":
            raise FormatError(f"{where}: declare inputs in the module input map")
        if operation == "literal":
            item = fields(raw, where, required={"id", "op", "value"})
            return cls(name, operation, (), scalar(item["value"], f"{where}.value"))
        item = fields(raw, where, required={"id", "op", "args"})
        args = item["args"]
        if not isinstance(args, list):
            raise FormatError(f"{where}.args must be an array")
        return cls(
            name,
            operation,
            tuple(_Reference.parse(arg, f"{where}.args") for arg in args),
        )

    def declaration(
        self,
        node_id: str,
        locals_: Mapping[str, str],
        calls: Mapping[str, Mapping[str, str]],
    ) -> dict[str, object]:
        if self.operation == "literal":
            return {"id": node_id, "op": self.operation, "value": self.value}
        return {
            "id": node_id,
            "op": self.operation,
            "args": [arg.flat_id(locals_, calls) for arg in self.arguments],
        }


def _object(raw: object, where: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise FormatError(f"{where} must be an object")
    return {identifier(key, where): value for key, value in raw.items()}


def _array(raw: object, where: str) -> list[object]:
    if not isinstance(raw, list):
        raise FormatError(f"{where} must be an array")
    return raw


def _references(raw: object, where: str) -> dict[str, _Reference]:
    return {
        name: _Reference.parse(value, f"{where}.{name}")
        for name, value in sorted(_object(raw, where).items())
    }


@dataclass(frozen=True, slots=True)
class _Call:
    name: str
    target: str
    inputs: Mapping[str, _Reference]

    @classmethod
    def parse(cls, raw: object) -> _Call:
        item = fields(raw, "module call", required={"id", "module", "inputs"})
        name = identifier(item["id"], "module call ID")
        return cls(
            name,
            identifier(item["module"], f"module call {name!r}.module"),
            _references(item["inputs"], f"module call {name!r}.inputs"),
        )


def _kind(raw: object, port: str) -> Kind:
    if not isinstance(raw, str):
        raise FormatError(f"input {port!r} has unknown type {raw!r}")
    try:
        return Kind(raw)
    except ValueError as error:
        raise FormatError(f"input {port!r} has unknown type {raw!r}") from error


def _order(dependencies: Mapping[str, Iterable[str]], where: str) -> tuple[str, ...]:
    try:
        return tuple(TopologicalSorter(dict(dependencies)).static_order())
    except CycleError as error:
        raise FormatError(
            f"{where} contains a cycle: {' -> '.join(error.args[1])}"
        ) from error


@dataclass(frozen=True, slots=True)
class _Module:
    name: str
    inputs: Mapping[str, Kind]
    parameters: Mapping[str, float]
    nodes: Mapping[str, _Primitive]
    calls: Mapping[str, _Call]
    outputs: Mapping[str, _Reference]
    order: tuple[str, ...]

    @classmethod
    def parse(cls, name: str, raw: object) -> _Module:
        where = f"module {name!r}"
        item = fields(
            raw,
            where,
            required={"inputs", "outputs"},
            optional={"parameters", "nodes", "calls"},
        )
        inputs = {
            port: _kind(value, port)
            for port, value in sorted(
                _object(item["inputs"], f"{where}.inputs").items()
            )
        }
        parameters = {
            key: number(value, f"{where}.parameters.{key}")
            for key, value in sorted(
                _object(item.get("parameters", {}), f"{where}.parameters").items()
            )
        }
        nodes = tuple(
            _Primitive.parse(value)
            for value in _array(item.get("nodes", []), f"{where}.nodes")
        )
        calls = tuple(
            _Call.parse(value)
            for value in _array(item.get("calls", []), f"{where}.calls")
        )
        outputs = _references(item["outputs"], f"{where}.outputs")
        if not outputs:
            raise FormatError(f"{where} requires at least one output")
        names = [
            *inputs,
            *parameters,
            *(node.name for node in nodes),
            *(call.name for call in calls),
        ]
        if len(set(names)) != len(names):
            raise FormatError(
                f"{where} has duplicate input, parameter, node or call names"
            )
        node_map = {node.name: node for node in nodes}
        call_map = {call.name: call for call in calls}
        order = _local_order(
            where,
            set(inputs) | set(parameters) | node_map.keys(),
            node_map,
            call_map,
            outputs,
        )
        return cls(name, inputs, parameters, node_map, call_map, outputs, order)

    @property
    def size(self) -> int:
        return (
            len(self.inputs)
            + len(self.parameters)
            + len(self.nodes)
            + len(self.calls)
            + len(self.outputs)
            + sum(len(node.arguments) for node in self.nodes.values())
            + sum(len(call.inputs) for call in self.calls.values())
        )


def _local_order(
    where: str,
    values: set[str],
    nodes: Mapping[str, _Primitive],
    calls: Mapping[str, _Call],
    outputs: Mapping[str, _Reference],
) -> tuple[str, ...]:
    components = nodes.keys() | calls.keys()

    def sources(references: Iterable[_Reference]) -> tuple[str, ...]:
        dependencies = set()
        for reference in references:
            valid = values if reference.output is None else calls
            if reference.name not in valid:
                raise FormatError(
                    f"{where} references unknown value or call {reference.name!r}"
                )
            if reference.name in components:
                dependencies.add(reference.name)
        return tuple(sorted(dependencies))

    sources(outputs.values())
    graph = {
        name: sources(
            nodes[name].arguments if name in nodes else calls[name].inputs.values()
        )
        for name in sorted(components)
    }
    return _order(graph, where)


def _flat_name(prefix: str, *parts: str) -> str:
    return prefix + "_" + "_".join(f"{len(part)}_{part}" for part in parts)


def _input(node_id: str, port: str, kind: Kind) -> dict[str, object]:
    return {"id": node_id, "op": "input", "name": port, "type": kind}


def _contract(
    module: _Module,
    modules: Mapping[str, _Module],
    established: Mapping[str, Mapping[str, Kind]],
) -> Mapping[str, Kind]:
    """Use a small scalar graph to check ports against the existing operation rules."""
    locals_ = {
        key: _flat_name("local", key)
        for key in (*module.inputs, *module.parameters, *module.nodes)
    }
    nodes = [
        _input(locals_[key], locals_[key], kind) for key, kind in module.inputs.items()
    ]
    nodes.extend(
        {"id": locals_[key], "op": "literal", "value": value}
        for key, value in module.parameters.items()
    )
    calls = {}
    port_count = len(locals_)
    for call in module.calls.values():
        ports = established[call.target]
        port_count += len(ports)
        if port_count > _MAX_PORTS:
            raise FormatError(f"module type check exceeds {_MAX_PORTS:,} port values")
        calls[call.name] = {
            alias: _flat_name("result", call.name, alias) for alias in ports
        }
        nodes.extend(
            _input(node_id, node_id, ports[alias])
            for alias, node_id in calls[call.name].items()
        )
    nodes.extend(
        node.declaration(locals_[node.name], locals_, calls)
        for node in module.nodes.values()
    )
    taps = {
        _flat_name("output", alias): reference.flat_id(locals_, calls)
        for alias, reference in module.outputs.items()
    }
    expected = {}
    for call in module.calls.values():
        required = modules[call.target].inputs
        if required.keys() != call.inputs.keys():
            missing = sorted(required.keys() - call.inputs.keys())
            unknown = sorted(call.inputs.keys() - required.keys())
            raise FormatError(
                f"call {call.name!r} input ports differ (missing {missing}, unknown {unknown})"
            )
        for name, reference in call.inputs.items():
            alias = _flat_name("binding", call.name, name)
            taps[alias] = reference.flat_id(locals_, calls)
            expected[alias] = (call.name, name, required[name])
    graph = DecisionGraph.from_dict({
        "schema": GRAPH_SCHEMA,
        "nodes": nodes,
        "outputs": taps,
    })
    for alias, (call_name, port, kind) in expected.items():
        actual = graph.output_kinds[alias]
        if actual != kind:
            raise FormatError(
                f"call {call_name!r} input {port!r} expects {kind}, got {actual}"
            )
    return {
        alias: graph.output_kinds[_flat_name("output", alias)]
        for alias in module.outputs
    }


def _validate_modules(modules: Mapping[str, _Module]) -> None:
    dependencies = {}
    for name, module in modules.items():
        used = {call.target for call in module.calls.values()}
        if unknown := used - modules.keys():
            raise FormatError(
                f"module {name!r} calls undeclared module {min(unknown)!r}"
            )
        dependencies[name] = tuple(sorted(used))
    contracts: dict[str, Mapping[str, Kind]] = {}
    for name in _order(dependencies, "module dependency graph"):
        try:
            contracts[name] = _contract(modules[name], modules, contracts)
        except FormatError as error:
            raise FormatError(f"module {name!r}: {error}") from error


class _Linker:
    def __init__(self, modules: Mapping[str, _Module]):
        self.modules = modules
        self.nodes: list[dict[str, object]] = []
        self.parameters: dict[str, str] = {}
        self.provenance: dict[str, ModuleOrigin] = {}
        self.calls = 0
        self.ports = 0

    def add(self, node_id: str, node: dict[str, object], origin: ModuleOrigin) -> None:
        if len(self.nodes) >= _MAX_NODES:
            raise FormatError(f"module graph expansion exceeds {_MAX_NODES:,} nodes")
        self.nodes.append(node)
        self.provenance[node_id] = origin

    def parameter(self, module: str, key: str, value: float) -> str:
        qualified = f"{module}.{key}"
        if qualified not in self.parameters:
            node_id = _flat_name("parameter", module, key)
            self.add(
                node_id,
                {"id": node_id, "op": "literal", "value": value},
                ModuleOrigin(module, (), key, "parameter"),
            )
            self.parameters[qualified] = node_id
        return self.parameters[qualified]

    def expand(
        self, name: str, path: tuple[str, ...], bindings: dict[str, str]
    ) -> dict[str, str]:
        self.calls += 1
        if self.calls > _MAX_CALLS:
            raise FormatError(
                f"module graph expansion exceeds {_MAX_CALLS:,} instances"
            )
        module = self.modules[name]
        self.ports += len(module.outputs)
        if self.ports > _MAX_PORTS:
            raise FormatError(
                f"module graph expansion exceeds {_MAX_PORTS:,} output ports"
            )
        locals_ = dict(bindings)
        locals_.update({
            key: self.parameter(name, key, value)
            for key, value in module.parameters.items()
        })
        calls: dict[str, dict[str, str]] = {}
        for local in module.order:
            if local in module.calls:
                call = module.calls[local]
                ports = {
                    key: reference.flat_id(locals_, calls)
                    for key, reference in call.inputs.items()
                }
                calls[local] = self.expand(call.target, (*path, local), ports)
            else:
                node_id = _flat_name("node", *path, local)
                declaration = module.nodes[local].declaration(node_id, locals_, calls)
                self.add(node_id, declaration, ModuleOrigin(name, path, local, "node"))
                locals_[local] = node_id
        return {
            alias: reference.flat_id(locals_, calls)
            for alias, reference in module.outputs.items()
        }

    def graph_document(self, entry: str) -> dict[str, object]:
        inputs = {}
        for name, kind in self.modules[entry].inputs.items():
            node_id = _flat_name("input", entry, name)
            self.add(
                node_id,
                _input(node_id, name, kind),
                ModuleOrigin(entry, (entry,), name, "input"),
            )
            inputs[name] = node_id
        outputs = self.expand(entry, (entry,), inputs)
        return {"schema": GRAPH_SCHEMA, "nodes": self.nodes, "outputs": outputs}


@dataclass(frozen=True, slots=True)
class ModuleGraph:
    """A typed module declaration and its ordinary compiled decision graph."""

    entry: str
    fingerprint: str
    graph: DecisionGraph
    parameters: Mapping[str, str]
    provenance: Mapping[str, ModuleOrigin]
    _document: dict[str, object]

    @classmethod
    def from_dict(cls, raw: object) -> ModuleGraph:
        spec = fields(raw, "module graph", required={"schema", "entry", "modules"})
        if spec["schema"] != MODULE_SCHEMA:
            raise FormatError(f"module graph schema must be {MODULE_SCHEMA!r}")
        entry = identifier(spec["entry"], "module graph entry")
        declarations = _object(spec["modules"], "module graph names")
        if not 1 <= len(declarations) <= _MAX_MODULES:
            raise FormatError(f"module graph requires 1 to {_MAX_MODULES} modules")
        if entry not in declarations:
            raise FormatError(f"entry module {entry!r} is not declared")
        modules = {
            name: _Module.parse(name, body)
            for name, body in sorted(declarations.items())
        }
        if sum(item.size for item in modules.values()) > _MAX_DECLARATIONS:
            raise FormatError(
                f"module graph exceeds {_MAX_DECLARATIONS:,} declarations"
            )
        _validate_modules(modules)
        linker = _Linker(modules)
        document = linker.graph_document(entry)
        fingerprint = hashlib.sha256(encode(spec).encode("ascii")).hexdigest()
        return cls(
            entry,
            fingerprint,
            DecisionGraph.from_dict(document),
            MappingProxyType(linker.parameters),
            MappingProxyType(linker.provenance),
            document,
        )

    @classmethod
    def load(cls, path: str | Path) -> ModuleGraph:
        path = Path(path)
        with path.open("rb") as handle:
            payload = handle.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise FormatError(f"{path}: module graph exceeds {_MAX_BYTES:,} bytes")
        try:
            return cls.from_dict(decode(payload))
        except FormatError as error:
            raise FormatError(f"{path}: {error}") from error

    def to_graph_dict(self) -> dict[str, object]:
        """Return a writable scalar graph declaration."""
        return deepcopy(self._document)

    def evaluate(self, inputs: Mapping[str, object]) -> Evaluation:
        return self.graph.evaluate(inputs)

    def gradients(
        self,
        inputs: Mapping[str, object],
        outputs: Mapping[str, object],
        *,
        parameters: Iterable[str] | None = None,
    ) -> dict[str, float]:
        if isinstance(parameters, str):
            raise FormatError("module parameter IDs must be an iterable of names")
        names = tuple(self.parameters if parameters is None else parameters)
        for name in names:
            if not isinstance(name, str) or name not in self.parameters:
                raise FormatError(f"unknown module parameter {name!r}")
        if len(set(names)) != len(names):
            raise FormatError("module parameter IDs must be unique")
        cotangents = {}
        for alias, value in outputs.items():
            if self.graph.output_kinds.get(alias) is not Kind.NUMBER:
                raise FormatError(
                    f"module gradient output {alias!r} must name a numeric port"
                )
            if weight := number(value, f"module output {alias!r} cotangent"):
                cotangents[alias] = weight
        if not cotangents:
            self.evaluate(inputs)
            return dict.fromkeys(names, 0.0)

        ports = self._document["outputs"]
        assert isinstance(ports, dict)
        projected = DecisionGraph.from_dict({
            **self._document,
            "outputs": {name: ports[name] for name in cotangents},
        })
        derivative = LiteralGradient(
            projected, (self.parameters[name] for name in names)
        )
        result = derivative.apply(self.evaluate(inputs), cotangents)
        return {name: result[self.parameters[name]] for name in names}

    def directional_derivatives(
        self,
        inputs: Mapping[str, object],
        *,
        input_directions: Mapping[str, object] | None = None,
        parameter_directions: Mapping[str, object] | None = None,
        outputs: Iterable[str] | None = None,
    ) -> dict[str, float]:
        literals = {}
        if parameter_directions is not None:
            if not isinstance(parameter_directions, Mapping):
                raise FormatError("module parameter directions must be an object")
            for name, value in parameter_directions.items():
                if not isinstance(name, str) or name not in self.parameters:
                    raise FormatError(f"unknown module parameter {name!r}")
                literals[self.parameters[name]] = value
        return directional_derivatives(
            self.graph,
            inputs,
            input_directions=input_directions,
            literal_directions=literals,
            outputs=outputs,
        )
