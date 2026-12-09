"""Portable local tool workflows with validated dependencies and bounded paths."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from decisiongraph.formats import decode, document_hash, encode, fields
from decisiongraph.values import (
    FormatError,
    Kind,
    Value,
    identifier,
    kind_of,
    scalar,
    scalar_fields,
)

from .episode import MAX_MODEL_TURNS
from .graph_tool import GraphTool
from .protocol import (
    MAX_CALLS_PER_REPLY,
    MAX_MESSAGE_BYTES,
    bounded_text,
    function_name,
)

_SCHEMA = "decisiongraph.tool-workflow.v2"
_MAX_DOCUMENT_BYTES = 64 * 1024
_MAX_OBJECT_FIELDS = 32
_MAX_BRANCHES = 8
_MIN_GROUP_CALLS = 2


def _name(value: object, where: str) -> str:
    return bounded_text(identifier(value, where), where, 64)


def _output_values(raw: object, where: str) -> Mapping[str, Value]:
    if not isinstance(raw, dict) or not 1 <= len(raw) <= _MAX_OBJECT_FIELDS:
        raise FormatError(
            f"{where} must contain 1 to {_MAX_OBJECT_FIELDS} named values"
        )
    values = scalar_fields(raw, where)
    for name, value in values.items():
        bounded_text(name, "workflow output name", 64)
        if isinstance(value, str):
            bounded_text(value, f"{where}.{name}", MAX_MESSAGE_BYTES)
    return values


@dataclass(frozen=True, slots=True)
class _Reference:
    source: str
    name: str


_Binding = Value | _Reference


def _binding(raw: object) -> _Binding:
    if isinstance(raw, dict):
        document = fields(
            raw, "workflow reference", required=set(), optional={"input", "result"}
        )
        if len(document) != 1:
            raise FormatError("workflow reference requires exactly one input or result")
        source, name = next(iter(document.items()))
        return _Reference(source, _name(name, f"workflow {source} reference"))
    value = scalar(raw, "workflow scalar")
    if isinstance(value, str):
        bounded_text(value, "workflow text", MAX_MESSAGE_BYTES)
    return value


def _serialize(binding: _Binding) -> object:
    return (
        {binding.source: binding.name} if isinstance(binding, _Reference) else binding
    )


def _message_parts(raw: object, where: str) -> tuple[_Binding, ...]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= _MAX_OBJECT_FIELDS:
        raise FormatError(f"{where} must have at least one bounded part")
    return tuple(_binding(value) for value in raw)


@dataclass(frozen=True, slots=True)
class _Branch:
    value: Value
    next: str

    @classmethod
    def from_dict(cls, raw: object) -> _Branch:
        document = fields(raw, "workflow result branch", required={"equals", "next"})
        return cls(
            scalar(document["equals"], "workflow branch value"),
            _name(document["next"], "workflow branch state"),
        )

    def to_dict(self) -> dict[str, object]:
        return {"equals": self.value, "next": self.next}


@dataclass(frozen=True, slots=True)
class _Call:
    id: str
    tool: str
    arguments: Mapping[str, _Binding]

    @classmethod
    def from_dict(cls, raw: object) -> _Call:
        return _parse_call(
            fields(raw, "workflow call", required={"id", "tool", "arguments"})
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "tool": self.tool,
            "arguments": {
                name: _serialize(value) for name, value in self.arguments.items()
            },
        }


def _parse_call(document: Mapping[str, object]) -> _Call:
    arguments = document["arguments"]
    if not isinstance(arguments, dict) or len(arguments) > _MAX_OBJECT_FIELDS:
        raise FormatError("workflow arguments must be a bounded object")
    values = MappingProxyType({
        _name(key, "workflow argument"): _binding(value)
        for key, value in arguments.items()
    })
    return _Call(
        _name(document["id"], "workflow call ID"),
        function_name(document["tool"], "workflow tool name"),
        values,
    )


@dataclass(frozen=True, slots=True)
class _Invoke(_Call):
    next: str
    on_error: str
    branches: tuple[_Branch, ...]

    @classmethod
    def from_dict(cls, raw: object) -> _Invoke:
        document = fields(
            raw,
            "workflow tool step",
            required={"id", "tool", "arguments", "next", "on_error"},
            optional={"branches"},
        )
        call = _parse_call(document)
        branches = document.get("branches", [])
        if not isinstance(branches, list) or len(branches) > _MAX_BRANCHES:
            raise FormatError("workflow branches must be a bounded array")
        rules = tuple(_Branch.from_dict(item) for item in branches)
        if len({(kind_of(rule.value), rule.value) for rule in rules}) != len(rules):
            raise FormatError("workflow branch values must be unique")
        return cls(
            call.id,
            call.tool,
            call.arguments,
            _name(document["next"], "workflow success state"),
            _name(document["on_error"], "workflow error state"),
            rules,
        )

    @property
    def calls(self) -> tuple[_Call, ...]:
        return (self,)

    def successors(self) -> tuple[tuple[str, bool], ...]:
        return (
            (self.next, True),
            (self.on_error, False),
            *((rule.next, True) for rule in self.branches),
        )

    def bindings(self) -> Iterable[_Binding]:
        return self.arguments.values()

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            **_Call.to_dict(self),
            "next": self.next,
            "on_error": self.on_error,
        }
        if self.branches:
            document["branches"] = [item.to_dict() for item in self.branches]
        return document


@dataclass(frozen=True, slots=True)
class _CallGroup:
    id: str
    calls: tuple[_Call, ...]
    next: str
    on_error: str

    @classmethod
    def from_dict(cls, raw: object) -> _CallGroup:
        document = fields(
            raw, "workflow call group", required={"id", "calls", "next", "on_error"}
        )
        calls = document["calls"]
        if (
            not isinstance(calls, list)
            or not _MIN_GROUP_CALLS <= len(calls) <= MAX_CALLS_PER_REPLY
        ):
            raise FormatError(
                f"workflow call group requires {_MIN_GROUP_CALLS} to {MAX_CALLS_PER_REPLY} calls"
            )
        return cls(
            _name(document["id"], "workflow group ID"),
            tuple(_Call.from_dict(call) for call in calls),
            _name(document["next"], "workflow success state"),
            _name(document["on_error"], "workflow error state"),
        )

    def successors(self) -> tuple[tuple[str, bool], ...]:
        return ((self.next, True), (self.on_error, False))

    def bindings(self) -> Iterable[_Binding]:
        return (value for call in self.calls for value in call.arguments.values())

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "calls": [call.to_dict() for call in self.calls],
            "next": self.next,
            "on_error": self.on_error,
        }


@dataclass(frozen=True, slots=True)
class _Answer:
    id: str
    parts: tuple[_Binding, ...]
    outputs: Mapping[str, _Binding]
    json_answer: bool = False

    @classmethod
    def from_dict(cls, raw: object) -> _Answer:
        json_answer = isinstance(raw, dict) and "answer_json" in raw
        parts: tuple[_Binding, ...]
        if json_answer:
            document = fields(
                raw, "workflow JSON answer", required={"id", "answer_json"}
            )
            parts = ()
            outputs = document["answer_json"]
        else:
            document = fields(
                raw, "workflow answer", required={"id", "answer"}, optional={"outputs"}
            )
            parts = _message_parts(document["answer"], "workflow answer")
            outputs = document.get("outputs", {})
        if (
            not isinstance(outputs, dict)
            or len(outputs) > _MAX_OBJECT_FIELDS
            or ((json_answer or "outputs" in document) and not outputs)
        ):
            raise FormatError(
                "workflow answer outputs must be a nonempty bounded object"
            )
        return cls(
            _name(document["id"], "workflow answer ID"),
            parts,
            MappingProxyType({
                _name(name, "workflow output name"): _binding(value)
                for name, value in outputs.items()
            }),
            json_answer,
        )

    def successors(self) -> tuple[tuple[str, bool], ...]:
        return ()

    def bindings(self) -> Iterable[_Binding]:
        return (*self.parts, *self.outputs.values())

    def to_dict(self) -> dict[str, object]:
        outputs = {name: _serialize(value) for name, value in self.outputs.items()}
        if self.json_answer:
            return {"id": self.id, "answer_json": outputs}
        document: dict[str, object] = {
            "id": self.id,
            "answer": [_serialize(value) for value in self.parts],
        }
        if outputs:
            document["outputs"] = outputs
        return document


@dataclass(frozen=True, slots=True)
class _GraphCondition:
    predicate: GraphTool
    arguments: Mapping[str, _Binding]

    @classmethod
    def from_dict(cls, raw: object) -> _GraphCondition:
        document = fields(
            raw, "workflow graph condition", required={"graph", "output", "arguments"}
        )
        predicate = GraphTool.compile(
            document["graph"], document["output"], "Workflow branch condition."
        )
        if predicate.graph.output_kinds[predicate.output] is not Kind.BOOLEAN:
            raise FormatError("workflow graph condition must select a boolean output")
        arguments = fields(
            document["arguments"],
            "workflow graph condition arguments",
            required=set(predicate.graph.input_kinds),
        )
        return cls(
            predicate,
            MappingProxyType({
                name: _binding(value) for name, value in arguments.items()
            }),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "graph": decode(self.predicate.source),
            "output": self.predicate.output,
            "arguments": {
                name: _serialize(value) for name, value in self.arguments.items()
            },
        }


@dataclass(frozen=True, slots=True)
class _BranchStep:
    id: str
    condition: _Binding | _GraphCondition
    when_true: str
    when_false: str
    on_error: str | None = None

    @classmethod
    def from_dict(cls, raw: object) -> _BranchStep:
        document = fields(
            raw,
            "workflow branch step",
            required={"id", "condition", "when_true", "when_false"},
            optional={"on_error"},
        )
        raw_condition = document["condition"]
        condition = (
            _GraphCondition.from_dict(raw_condition)
            if isinstance(raw_condition, dict) and "graph" in raw_condition
            else _binding(raw_condition)
        )
        on_error = None
        if "on_error" in document:
            if not isinstance(condition, _GraphCondition):
                raise FormatError("workflow branch on_error requires a graph condition")
            on_error = _name(document["on_error"], "workflow branch error target")
        return cls(
            _name(document["id"], "workflow branch ID"),
            condition,
            _name(document["when_true"], "workflow true branch target"),
            _name(document["when_false"], "workflow false branch target"),
            on_error,
        )

    def successors(self) -> tuple[tuple[str, bool], ...]:
        targets = ((self.when_true, False), (self.when_false, False))
        return (
            (*targets, (self.on_error, False)) if self.on_error is not None else targets
        )

    def bindings(self) -> Iterable[_Binding]:
        if isinstance(self.condition, _GraphCondition):
            return self.condition.arguments.values()
        return (self.condition,)

    def to_dict(self) -> dict[str, object]:
        condition = (
            self.condition.to_dict()
            if isinstance(self.condition, _GraphCondition)
            else _serialize(self.condition)
        )
        document = {
            "id": self.id,
            "condition": condition,
            "when_true": self.when_true,
            "when_false": self.when_false,
        }
        if self.on_error is not None:
            document["on_error"] = self.on_error
        return document


_CallStep = _Invoke | _CallGroup
_Step = _CallStep | _Answer | _BranchStep


def _step(raw: object) -> _Step:
    if isinstance(raw, dict):
        if "answer" in raw or "answer_json" in raw:
            return _Answer.from_dict(raw)
        if "calls" in raw:
            return _CallGroup.from_dict(raw)
        if "condition" in raw:
            return _BranchStep.from_dict(raw)
    return _Invoke.from_dict(raw)


def _order(steps: Mapping[str, _Step], start: str) -> tuple[str, ...]:
    active: set[str] = set()
    visited: set[str] = set()
    ordered = []

    def visit(name: str) -> None:
        if name not in steps:
            raise FormatError(f"workflow references unknown step {name!r}")
        if name in active:
            raise FormatError(f"workflow contains a cycle at step {name!r}")
        if name in visited:
            return
        active.add(name)
        for target, _success in steps[name].successors():
            visit(target)
        active.remove(name)
        visited.add(name)
        ordered.append(name)

    visit(start)
    if unvisited := steps.keys() - visited:
        raise FormatError(f"workflow step {min(unvisited)!r} is unreachable")
    return tuple(reversed(ordered))


def _verify_references(
    steps: Mapping[str, _Step], start: str, inputs: Mapping[str, Kind]
) -> None:
    available: dict[str, set[str]] = {start: set()}
    for name in _order(steps, start):
        step = steps[name]
        known = available[name]
        for reference in step.bindings():
            if isinstance(reference, _Reference):
                usable = inputs if reference.source == "input" else known
                if reference.name not in usable:
                    raise FormatError(
                        f"workflow step {name!r} cannot read {reference.source} {reference.name!r}"
                    )
        results = (
            {call.id for call in step.calls} if isinstance(step, _CallStep) else set()
        )
        for target, success in step.successors():
            outgoing = known | (results if success else set())
            available.setdefault(target, outgoing).intersection_update(outgoing)


def _verify_call_ids(steps: Mapping[str, _Step]) -> None:
    used = set(steps)
    for step in steps.values():
        if isinstance(step, _CallGroup):
            for call in step.calls:
                if call.id in used:
                    raise FormatError(f"workflow call ID {call.id!r} is already in use")
                used.add(call.id)


def _input_kind(raw: object, name: str) -> Kind:
    if not isinstance(raw, str):
        raise FormatError(f"workflow input {name!r} requires a type name")
    try:
        return Kind(raw)
    except ValueError as error:
        raise FormatError(f"workflow input {name!r} has an unsupported type") from error


def _input_message(raw: object, inputs: Mapping[str, Kind]) -> tuple[_Binding, ...]:
    parts = _message_parts(raw, "workflow input message")
    for part in parts:
        if isinstance(part, _Reference) and (
            part.source != "input" or part.name not in inputs
        ):
            raise FormatError("workflow input message can only read declared inputs")
    return parts


@dataclass(frozen=True, slots=True)
class ToolWorkflow:
    """Acyclic local calls and answer rules with typed input and result references."""

    start: str
    inputs: Mapping[str, Kind]
    steps: Mapping[str, _Step]
    input_message: tuple[_Binding, ...] = ()

    @classmethod
    def from_dict(cls, raw: object) -> ToolWorkflow:
        document = fields(
            raw,
            "tool workflow",
            required={"schema", "start", "inputs", "steps"},
            optional={"input_message"},
        )
        if document["schema"] != _SCHEMA:
            raise FormatError(f"tool workflow schema must be {_SCHEMA!r}")
        inputs = document["inputs"]
        steps = document["steps"]
        if not isinstance(inputs, dict) or len(inputs) > _MAX_OBJECT_FIELDS:
            raise FormatError("workflow inputs must be a bounded type mapping")
        if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_MODEL_TURNS:
            raise FormatError(f"workflow requires 1 to {MAX_MODEL_TURNS} steps")
        declared = MappingProxyType({
            _name(name, "workflow input"): _input_kind(kind, name)
            for name, kind in inputs.items()
        })
        parsed = tuple(_step(item) for item in steps)
        indexed = MappingProxyType({item.id: item for item in parsed})
        if len(indexed) != len(parsed):
            raise FormatError("workflow step IDs must be unique")
        _verify_call_ids(indexed)
        start = _name(document["start"], "workflow start state")
        _verify_references(indexed, start, declared)
        message = (
            _input_message(document["input_message"], declared)
            if "input_message" in document
            else ()
        )
        result = cls(start, declared, indexed, message)
        if len(encode(result.to_dict())) > _MAX_DOCUMENT_BYTES:
            raise FormatError(f"tool workflow exceeds {_MAX_DOCUMENT_BYTES:,} bytes")
        return result

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": _SCHEMA,
            "start": self.start,
            "inputs": dict(self.inputs),
            "steps": [item.to_dict() for item in self.steps.values()],
        }
        if self.input_message:
            result["input_message"] = [
                _serialize(value) for value in self.input_message
            ]
        return result

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())
