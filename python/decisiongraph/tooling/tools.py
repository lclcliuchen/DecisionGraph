"""Typed, side-effect-free functions for tool episode declarations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from decisiongraph.decision import EvaluationError
from decisiongraph.formats import decode, encode, fields
from decisiongraph.values import FormatError, Value, number, scalar

from .graph_tool import GraphTool
from .protocol import ToolCall, bounded_text, function_name, token

_MAX_LOOKUP_ENTRIES = 128
_MAX_LOOKUP_KEY_BYTES = 256
_MAX_LOOKUP_VALUE_BYTES = 4096


class Operation(StrEnum):
    LOOKUP = "lookup"
    ADD = "add"
    MULTIPLY = "multiply"
    GRAPH = "graph"


class ToolError(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_KEY = "unknown_key"
    NONFINITE = "nonfinite_result"
    GRAPH_EVALUATION = "graph_evaluation"
    RESULT_LIMIT = "result_limit"


def _value(raw: object, where: str) -> Value:
    value = scalar(raw, where)
    if isinstance(value, str):
        bounded_text(value, where, _MAX_LOOKUP_VALUE_BYTES)
    return value


@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    value: Value | None = None
    error: ToolError | None = None

    @classmethod
    def from_dict(cls, raw: object) -> ToolResult:
        value = fields(
            raw, "tool result", required={"call_id", "ok"}, optional={"value", "error"}
        )
        call_id = token(value["call_id"], "tool result call ID")
        if value["ok"] is True:
            fields(raw, "successful tool result", required={"call_id", "ok", "value"})
            return cls(call_id, _value(value["value"], "tool result value"))
        if value["ok"] is False:
            fields(raw, "failed tool result", required={"call_id", "ok", "error"})
            try:
                error = ToolError(value["error"])
            except ValueError as issue:
                raise FormatError("unknown tool result error") from issue
            return cls(call_id, error=error)
        raise FormatError("tool result ok must be a boolean")

    def _payload(self) -> dict[str, object]:
        return (
            {"ok": True, "value": self.value}
            if self.error is None
            else {"ok": False, "error": self.error}
        )

    def to_dict(self) -> dict[str, object]:
        return {"call_id": self.call_id, **self._payload()}

    def message(self) -> dict[str, object]:
        return {
            "role": "tool",
            "tool_call_id": self.call_id,
            "content": encode(self._payload()),
        }


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    operation: Operation
    entries: Mapping[str, Value] = field(default_factory=lambda: MappingProxyType({}))
    graph: GraphTool | None = None

    def __post_init__(self) -> None:
        if (self.operation is Operation.GRAPH) != (self.graph is not None):
            raise FormatError("graph tool operation requires a bound decision graph")

    @classmethod
    def from_dict(cls, raw: object) -> ToolSpec:
        value = fields(
            raw,
            "tool declaration",
            required={"name", "operation"},
            optional={"entries", "graph", "output", "description"},
        )
        name = function_name(value["name"], "tool name")
        try:
            operation = Operation(value["operation"])
        except ValueError as error:
            raise FormatError(f"tool {name!r} has an unknown operation") from error
        if operation is Operation.GRAPH:
            fields(
                raw,
                f"graph tool {name!r}",
                required={"name", "operation", "graph", "output", "description"},
            )
            return cls(
                name,
                operation,
                graph=GraphTool.compile(
                    value["graph"], value["output"], value["description"]
                ),
            )
        if operation is not Operation.LOOKUP:
            fields(raw, f"tool {name!r}", required={"name", "operation"})
            return cls(name, operation)
        fields(
            raw,
            f"lookup tool {name!r}",
            required={"name", "operation"},
            optional={"entries"},
        )
        entries = value.get("entries")
        if (
            not isinstance(entries, dict)
            or not 1 <= len(entries) <= _MAX_LOOKUP_ENTRIES
        ):
            raise FormatError(
                f"tool {name!r} entries must contain 1 to {_MAX_LOOKUP_ENTRIES} keys"
            )
        return cls(
            name,
            operation,
            MappingProxyType({
                bounded_text(
                    key, "lookup key", _MAX_LOOKUP_KEY_BYTES, nonempty=True
                ): _value(item, "lookup value")
                for key, item in entries.items()
            }),
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"name": self.name, "operation": self.operation}
        if self.operation is Operation.LOOKUP:
            result["entries"] = dict(self.entries)
        if self.graph is not None:
            result.update(self.graph.to_dict())
        return result

    def model_definition(self) -> dict[str, object]:
        if self.graph is not None:
            description = self.graph.description
            parameters = self.graph.parameters()
        elif self.operation is Operation.LOOKUP:
            description = "Read a scalar from the declared catalog by exact key."
            parameters = {"key": {"type": "string"}}
        else:
            description = (
                "Add two finite numbers."
                if self.operation is Operation.ADD
                else "Multiply two finite numbers."
            )
            parameters = {"left": {"type": "number"}, "right": {"type": "number"}}
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": description,
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": parameters,
                    "required": list(parameters),
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, call: ToolCall) -> ToolResult:
        try:
            raw = decode(call.arguments.encode("utf-8"))
            if self.graph is not None:
                return self._execute_graph(call.id, raw)
            if self.operation is Operation.LOOKUP:
                arguments = fields(raw, "lookup arguments", required={"key"})
                key = bounded_text(
                    arguments["key"],
                    "lookup key",
                    _MAX_LOOKUP_KEY_BYTES,
                    nonempty=True,
                )
                if key not in self.entries:
                    return ToolResult(call.id, error=ToolError.UNKNOWN_KEY)
                return ToolResult(call.id, self.entries[key])
            arguments = fields(raw, "arithmetic arguments", required={"left", "right"})
            left, right = (
                number(arguments[name], f"argument {name!r}")
                for name in ("left", "right")
            )
        except FormatError:
            return ToolResult(call.id, error=ToolError.INVALID_ARGUMENTS)
        result = left + right if self.operation is Operation.ADD else left * right
        if not math.isfinite(result):
            return ToolResult(call.id, error=ToolError.NONFINITE)
        return ToolResult(call.id, result)

    def _execute_graph(self, call_id: str, raw: object) -> ToolResult:
        assert self.graph is not None
        try:
            result = self.graph.evaluate(raw)
        except EvaluationError:
            return ToolResult(call_id, error=ToolError.GRAPH_EVALUATION)
        try:
            return ToolResult(call_id, _value(result, "tool graph result"))
        except FormatError:
            return ToolResult(call_id, error=ToolError.RESULT_LIMIT)
