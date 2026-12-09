"""Ordered observations used by both native and workflow task scoring."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import zip_longest

from decisiongraph.formats import decode, encode, fields
from decisiongraph.values import FormatError, Value, scalar_fields

from .episode import ToolTranscript
from .protocol import ToolCall, function_name
from .tools import ToolError, ToolResult, _value


@dataclass(frozen=True, slots=True)
class ExpectedToolResult:
    tool: str
    error: ToolError | None = None
    arguments: Mapping[str, Value] | None = None
    value: Value | None = None

    def __post_init__(self) -> None:
        if self.error is not None and self.value is not None:
            raise FormatError("an expected tool error cannot specify a result value")

    @classmethod
    def from_dict(cls, raw: object) -> ExpectedToolResult:
        value = fields(
            raw,
            "expected tool call",
            required={"tool"},
            optional={"error", "arguments", "value"},
        )
        try:
            error = ToolError(value["error"]) if "error" in value else None
        except ValueError as problem:
            raise FormatError("unknown expected tool error") from problem
        return cls(
            function_name(value["tool"], "expected tool name"),
            error,
            scalar_fields(value["arguments"], "expected tool arguments")
            if "arguments" in value
            else None,
            _value(value["value"], "expected tool result value")
            if "value" in value
            else None,
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"tool": self.tool}
        if self.error is not None:
            result["error"] = self.error
        if self.arguments is not None:
            result["arguments"] = dict(self.arguments)
        if self.value is not None:
            result["value"] = self.value
        return result


class WorkflowCallIssue(StrEnum):
    MISSING_CALL = "missing_call"
    UNEXPECTED_CALL = "unexpected_call"
    TOOL_NAME = "tool_name"
    TOOL_ERROR = "tool_error"
    TOOL_ARGUMENTS = "tool_arguments"
    TOOL_VALUE = "tool_value"


@dataclass(frozen=True, slots=True)
class WorkflowCallMismatch:
    issue: WorkflowCallIssue
    index: int
    expected: ExpectedToolResult | None
    actual: ExpectedToolResult | None
    model_turn: int | None = None
    call_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "issue": self.issue,
            "index": self.index,
            "expected": self.expected.to_dict() if self.expected else None,
            "actual": self.actual.to_dict() if self.actual else None,
            "model_turn": self.model_turn,
            "call_id": self.call_id,
        }


def _tool_dispatches(
    trace: ToolTranscript,
) -> Iterator[tuple[int, ToolCall, ToolResult]]:
    for turn, attempt in enumerate(trace.attempts, start=1):
        if attempt.reply is not None:
            for call, result in zip(
                attempt.reply.calls, attempt.tool_results, strict=False
            ):
                yield turn, call, result


def observed_tool_calls(trace: ToolTranscript) -> tuple[ExpectedToolResult, ...]:
    return tuple(
        ExpectedToolResult(call.name, result.error)
        for _, call, result in _tool_dispatches(trace)
    )


def _observed_arguments(call: ToolCall) -> Mapping[str, Value] | None:
    try:
        return scalar_fields(decode(call.arguments.encode("utf-8")), "tool arguments")
    except FormatError:
        return None


def _argument_json(arguments: Mapping[str, Value] | None) -> str:
    return encode(dict(arguments) if arguments is not None else None)


def _call_issue(
    expected: ExpectedToolResult | None, actual: ExpectedToolResult
) -> WorkflowCallIssue | None:
    if expected is None:
        return WorkflowCallIssue.UNEXPECTED_CALL
    if expected.tool != actual.tool:
        return WorkflowCallIssue.TOOL_NAME
    if expected.error != actual.error:
        return WorkflowCallIssue.TOOL_ERROR
    if expected.arguments is not None and _argument_json(
        expected.arguments
    ) != _argument_json(actual.arguments):
        return WorkflowCallIssue.TOOL_ARGUMENTS
    if expected.value is not None and encode(expected.value) != encode(actual.value):
        return WorkflowCallIssue.TOOL_VALUE
    return None


def _first_tool_mismatch(
    expected_calls: tuple[ExpectedToolResult, ...], transcript: ToolTranscript
) -> WorkflowCallMismatch | None:
    for index, (expected, dispatch) in enumerate(
        zip_longest(expected_calls, _tool_dispatches(transcript))
    ):
        if dispatch is None:
            return WorkflowCallMismatch(
                WorkflowCallIssue.MISSING_CALL, index, expected, None
            )
        turn, call, result = dispatch
        actual = ExpectedToolResult(
            call.name,
            result.error,
            _observed_arguments(call)
            if expected is not None and expected.arguments is not None
            else None,
            result.value
            if expected is not None and expected.value is not None
            else None,
        )
        if (issue := _call_issue(expected, actual)) is not None:
            return WorkflowCallMismatch(issue, index, expected, actual, turn, call.id)
    return None
