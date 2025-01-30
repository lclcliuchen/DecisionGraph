"""Ordered observations used by both native and workflow task scoring."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ldp.formats import fields
from ldp.values import FormatError

from .episode import ToolTranscript
from .protocol import ToolCall, function_name
from .tools import ToolError, ToolResult


@dataclass(frozen=True, slots=True)
class ExpectedToolResult:
    tool: str
    error: ToolError | None = None

    @classmethod
    def from_dict(cls, raw: object) -> ExpectedToolResult:
        value = fields(raw, "expected tool call", required={"tool"}, optional={"error"})
        try:
            error = ToolError(value["error"]) if "error" in value else None
        except ValueError as problem:
            raise FormatError("unknown expected tool error") from problem
        return cls(function_name(value["tool"], "expected tool name"), error)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"tool": self.tool}
        if self.error is not None:
            result["error"] = self.error
        return result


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
