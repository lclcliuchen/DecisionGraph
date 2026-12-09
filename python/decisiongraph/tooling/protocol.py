"""Validated text and function-call messages for local tool episodes."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from decisiongraph.formats import decode, fields
from decisiongraph.values import FormatError

MAX_MESSAGE_BYTES = 16 * 1024
MAX_ARGUMENT_BYTES = 8 * 1024
MAX_CALLS_PER_REPLY = 32
MAX_EPISODE_TOOL_CALLS = 128
MAX_INITIAL_MESSAGES = 8
MAX_REQUEST_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 512 * 1024
_FIRST_TOKEN_CHARACTER = ord("!")
_LAST_TOKEN_CHARACTER = ord("~")
_FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_DIGEST = re.compile(r"[a-f0-9]{64}")


def bounded_text(
    value: object, where: str, limit: int, *, nonempty: bool = False
) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise FormatError(f"{where} must be {'nonempty ' if nonempty else ''}text")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise FormatError(f"{where} must be valid Unicode") from error
    if size > limit:
        raise FormatError(f"{where} exceeds {limit:,} UTF-8 bytes")
    return value


def token(value: object, where: str, limit: int = 128) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= limit
        or any(
            not _FIRST_TOKEN_CHARACTER <= ord(character) <= _LAST_TOKEN_CHARACTER
            for character in value
        )
    ):
        raise FormatError(
            f"{where} must be a printable ASCII token, up to {limit} bytes"
        )
    return value


def function_name(value: object, where: str) -> str:
    if not isinstance(value, str) or _FUNCTION_NAME.fullmatch(value) is None:
        raise FormatError(
            f"{where} must contain 1 to 64 letters, digits, underscores or dashes"
        )
    return value


def digest(value: object, where: str) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise FormatError(f"{where} must be a lowercase SHA-256 digest")
    return value


class FinishReason(StrEnum):
    STOP = "stop"
    CALLS = "tool_calls"
    LENGTH = "length"
    FILTERED = "content_filter"


class ModelErrorCode(StrEnum):
    TRANSPORT = "transport_error"
    HTTP = "http_error"
    REDIRECT = "redirect"
    INVALID_REPLY = "invalid_response"
    BODY_LIMIT = "response_too_large"
    FIXTURE_END = "fixture_exhausted"
    FIXTURE_REQUEST = "fixture_request_mismatch"


class ModelError(ValueError):
    """A typed model-attempt failure, independent of server or credential text."""

    def __init__(self, code: ModelErrorCode):
        self.code = code
        super().__init__(code.value)


@dataclass(frozen=True, slots=True)
class PromptMessage:
    role: str
    content: str

    @classmethod
    def from_dict(cls, raw: object) -> PromptMessage:
        value = fields(raw, "initial message", required={"role", "content"})
        role = value["role"]
        if not isinstance(role, str) or role not in {"system", "developer", "user"}:
            raise FormatError(
                "initial message roles must be system, developer, or user"
            )
        return cls(
            role,
            bounded_text(
                value["content"], "message content", MAX_MESSAGE_BYTES, nonempty=True
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    @classmethod
    def from_dict(cls, raw: object) -> ToolCall:
        value = fields(raw, "tool call", required={"id", "type", "function"})
        if value["type"] != "function":
            raise FormatError("tool call type must be function")
        function = fields(
            value["function"], "function call", required={"name", "arguments"}
        )
        return cls(
            token(value["id"], "tool call ID"),
            function_name(function["name"], "tool function name"),
            bounded_text(function["arguments"], "tool arguments", MAX_ARGUMENT_BYTES),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


def _reply_calls(
    raw_calls: object, finish: FinishReason, content: str | None, refusal: str | None
) -> tuple[ToolCall, ...]:
    if not isinstance(raw_calls, list) or len(raw_calls) > MAX_CALLS_PER_REPLY:
        raise FormatError(
            f"tool_calls must be an array of at most {MAX_CALLS_PER_REPLY} entries"
        )
    if finish in {FinishReason.LENGTH, FinishReason.FILTERED}:
        # Interrupted replies may contain partial arguments that cannot run.
        return ()
    if finish is FinishReason.STOP:
        if raw_calls or not (refusal or (content and content.strip())):
            raise FormatError("stop requires text or a refusal without tool calls")
        return ()
    if refusal is not None or not raw_calls:
        raise FormatError("tool_calls finish requires calls without a refusal")
    calls = tuple(ToolCall.from_dict(raw_call) for raw_call in raw_calls)
    if len({call.id for call in calls}) != len(calls):
        raise FormatError("tool call IDs must be unique")
    return calls


@dataclass(frozen=True, slots=True)
class AssistantReply:
    finish_reason: FinishReason
    content: str | None
    refusal: str | None
    calls: tuple[ToolCall, ...]

    @classmethod
    def from_dict(cls, raw: object) -> AssistantReply:
        value = fields(raw, "model reply", required={"finish_reason", "message"})
        try:
            finish = FinishReason(value["finish_reason"])
        except ValueError as error:
            raise FormatError("unexpected model finish reason") from error
        message = fields(
            value["message"],
            "assistant message",
            required={"role"},
            optional={"content", "refusal", "tool_calls"},
        )
        if message["role"] != "assistant":
            raise FormatError("model message role must be assistant")
        content = message.get("content")
        if content is not None:
            content = bounded_text(content, "assistant content", MAX_MESSAGE_BYTES)
        refusal = message.get("refusal")
        if refusal is not None:
            refusal = bounded_text(
                refusal, "assistant refusal", MAX_MESSAGE_BYTES, nonempty=True
            )
        calls = _reply_calls(message.get("tool_calls", []), finish, content, refusal)
        return cls(finish, content, refusal, calls)

    def message(self) -> dict[str, object]:
        result: dict[str, object] = {"role": "assistant", "content": self.content}
        if self.refusal is not None:
            result["refusal"] = self.refusal
        if self.calls:
            result["tool_calls"] = [call.to_dict() for call in self.calls]
        return result

    def to_dict(self) -> dict[str, object]:
        return {"finish_reason": self.finish_reason, "message": self.message()}


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """Immutable wire payload used by both HTTP and fixture transports."""

    payload: bytes

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return decode(self.payload)


class ModelTransport(Protocol):
    def complete(self, request: ModelRequest) -> object:
        """Return a reply document or raise a typed ModelError."""
        ...


class AsyncModelTransport(Protocol):
    async def complete(self, request: ModelRequest) -> object:
        """Await a reply document or raise a typed ModelError."""
        ...
