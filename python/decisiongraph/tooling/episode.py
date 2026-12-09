"""Run and replay bounded conversations with deterministic local tools."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import encode, fields
from decisiongraph.values import FormatError, integer

from .memory import MemorySelection
from .protocol import (
    MAX_EPISODE_TOOL_CALLS,
    MAX_INITIAL_MESSAGES,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    AssistantReply,
    FinishReason,
    ModelError,
    ModelErrorCode,
    ModelRequest,
    ModelTransport,
    PromptMessage,
    ToolCall,
    bounded_text,
    digest,
    token,
)
from .tools import ToolError, ToolResult, ToolSpec

_EPISODE_SCHEMA = "decisiongraph.tool-episode.v2"
_TRACE_SCHEMA = "decisiongraph.tool-transcript.v2"
MAX_MODEL_TURNS = 32
_MAX_TOOLS = 32


@dataclass(frozen=True, slots=True)
class EpisodeLimits:
    model_turns: int
    tool_calls: int
    model_retries: int
    tool_errors: int
    completion_tokens: int = 1024

    @classmethod
    def from_dict(cls, raw: object) -> EpisodeLimits:
        value = fields(
            raw,
            "episode limits",
            required={"model_turns", "tool_calls", "model_retries", "tool_errors"},
            optional={"completion_tokens"},
        )
        return cls(
            integer(value["model_turns"], "model turns", 1, MAX_MODEL_TURNS),
            integer(value["tool_calls"], "tool calls", 0, MAX_EPISODE_TOOL_CALLS),
            integer(value["model_retries"], "model retries", 0, 16),
            integer(value["tool_errors"], "tool errors", 1, 128),
            integer(value.get("completion_tokens", 1024), "completion tokens", 1, 8192),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "model_turns": self.model_turns,
            "tool_calls": self.tool_calls,
            "model_retries": self.model_retries,
            "tool_errors": self.tool_errors,
            "completion_tokens": self.completion_tokens,
        }


@dataclass(frozen=True, slots=True)
class ToolEpisode:
    id: str
    model: str
    messages: tuple[PromptMessage, ...]
    tools: tuple[ToolSpec, ...]
    limits: EpisodeLimits

    @classmethod
    def from_dict(cls, raw: object) -> ToolEpisode:
        value = fields(
            raw,
            "tool episode",
            required={"schema", "id", "model", "messages", "tools", "limits"},
        )
        if value["schema"] != _EPISODE_SCHEMA:
            raise FormatError(f"tool episode schema must be {_EPISODE_SCHEMA!r}")
        raw_messages = value["messages"]
        if (
            not isinstance(raw_messages, list)
            or not 1 <= len(raw_messages) <= MAX_INITIAL_MESSAGES
        ):
            raise FormatError(
                f"initial messages must have 1 to {MAX_INITIAL_MESSAGES} entries"
            )
        messages = tuple(PromptMessage.from_dict(item) for item in raw_messages)
        if messages[-1].role != "user" or any(
            message.role != "user" for message in messages[1:]
        ):
            raise FormatError(
                "initial messages require user text after an optional leading instruction"
            )
        raw_tools = value["tools"]
        if not isinstance(raw_tools, list) or len(raw_tools) > _MAX_TOOLS:
            raise FormatError(
                f"tools must be an array of at most {_MAX_TOOLS} declarations"
            )
        tools = tuple(ToolSpec.from_dict(item) for item in raw_tools)
        if len({tool.name for tool in tools}) != len(tools):
            raise FormatError("tool names must be unique")
        return cls(
            bounded_text(value["id"], "episode ID", 128, nonempty=True),
            token(value["model"], "model name", 256),
            messages,
            tools,
            EpisodeLimits.from_dict(value["limits"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _EPISODE_SCHEMA,
            "id": self.id,
            "model": self.model,
            "messages": [message.to_dict() for message in self.messages],
            "tools": [tool.to_dict() for tool in self.tools],
            "limits": self.limits.to_dict(),
        }

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(encode(self.to_dict()).encode("ascii")).hexdigest()


class StopReason(StrEnum):
    COMPLETED = "completed"
    REFUSED = "refused"
    LENGTH = "response_limit"
    FILTERED = "content_filter"
    MODEL_TURNS = "model_turn_budget"
    MODEL_ERRORS = "model_error_budget"
    TOOL_CALLS = "tool_call_budget"
    TOOL_ERRORS = "tool_error_budget"
    REQUEST_LIMIT = "request_limit"


@dataclass(frozen=True, slots=True)
class ModelAttempt:
    request_fingerprint: str
    reply: AssistantReply | None
    error: ModelErrorCode | None
    tool_results: tuple[ToolResult, ...] = ()

    @classmethod
    def from_dict(cls, raw: object) -> ModelAttempt:
        value = fields(
            raw,
            "model attempt",
            required={"request_sha256", "tool_results"},
            optional={"reply", "error"},
        )
        fingerprint = digest(value["request_sha256"], "request_sha256")
        results = value["tool_results"]
        if not isinstance(results, list):
            raise FormatError("tool_results must be an array")
        if ("reply" in value) == ("error" in value):
            raise FormatError("model attempt must contain exactly one reply or error")
        if "error" in value:
            if results:
                raise FormatError("failed model attempt cannot contain tool results")
            try:
                return cls(fingerprint, None, ModelErrorCode(value["error"]))
            except ValueError as error:
                raise FormatError("unrecognized model error") from error
        reply = AssistantReply.from_dict(value["reply"])
        if len(results) > len(reply.calls):
            raise FormatError("tool result count exceeds the proposed calls")
        parsed = tuple(ToolResult.from_dict(item) for item in results)
        if any(
            result.call_id != call.id
            for result, call in zip(parsed, reply.calls, strict=False)
        ):
            raise FormatError("tool result IDs must correspond to the calls in order")
        return cls(fingerprint, reply, None, parsed)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "request_sha256": self.request_fingerprint,
            "tool_results": [item.to_dict() for item in self.tool_results],
        }
        if self.reply is not None:
            result["reply"] = self.reply.to_dict()
        else:
            result["error"] = self.error
        return result


@dataclass(frozen=True, slots=True)
class ToolTranscript:
    id: str
    episode_fingerprint: str
    stop_reason: StopReason
    attempts: tuple[ModelAttempt, ...]
    memory: MemorySelection | None = None

    @classmethod
    def from_dict(cls, raw: object) -> ToolTranscript:
        value = fields(
            raw,
            "tool transcript",
            required={"schema", "id", "episode_sha256", "stop_reason", "attempts"},
            optional={"memory"},
        )
        if value["schema"] != _TRACE_SCHEMA:
            raise FormatError(f"tool transcript schema must be {_TRACE_SCHEMA!r}")
        try:
            stop = StopReason(value["stop_reason"])
        except ValueError as error:
            raise FormatError("unrecognized tool episode stop reason") from error
        attempts = value["attempts"]
        if not isinstance(attempts, list) or len(attempts) > MAX_MODEL_TURNS:
            raise FormatError(
                f"attempts must be an array of at most {MAX_MODEL_TURNS} entries"
            )
        return cls(
            bounded_text(value["id"], "episode ID", 128, nonempty=True),
            digest(value["episode_sha256"], "episode_sha256"),
            stop,
            tuple(ModelAttempt.from_dict(item) for item in attempts),
            MemorySelection.from_dict(value["memory"]) if "memory" in value else None,
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": _TRACE_SCHEMA,
            "id": self.id,
            "episode_sha256": self.episode_fingerprint,
            "stop_reason": self.stop_reason,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }
        if self.memory is not None:
            result["memory"] = self.memory.to_dict()
        return result

    def summary(self) -> dict[str, object]:
        final = self.attempts[-1].reply if self.attempts else None
        result: dict[str, object] = {
            "id": self.id,
            "episode_sha256": self.episode_fingerprint,
            "stop_reason": self.stop_reason,
            "model_turns": len(self.attempts),
            "model_errors": sum(attempt.error is not None for attempt in self.attempts),
            "tool_calls": sum(len(attempt.tool_results) for attempt in self.attempts),
            "tool_errors": sum(
                result.error is not None
                for attempt in self.attempts
                for result in attempt.tool_results
            ),
            "final_text": final.content
            if final and self.stop_reason is StopReason.COMPLETED
            else None,
        }
        if self.memory is not None:
            result["memory_sha256"] = self.memory.fingerprint
            result["memory_matches"] = len(self.memory.matches)
        return result


def _terminal(reply: AssistantReply) -> StopReason:
    if reply.finish_reason is FinishReason.LENGTH:
        return StopReason.LENGTH
    if reply.finish_reason is FinishReason.FILTERED:
        return StopReason.FILTERED
    return StopReason.REFUSED if reply.refusal is not None else StopReason.COMPLETED


def _validated_reply(raw: object, call_ids: set[str]) -> AssistantReply:
    reply = AssistantReply.from_dict(raw)
    if len(encode(reply.to_dict())) > MAX_RESPONSE_BYTES:
        raise ModelError(ModelErrorCode.BODY_LIMIT)
    if any(call.id in call_ids for call in reply.calls):
        raise FormatError("tool call ID already used in this episode")
    return reply


def _reply(
    transport: ModelTransport,
    request: ModelRequest,
    call_ids: set[str],
) -> tuple[AssistantReply | None, ModelErrorCode | None]:
    try:
        reply = _validated_reply(transport.complete(request), call_ids)
    except ModelError as error:
        return None, error.code
    except FormatError:
        return None, ModelErrorCode.INVALID_REPLY
    else:
        return reply, None


def _conversation(
    episode: ToolEpisode, memory: MemorySelection | None
) -> list[dict[str, object]]:
    messages = [message.to_dict() for message in episode.messages]
    if memory is not None:
        memory.validate_for(episode)
        if historical := memory.prompt_message():
            messages.insert(int(episode.messages[0].role != "user"), historical)
    return messages


def _execute_call(call: ToolCall, registry: Mapping[str, ToolSpec]) -> ToolResult:
    tool = registry.get(call.name)
    return (
        tool.execute(call)
        if tool
        else ToolResult(call.id, error=ToolError.UNKNOWN_TOOL)
    )


def _execute_calls(
    reply: AssistantReply, registry: Mapping[str, ToolSpec], remaining_errors: int
) -> tuple[tuple[ToolResult, ...], int]:
    results = []
    errors = 0
    for call in reply.calls:
        result = _execute_call(call, registry)
        results.append(result)
        if result.error is not None:
            errors += 1
            if errors >= remaining_errors:
                break
    return tuple(results), errors


def _request_fields(
    episode: ToolEpisode, conversation: list[dict[str, object]]
) -> dict[str, object]:
    fields_for_request: dict[str, object] = {
        "model": episode.model,
        "messages": conversation,
        "n": 1,
        "stream": False,
        "max_completion_tokens": episode.limits.completion_tokens,
    }
    if episode.tools:
        fields_for_request["tools"] = [
            tool.model_definition() for tool in episode.tools
        ]
    return fields_for_request


class _ToolEpisodeRunner:
    """Drive the same single-attempt transitions for regular and staged runs."""

    def __init__(self, episode: ToolEpisode, memory: MemorySelection | None):
        self.episode = episode
        self.memory = memory
        self.conversation = _conversation(episode, memory)
        self.registry = {tool.name: tool for tool in episode.tools}
        self.fields = _request_fields(episode, self.conversation)
        self.attempts: list[ModelAttempt] = []
        self.call_ids: set[str] = set()
        self.model_errors = 0
        self.calls_used = 0
        self.tool_errors = 0
        self.stop: StopReason | None = None

    def request(self) -> ModelRequest | None:
        if self.stop is not None:
            return None
        request = ModelRequest(encode(self.fields).encode("ascii"))
        if len(request.payload) > MAX_REQUEST_BYTES:
            self.stop = StopReason.REQUEST_LIMIT
            return None
        return request

    def remaining_tool_errors(self, reply: AssistantReply) -> int:
        limits = self.episode.limits
        if len(reply.calls) > limits.tool_calls - self.calls_used:
            return 0
        return limits.tool_errors - self.tool_errors

    def _record_tool_results(
        self, reply: AssistantReply, results: tuple[ToolResult, ...]
    ) -> None:
        if not results:
            self.stop = StopReason.TOOL_CALLS
            return
        self.calls_used += len(results)
        self.tool_errors += sum(result.error is not None for result in results)
        self.call_ids.update(call.id for call in reply.calls[: len(results)])
        if self.tool_errors >= self.episode.limits.tool_errors:
            self.stop = StopReason.TOOL_ERRORS
        else:
            self.conversation.append(reply.message())
            self.conversation.extend(result.message() for result in results)

    def record_attempt(
        self,
        request: ModelRequest,
        reply: AssistantReply | None,
        error: ModelErrorCode | None,
        results: tuple[ToolResult, ...],
    ) -> ModelAttempt:
        if reply is None:
            self.model_errors += 1
            if self.model_errors > self.episode.limits.model_retries:
                self.stop = StopReason.MODEL_ERRORS
        elif reply.finish_reason is FinishReason.CALLS:
            self._record_tool_results(reply, results)
        else:
            self.stop = _terminal(reply)
        attempt = ModelAttempt(request.fingerprint, reply, error, results)
        self.attempts.append(attempt)
        if self.stop is None and len(self.attempts) == self.episode.limits.model_turns:
            self.stop = StopReason.MODEL_TURNS
        return attempt

    def advance(self, transport: ModelTransport) -> ModelAttempt | None:
        request = self.request()
        if request is None:
            return None
        reply, error = _reply(transport, request, self.call_ids)
        results: tuple[ToolResult, ...] = ()
        if (
            reply is not None
            and reply.calls
            and (remaining := self.remaining_tool_errors(reply))
        ):
            results, _ = _execute_calls(reply, self.registry, remaining)
        return self.record_attempt(request, reply, error, results)

    def transcript(self) -> ToolTranscript:
        assert self.stop is not None
        return ToolTranscript(
            self.episode.id,
            self.episode.fingerprint,
            self.stop,
            tuple(self.attempts),
            self.memory,
        )


def _replay_progress_prefix(
    runner: _ToolEpisodeRunner,
    advance: Callable[[], ModelAttempt | None],
    attempts: tuple[ModelAttempt, ...],
    stop: StopReason | None,
    label: str,
) -> None:
    for index, saved in enumerate(attempts, 1):
        actual = advance()
        if actual is None or encode(saved.to_dict()) != encode(actual.to_dict()):
            raise ReplayMismatch(
                f"{label} attempt {index} differs from deterministic replay"
            )
    if stop is StopReason.REQUEST_LIMIT:
        runner.request()
    if stop is not runner.stop:
        raise ReplayMismatch(f"{label} progress stopping point differs")


def run_tool_episode(
    episode: ToolEpisode,
    transport: ModelTransport,
    *,
    memory: MemorySelection | None = None,
) -> ToolTranscript:
    """Run one episode with explicit limits on attempts, calls and failures."""
    runner = _ToolEpisodeRunner(episode, memory)
    while runner.advance(transport) is not None:
        pass
    return runner.transcript()


class _RecordedTransport:
    def __init__(self, attempts: tuple[ModelAttempt, ...]):
        self.attempts = iter(attempts)

    def complete(self, request: ModelRequest) -> object:
        attempt = next(self.attempts, None)
        if attempt is None:
            raise ReplayMismatch("transcript ended before the next model attempt")
        if attempt.request_fingerprint != request.fingerprint:
            raise ReplayMismatch("recorded model request fingerprint differs")
        if attempt.error is not None:
            raise ModelError(attempt.error)
        assert attempt.reply is not None
        return attempt.reply.to_dict()


def verify_tool_episode(episode: ToolEpisode, transcript: ToolTranscript) -> None:
    """Verify request hashes, tool results, and budgets using recorded model replies."""
    if (
        transcript.id != episode.id
        or transcript.episode_fingerprint != episode.fingerprint
    ):
        raise ReplayMismatch("tool episode identity differs")
    try:
        replayed = run_tool_episode(
            episode, _RecordedTransport(transcript.attempts), memory=transcript.memory
        )
    except FormatError as error:
        raise ReplayMismatch(f"invalid recorded memory selection: {error}") from error
    for index, (saved, actual) in enumerate(
        zip(transcript.attempts, replayed.attempts, strict=False), 1
    ):
        if encode(saved.to_dict()) != encode(actual.to_dict()):
            raise ReplayMismatch(f"tool transcript attempt {index} differs")
    if (
        len(transcript.attempts) != len(replayed.attempts)
        or transcript.stop_reason != replayed.stop_reason
    ):
        raise ReplayMismatch("tool transcript stopping point differs")
