"""Model reply fixtures and an explicit Chat Completions transport."""

from __future__ import annotations

import http.client as http
import ipaddress
import re
from dataclasses import dataclass
from http import HTTPStatus
from urllib.parse import urlsplit

from decisiongraph.formats import decode, document_hash, fields
from decisiongraph.values import FormatError, number

from .episode import MAX_MODEL_TURNS, ModelAttempt
from .protocol import (
    MAX_RESPONSE_BYTES,
    AssistantReply,
    ModelError,
    ModelErrorCode,
    ModelRequest,
    digest,
    token,
)

_FIXTURE_SCHEMA = "decisiongraph.tool-fixture.v2"
_CONTENT_LENGTH = re.compile(r"[0-9]{1,19}")
_MAX_SOCKET_TIMEOUT = 120


@dataclass(frozen=True, slots=True)
class _Step:
    fingerprint: str | None
    reply: AssistantReply | None
    error: ModelErrorCode | None

    @classmethod
    def from_dict(cls, raw: object) -> _Step:
        value = fields(
            raw,
            "fixture step",
            required=set(),
            optional={"request_sha256", "reply", "error"},
        )
        if ("reply" in value) == ("error" in value):
            raise FormatError("fixture step must contain exactly one reply or error")
        expected = (
            digest(value["request_sha256"], "request_sha256")
            if "request_sha256" in value
            else None
        )
        if "reply" in value:
            return cls(expected, AssistantReply.from_dict(value["reply"]), None)
        try:
            return cls(expected, None, ModelErrorCode(value["error"]))
        except ValueError as error:
            raise FormatError("unknown fixture model error") from error

    def to_dict(self) -> dict[str, object]:
        if self.reply is not None:
            result: dict[str, object] = {"reply": self.reply.to_dict()}
        else:
            result = {"error": self.error}
        if self.fingerprint is not None:
            result["request_sha256"] = self.fingerprint
        return result


def _captured_steps(attempts: tuple[ModelAttempt, ...]) -> tuple[_Step, ...]:
    return tuple(
        _Step(attempt.request_fingerprint, attempt.reply, attempt.error)
        for attempt in attempts
    )


@dataclass(frozen=True, slots=True)
class ToolFixture:
    """Immutable recorded replies with independent repeatable cursors."""

    _steps: tuple[_Step, ...]

    @classmethod
    def from_dict(cls, raw: object) -> ToolFixture:
        value = fields(raw, "model fixture", required={"schema", "steps"})
        if value["schema"] != _FIXTURE_SCHEMA:
            raise FormatError(f"model fixture schema must be {_FIXTURE_SCHEMA!r}")
        steps = value["steps"]
        if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_MODEL_TURNS:
            raise FormatError(f"fixture steps must have 1 to {MAX_MODEL_TURNS} entries")
        return cls(tuple(_Step.from_dict(step) for step in steps))

    @classmethod
    def _from_attempts(cls, attempts: tuple[ModelAttempt, ...]) -> ToolFixture:
        if not 1 <= len(attempts) <= MAX_MODEL_TURNS:
            raise FormatError(
                f"fixture capture requires 1 to {MAX_MODEL_TURNS} attempts"
            )
        return cls(_captured_steps(attempts))

    def transport(self) -> FixtureTransport:
        return FixtureTransport(self._steps)

    def async_transport(self) -> AsyncFixtureTransport:
        return AsyncFixtureTransport(self.transport())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _FIXTURE_SCHEMA,
            "steps": [item.to_dict() for item in self._steps],
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


class FixtureTransport:
    """Read recorded model replies in order, optionally pinned to request hashes."""

    def __init__(self, steps: tuple[_Step, ...]):
        self._steps = iter(steps)

    @classmethod
    def from_dict(cls, raw: object) -> FixtureTransport:
        return ToolFixture.from_dict(raw).transport()

    def complete(self, request: ModelRequest) -> object:
        item = next(self._steps, None)
        if item is None:
            raise ModelError(ModelErrorCode.FIXTURE_END)
        if item.fingerprint is not None and item.fingerprint != request.fingerprint:
            raise ModelError(ModelErrorCode.FIXTURE_REQUEST)
        if item.error is not None:
            raise ModelError(item.error)
        assert item.reply is not None
        return item.reply.to_dict()


class AsyncFixtureTransport:
    """Expose a private recorded reply cursor through the async transport interface."""

    def __init__(self, transport: FixtureTransport):
        self._transport = transport

    async def complete(self, request: ModelRequest) -> object:
        return self._transport.complete(request)


def _base_endpoint(base_url: str) -> tuple[bool, str, int | None, str]:
    base_url = token(base_url, "base URL", 2048)
    try:
        parsed = urlsplit(base_url)
        host, port = parsed.hostname, parsed.port
    except ValueError as error:
        raise FormatError("invalid Chat Completions base URL") from error
    if (
        parsed.scheme not in {"https", "http"}
        or host is None
        or port == 0
        or parsed.username is not None
        or any(marker in base_url for marker in "?#")
    ):
        raise FormatError(
            "base URL requires a host and a path without credentials, query, or fragment"
        )
    if parsed.scheme == "http":
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise FormatError("plain HTTP requires a literal loopback IP address")
    prefix = parsed.path.rstrip("/")
    if prefix.endswith("/chat/completions"):
        raise FormatError("provide a base URL before /chat/completions")
    return parsed.scheme == "https", host, port, prefix + "/chat/completions"


def _read_body(response: http.HTTPResponse) -> bytes:
    if HTTPStatus.MULTIPLE_CHOICES <= response.status < HTTPStatus.BAD_REQUEST:
        raise ModelError(ModelErrorCode.REDIRECT)
    if response.status != HTTPStatus.OK:
        raise ModelError(ModelErrorCode.HTTP)
    media = response.getheader("Content-Type", "").partition(";")[0].strip().lower()
    coding = response.getheader("Content-Encoding", "identity").strip().lower()
    if (
        media != "application/json" and not media.endswith("+json")
    ) or coding != "identity":
        raise ModelError(ModelErrorCode.INVALID_REPLY)
    raw_length = response.getheader("Content-Length")
    transfer = response.getheader("Transfer-Encoding")
    if transfer is not None and (
        raw_length is not None or transfer.strip().lower() != "chunked"
    ):
        raise ModelError(ModelErrorCode.INVALID_REPLY)
    length = None
    if raw_length is not None:
        if _CONTENT_LENGTH.fullmatch(raw_length) is None:
            raise ModelError(ModelErrorCode.INVALID_REPLY)
        length = int(raw_length)
        if length > MAX_RESPONSE_BYTES:
            raise ModelError(ModelErrorCode.BODY_LIMIT)
    body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ModelError(ModelErrorCode.BODY_LIMIT)
    if length is not None and len(body) != length:
        raise ModelError(ModelErrorCode.INVALID_REPLY)
    return body


def _decode_response(body: bytes) -> object:
    document = decode(body)
    if (
        not isinstance(document, dict)
        or document.get("error") is not None
        or document.get("object", "chat.completion") != "chat.completion"
    ):
        raise FormatError("expected a completed chat response")
    choices = document.get("choices")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
    ):
        raise FormatError("expected one chat choice")
    value = choices[0]
    if type(value.get("index")) is not int or value["index"] != 0:
        raise FormatError("expected choice index zero")
    message = fields(
        value.get("message"),
        "assistant message",
        required={"role"},
        optional={
            "content",
            "tool_calls",
            "refusal",
            "annotations",
            "audio",
            "function_call",
        },
    )
    if message.get("audio") is not None or message.get("function_call") is not None:
        raise FormatError("expected a text message with modern function tools")
    normalized = {
        key: item
        for key, item in message.items()
        if key in {"role", "content", "tool_calls", "refusal"}
        and not (key == "tool_calls" and item is None)
    }
    return AssistantReply.from_dict({
        "finish_reason": value.get("finish_reason"),
        "message": normalized,
    }).to_dict()


def _choice(body: bytes) -> object:
    try:
        return _decode_response(body)
    except FormatError as error:
        raise ModelError(ModelErrorCode.INVALID_REPLY) from error


class ChatCompletionsTransport:
    """Post one text/tool request to a caller-selected base URL per attempt."""

    def __init__(
        self, base_url: str, *, api_key: str | None = None, timeout: float = 20.0
    ):
        self._tls, self._host, self._port, self._path = _base_endpoint(base_url)
        self._timeout = number(timeout, "model timeout")
        if not 0 < self._timeout <= _MAX_SOCKET_TIMEOUT:
            raise FormatError(
                f"model timeout must be positive and at most {_MAX_SOCKET_TIMEOUT} seconds"
            )
        self._key = (
            token(api_key, "bearer token", 4096) if api_key is not None else None
        )

    def complete(self, request: ModelRequest) -> object:
        connection = (http.HTTPSConnection if self._tls else http.HTTPConnection)(
            self._host, self._port, timeout=self._timeout
        )
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }
        if self._key is not None:
            headers["Authorization"] = f"Bearer {self._key}"
        try:
            connection.request(
                "POST", self._path, body=request.payload, headers=headers
            )
            with connection.getresponse() as response:
                body = _read_body(response)
        except (OSError, http.HTTPException) as error:
            raise ModelError(ModelErrorCode.TRANSPORT) from error
        finally:
            connection.close()
        return _choice(body)
