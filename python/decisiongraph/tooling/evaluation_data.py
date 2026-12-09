"""Typed local evaluation cases, prompt settings, and recorded model replies."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from unicodedata import normalize

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import decode, encode, fields
from decisiongraph.values import FormatError, integer

from .episode import ToolEpisode, ToolTranscript, run_tool_episode, verify_tool_episode
from .json_answer import JsonAnswerContract, JsonAnswerMismatch
from .memory import document_hash
from .protocol import (
    MAX_MESSAGE_BYTES,
    ModelErrorCode,
    PromptMessage,
    bounded_text,
    digest,
    function_name,
    token,
)
from .tool_expectations import ExpectedToolResult
from .tools import ToolError
from .transport import FixtureTransport, ToolFixture, _captured_steps

MAX_CASES = 32
MAX_CANDIDATES = 8
_MAX_CACHE_ENTRIES = 384
_MAX_CACHE_BYTES = 16 * 1024 * 1024
_SUITE_SCHEMA = "decisiongraph.tool-suite.v2"
_CACHE_SCHEMA = "decisiongraph.tool-reply-cache.v2"
_SETTINGS_SCHEMA = "decisiongraph.tool-prompt-search.v2"
FIXTURE_BINDING_ERRORS = {ModelErrorCode.FIXTURE_REQUEST, ModelErrorCode.FIXTURE_END}


def _expected_calls(
    raw: object, episode: ToolEpisode
) -> tuple[ExpectedToolResult, ...]:
    if not isinstance(raw, list) or len(raw) > episode.limits.tool_calls:
        raise FormatError("expected_calls must fit the episode tool call budget")
    calls = tuple(ExpectedToolResult.from_dict(item) for item in raw)
    allowed = {tool.name for tool in episode.tools}
    if any(
        (call.tool not in allowed) != (call.error is ToolError.UNKNOWN_TOOL)
        for call in calls
    ):
        raise FormatError(
            "expected calls require declared tools or matching unknown-tool errors"
        )
    return calls


def _expected_answer(
    document: Mapping[str, object],
) -> tuple[str | None, JsonAnswerContract | None]:
    text = None
    if "expected_final" in document:
        text = bounded_text(
            document["expected_final"],
            "expected final text",
            MAX_MESSAGE_BYTES,
            nonempty=True,
        )
    structured = "expected_json" in document
    if structured:
        return text, JsonAnswerContract.from_dict(
            document["expected_json"],
            document.get("output_tolerances", {}),
            allow_extra_fields=document.get("allow_extra_json_fields", False),
        )
    if "output_tolerances" in document:
        raise FormatError("output_tolerances require expected_json")
    if "allow_extra_json_fields" in document:
        raise FormatError("allow_extra_json_fields requires expected_json")
    if text is None:
        raise FormatError("tool cases require expected_final or expected_json")
    return text, None


@dataclass(frozen=True, slots=True)
class ToolCase:
    episode: ToolEpisode
    expected_final: str | None
    expected_tools: tuple[str, ...] | None
    expected_calls: tuple[ExpectedToolResult, ...] | None = None
    json_answer: JsonAnswerContract | None = None

    @classmethod
    def from_dict(cls, raw: object) -> ToolCase:
        value = fields(
            raw,
            "tool evaluation case",
            required={"episode"},
            optional={
                "expected_final",
                "expected_json",
                "output_tolerances",
                "allow_extra_json_fields",
                "expected_tools",
                "expected_calls",
            },
        )
        if "expected_tools" in value and "expected_calls" in value:
            raise FormatError("tool cases may specify expected_tools or expected_calls")
        episode = ToolEpisode.from_dict(value["episode"])
        expected, json_answer = _expected_answer(value)
        expected_tools = None
        if "expected_tools" in value:
            names = value["expected_tools"]
            if not isinstance(names, list) or len(names) > episode.limits.tool_calls:
                raise FormatError(
                    "expected_tools must fit the episode tool call budget"
                )
            expected_tools = tuple(
                function_name(name, "expected tool name") for name in names
            )
            allowed = {tool.name for tool in episode.tools}
            if not allowed.issuperset(expected_tools):
                raise FormatError("expected tools must be declared by the episode")
        calls = (
            _expected_calls(value["expected_calls"], episode)
            if "expected_calls" in value
            else None
        )
        return cls(episode, expected, expected_tools, calls, json_answer)

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {"episode": self.episode.to_dict()}
        if self.expected_final is not None:
            document["expected_final"] = self.expected_final
        if self.json_answer is not None:
            document.update(self.json_answer.to_dict())
        if self.expected_tools is not None:
            document["expected_tools"] = list(self.expected_tools)
        if self.expected_calls is not None:
            document["expected_calls"] = [
                call.to_dict() for call in self.expected_calls
            ]
        return document

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())

    @property
    def call_contract(self) -> tuple[ExpectedToolResult, ...] | None:
        """Return the ordered expectations used to grade this case."""
        if self.expected_calls is not None:
            return self.expected_calls
        if self.expected_tools is None:
            return None
        return tuple(ExpectedToolResult(tool) for tool in self.expected_tools)

    def answer_matches(self, answer: str | None) -> bool:
        return self.inspect_answer(answer)[0]

    def inspect_answer(
        self, answer: str | None
    ) -> tuple[bool, JsonAnswerMismatch | None]:
        if self.json_answer is None:
            return answer is not None and answer == self.expected_final, None
        mismatch = self.json_answer.first_mismatch(answer)
        text_matched = self.expected_final is None or answer == self.expected_final
        return answer is not None and text_matched and mismatch is None, mismatch

    @property
    def user_input(self) -> tuple[str, ...]:
        return tuple(
            " ".join(normalize("NFKC", message.content).casefold().split())
            for message in self.episode.messages
            if message.role == "user"
        )


@dataclass(frozen=True, slots=True)
class ToolSuite:
    id: str
    cases: tuple[ToolCase, ...]

    @classmethod
    def from_dict(cls, raw: object) -> ToolSuite:
        value = fields(raw, "tool suite", required={"schema", "id", "cases"})
        if value["schema"] != _SUITE_SCHEMA:
            raise FormatError(f"tool suite schema must be {_SUITE_SCHEMA!r}")
        cases = value["cases"]
        if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
            raise FormatError(f"tool suite must have 1 to {MAX_CASES} cases")
        parsed = tuple(ToolCase.from_dict(item) for item in cases)
        if len({item.episode.id for item in parsed}) != len(parsed):
            raise FormatError("tool suite case IDs must be unique")
        return cls(token(value["id"], "tool suite ID"), parsed)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SUITE_SCHEMA,
            "id": self.id,
            "cases": [case.to_dict() for case in self.cases],
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class PromptVariant:
    id: str
    instruction: str | None = None

    @classmethod
    def from_dict(cls, raw: object) -> PromptVariant:
        value = fields(raw, "prompt variant", required={"id", "instruction"})
        identifier = token(value["id"], "prompt ID")
        instruction = bounded_text(
            value["instruction"], "prompt instruction", MAX_MESSAGE_BYTES, nonempty=True
        )
        return cls(identifier, instruction)

    def to_dict(self) -> dict[str, object]:
        return {"id": self.id, "instruction": self.instruction}

    def apply(self, episode: ToolEpisode) -> ToolEpisode:
        if self.instruction is None:
            return episode
        first = episode.messages[0]
        if first.role == "user":
            messages = (PromptMessage("system", self.instruction), *episode.messages)
        else:
            messages = (
                PromptMessage(first.role, self.instruction),
                *episode.messages[1:],
            )
        return ToolEpisode.from_dict(replace(episode, messages=messages).to_dict())


BASELINE = PromptVariant("baseline")


@dataclass(frozen=True, slots=True)
class PromptSearchSettings:
    candidates: tuple[PromptVariant, ...]
    model_turn_budget: int
    tool_call_budget: int

    @classmethod
    def from_dict(cls, raw: object) -> PromptSearchSettings:
        value = fields(
            raw,
            "tool prompt search",
            required={"schema", "candidates", "model_turn_budget", "tool_call_budget"},
        )
        if value["schema"] != _SETTINGS_SCHEMA:
            raise FormatError(f"tool prompt search schema must be {_SETTINGS_SCHEMA!r}")
        candidates = value["candidates"]
        if (
            not isinstance(candidates, list)
            or not 1 <= len(candidates) <= MAX_CANDIDATES
        ):
            raise FormatError(
                f"prompt search must have 1 to {MAX_CANDIDATES} candidates"
            )
        parsed = tuple(PromptVariant.from_dict(item) for item in candidates)
        if len({BASELINE.id, *(item.id for item in parsed)}) != len(parsed) + 1:
            raise FormatError("prompt search IDs must be unique and reserve baseline")
        if len({item.instruction for item in parsed}) != len(parsed):
            raise FormatError("prompt search instructions must be distinct")
        return cls(
            parsed,
            integer(value["model_turn_budget"], "search model turn budget", 1, 4096),
            integer(value["tool_call_budget"], "search tool call budget", 0, 16384),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SETTINGS_SCHEMA,
            "candidates": [item.to_dict() for item in self.candidates],
            "model_turn_budget": self.model_turn_budget,
            "tool_call_budget": self.tool_call_budget,
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class _CachedReplies:
    document: bytes
    turns: int


@dataclass(frozen=True, slots=True)
class ToolReplyCache:
    """Immutable per-episode reply tapes with one request digest per attempt."""

    _episodes: Mapping[str, _CachedReplies]
    fingerprint: str

    @classmethod
    def from_dict(cls, raw: object) -> ToolReplyCache:
        value = fields(raw, "tool reply cache", required={"schema", "episodes"})
        if value["schema"] != _CACHE_SCHEMA:
            raise FormatError(f"tool reply cache schema must be {_CACHE_SCHEMA!r}")
        episodes = value["episodes"]
        if (
            not isinstance(episodes, dict)
            or not 1 <= len(episodes) <= _MAX_CACHE_ENTRIES
        ):
            raise FormatError(
                f"tool reply cache must have 1 to {_MAX_CACHE_ENTRIES} episodes"
            )
        captures = {}
        size = 0
        for key, record in episodes.items():
            identity = digest(key, "cached episode SHA-256")
            tape = fields(record, "cached fixture", required={"schema", "steps"})
            steps = tape["steps"]
            if tape["schema"] != "decisiongraph.tool-fixture.v2" or not isinstance(steps, list):
                raise FormatError(
                    "cached replies require an decisiongraph.tool-fixture.v2 step array"
                )
            if steps:
                FixtureTransport.from_dict(tape)
            for step in steps:
                digest(step.get("request_sha256"), "cached model request SHA-256")
                if step.get("error") in FIXTURE_BINDING_ERRORS:
                    raise FormatError(
                        "cached replies cannot include a fixture binding error"
                    )
            payload = encode(tape).encode("ascii")
            size += len(payload)
            if size > _MAX_CACHE_BYTES:
                raise FormatError(
                    f"tool reply cache exceeds {_MAX_CACHE_BYTES:,} bytes"
                )
            captures[identity] = _CachedReplies(payload, len(steps))
        return cls(MappingProxyType(captures), document_hash(value))

    @classmethod
    def capture(
        cls, records: Iterable[tuple[ToolEpisode, ToolTranscript]]
    ) -> ToolReplyCache:
        """Capture model replies after revalidating each episode's trace."""

        def verified() -> Iterator[ToolTranscript]:
            for episode, trace in records:
                if trace.memory is not None:
                    raise FormatError(
                        "reply cache capture requires an episode without memory augmentation"
                    )
                verify_tool_episode(episode, trace)
                yield trace

        return cls._capture(verified())

    @classmethod
    def _capture(cls, traces: Iterable[ToolTranscript]) -> ToolReplyCache:
        # A cache can also represent a request limit reached before the first attempt.
        return cls._combine(
            (
                trace.episode_fingerprint,
                encode(ToolFixture(_captured_steps(trace.attempts)).to_dict()).encode(
                    "ascii"
                ),
            )
            for trace in traces
        )

    @classmethod
    def merge(cls, caches: Iterable[ToolReplyCache]) -> ToolReplyCache:
        """Combine exact tapes and reject conflicting captures of one episode."""
        return cls._combine(
            (identity, tape.document)
            for cache in caches
            for identity, tape in cache._episodes.items()
        )

    @classmethod
    def _combine(cls, tapes: Iterable[tuple[str, bytes]]) -> ToolReplyCache:
        combined: dict[str, bytes] = {}
        size = 0
        for identity, tape in tapes:
            if (previous := combined.get(identity)) is not None:
                if previous != tape:
                    raise ReplayMismatch(
                        f"conflicting reply tapes for episode {identity}"
                    )
                continue
            if len(combined) >= _MAX_CACHE_ENTRIES:
                raise FormatError(
                    f"tool reply cache must have 1 to {_MAX_CACHE_ENTRIES} episodes"
                )
            size += len(tape)
            if size > _MAX_CACHE_BYTES:
                raise FormatError(
                    f"tool reply cache exceeds {_MAX_CACHE_BYTES:,} bytes"
                )
            combined[identity] = tape
        return cls.from_dict({
            "schema": _CACHE_SCHEMA,
            "episodes": {identity: decode(tape) for identity, tape in combined.items()},
        })

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _CACHE_SCHEMA,
            "episodes": {
                key: decode(tape.document) for key, tape in self._episodes.items()
            },
        }

    @property
    def episode_count(self) -> int:
        return len(self._episodes)

    def play(self, episode: ToolEpisode) -> ToolTranscript:
        identity = episode.fingerprint
        tape = self._episodes.get(identity)
        if tape is None:
            raise FormatError(
                f"reply cache has no matching case {episode.id!r} ({identity})"
            )
        transport = (
            FixtureTransport.from_dict(decode(tape.document))
            if tape.turns
            else FixtureTransport(())
        )
        transcript = run_tool_episode(episode, transport)
        if len(transcript.attempts) != tape.turns or any(
            attempt.error in FIXTURE_BINDING_ERRORS for attempt in transcript.attempts
        ):
            raise ReplayMismatch(
                f"cached replies do not exactly fit the requests for case {episode.id!r}"
            )
        return transcript

    def verify_matching_tapes(
        self, other: ToolReplyCache, episodes: Iterable[str]
    ) -> None:
        """Check that an extended cache retains the exact original episode tapes."""
        for identity in episodes:
            recorded = self._episodes.get(identity)
            if recorded is None or recorded != other._episodes.get(identity):
                raise ReplayMismatch(
                    f"trial cache changed or omitted a verified baseline tape ({identity})"
                )

    def verify_extension(self, other: ToolReplyCache) -> None:
        """Require every original recorded reply tape to survive in the new cache."""
        self.verify_matching_tapes(other, self._episodes)
