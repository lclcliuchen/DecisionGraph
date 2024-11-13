"""Portable attempt boundaries for staged, fixture-only tool episodes."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterator
from dataclasses import dataclass

from ldp.experiment import ReplayMismatch
from ldp.formats import encode, fields
from ldp.values import FormatError, integer

from .async_episode import AsyncToolExecutor, _advance_tool_episode_async, _parallelism
from .episode import (
    MAX_MODEL_TURNS,
    ModelAttempt,
    StopReason,
    ToolEpisode,
    ToolTranscript,
    _ToolEpisodeRunner,
)
from .memory import MemorySelection
from .protocol import ModelErrorCode, bounded_text, digest
from .transport import AsyncFixtureTransport, FixtureTransport, ToolFixture

_PROGRESS_SCHEMA = "ldp.tool-fixture-progress.v2"
_BINDING_ERRORS = {ModelErrorCode.FIXTURE_REQUEST, ModelErrorCode.FIXTURE_END}


@dataclass(frozen=True, slots=True)
class ToolFixtureProgress:
    """A completed attempt prefix bound to one episode and one fixture."""

    id: str
    episode_fingerprint: str
    fixture_fingerprint: str
    attempts: tuple[ModelAttempt, ...]
    stop_reason: StopReason | None
    memory: MemorySelection | None = None

    @classmethod
    def from_dict(cls, raw: object) -> ToolFixtureProgress:
        document = fields(
            raw,
            "tool fixture progress",
            required={
                "schema",
                "id",
                "episode_sha256",
                "fixture_sha256",
                "attempts",
                "stop_reason",
            },
            optional={"memory"},
        )
        if document["schema"] != _PROGRESS_SCHEMA:
            raise FormatError(
                f"tool fixture progress schema must be {_PROGRESS_SCHEMA!r}"
            )
        attempts = document["attempts"]
        if not isinstance(attempts, list) or len(attempts) > MAX_MODEL_TURNS:
            raise FormatError(
                f"tool fixture progress accepts at most {MAX_MODEL_TURNS} attempts"
            )
        raw_stop = document["stop_reason"]
        try:
            stop = StopReason(raw_stop) if raw_stop is not None else None
        except ValueError as error:
            raise FormatError("unknown tool fixture stopping reason") from error
        return cls(
            bounded_text(document["id"], "episode ID", 128, nonempty=True),
            digest(document["episode_sha256"], "tool episode SHA-256"),
            digest(document["fixture_sha256"], "tool fixture SHA-256"),
            tuple(ModelAttempt.from_dict(item) for item in attempts),
            stop,
            MemorySelection.from_dict(document["memory"])
            if "memory" in document
            else None,
        )

    @property
    def complete(self) -> bool:
        return self.stop_reason is not None

    def summary(self) -> dict[str, object]:
        return {
            "id": self.id,
            "episode_sha256": self.episode_fingerprint,
            "fixture_sha256": self.fixture_fingerprint,
            "attempts": len(self.attempts),
            "complete": self.complete,
            "stop_reason": self.stop_reason,
        }

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "schema": _PROGRESS_SCHEMA,
            "id": self.id,
            "episode_sha256": self.episode_fingerprint,
            "fixture_sha256": self.fixture_fingerprint,
            "attempts": [item.to_dict() for item in self.attempts],
            "stop_reason": self.stop_reason,
        }
        if self.memory is not None:
            document["memory"] = self.memory.to_dict()
        return document

    def transcript(self) -> ToolTranscript:
        """Translate completed staged work into the existing transcript format."""
        if self.stop_reason is None:
            raise FormatError("tool fixture progress is incomplete")
        return ToolTranscript(
            self.id,
            self.episode_fingerprint,
            self.stop_reason,
            self.attempts,
            self.memory,
        )


def _snapshot(runner: _ToolEpisodeRunner, identity: str) -> ToolFixtureProgress:
    return ToolFixtureProgress(
        runner.episode.id,
        runner.episode.fingerprint,
        identity,
        tuple(runner.attempts),
        runner.stop,
        runner.memory,
    )


def _advance(
    runner: _ToolEpisodeRunner, transport: FixtureTransport
) -> ModelAttempt | None:
    attempt = runner.advance(transport)
    _check_attempt(runner, attempt)
    return attempt


def _check_attempt(runner: _ToolEpisodeRunner, attempt: ModelAttempt | None) -> None:
    if attempt is not None and attempt.error in _BINDING_ERRORS:
        raise ReplayMismatch(
            f"tool fixture does not bind attempt {len(runner.attempts)}: {attempt.error}"
        )


def _restore(
    runner: _ToolEpisodeRunner,
    transport: FixtureTransport,
    identity: str,
    previous: ToolFixtureProgress,
) -> None:
    if (
        previous.id != runner.episode.id
        or previous.episode_fingerprint != runner.episode.fingerprint
        or previous.fixture_fingerprint != identity
        or previous.memory != runner.memory
    ):
        raise ReplayMismatch(
            "tool fixture progress belongs to different episode, fixture, or memory inputs"
        )

    for index, saved in enumerate(previous.attempts, 1):
        actual = _advance(runner, transport)
        if actual is None or encode(saved.to_dict()) != encode(actual.to_dict()):
            raise ReplayMismatch(
                f"tool fixture attempt {index} differs from deterministic replay"
            )
    if previous.stop_reason is StopReason.REQUEST_LIMIT:
        runner.request()
    if previous.stop_reason is not runner.stop:
        raise ReplayMismatch("tool fixture progress stopping point differs")


def _fixture_state(
    episode: ToolEpisode,
    fixture: ToolFixture,
    memory: MemorySelection | None,
    resume: ToolFixtureProgress | None,
) -> tuple[_ToolEpisodeRunner, FixtureTransport, str]:
    effective_memory = (
        resume.memory if memory is None and resume is not None else memory
    )
    runner = _ToolEpisodeRunner(episode, effective_memory)
    transport = fixture.transport()
    identity = fixture.fingerprint
    if resume is not None:
        _restore(runner, transport, identity, resume)
    return runner, transport, identity


def iter_tool_fixture(
    episode: ToolEpisode,
    fixture: ToolFixture,
    *,
    memory: MemorySelection | None = None,
    resume: ToolFixtureProgress | None = None,
    max_new_attempts: int = MAX_MODEL_TURNS,
) -> Iterator[ToolFixtureProgress]:
    """Yield immutable checkpoints after each attempt; resume by proving the prefix."""
    limit = integer(max_new_attempts, "new fixture attempts", 0, MAX_MODEL_TURNS)
    runner, transport, identity = _fixture_state(episode, fixture, memory, resume)
    if limit == 0 or runner.stop is not None:
        yield _snapshot(runner, identity)
        return
    for _ in range(limit):
        _advance(runner, transport)
        yield _snapshot(runner, identity)
        if runner.stop is not None:
            break


def verify_tool_fixture_progress(
    episode: ToolEpisode, fixture: ToolFixture, progress: ToolFixtureProgress
) -> None:
    """Verify a serialized prefix without consuming its next model reply."""
    next(iter_tool_fixture(episode, fixture, resume=progress, max_new_attempts=0))


async def iter_tool_fixture_async(
    episode: ToolEpisode,
    fixture: ToolFixture,
    *,
    memory: MemorySelection | None = None,
    resume: ToolFixtureProgress | None = None,
    max_new_attempts: int = MAX_MODEL_TURNS,
    executor: AsyncToolExecutor | None = None,
    tool_parallelism: int = 1,
) -> AsyncGenerator[ToolFixtureProgress, None]:
    """Yield the same durable fixture checkpoints while awaiting new tool calls."""
    limit = integer(max_new_attempts, "new fixture attempts", 0, MAX_MODEL_TURNS)
    parallelism = _parallelism(executor, tool_parallelism)
    runner, transport, identity = _fixture_state(episode, fixture, memory, resume)
    if limit == 0 or runner.stop is not None:
        yield _snapshot(runner, identity)
        return
    async_transport = AsyncFixtureTransport(transport)
    for _ in range(limit):
        attempt = await _advance_tool_episode_async(
            runner, async_transport, executor, parallelism
        )
        _check_attempt(runner, attempt)
        yield _snapshot(runner, identity)
        if runner.stop is not None:
            break
