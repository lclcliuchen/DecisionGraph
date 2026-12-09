"""Learn and retrieve tool demonstrations from a transactional SQLite store."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from itertools import islice, starmap
from pathlib import Path

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import decode, encode
from decisiongraph.values import FormatError

from .episode import StopReason, ToolEpisode, ToolTranscript, verify_tool_episode
from .memory import (
    MAX_DEMONSTRATION_BYTES,
    MAX_RATINGS,
    DemonstratedCall,
    Demonstration,
    MemoryEntry,
    MemoryFeedback,
    MemoryRating,
    MemorySelection,
    RetrievalLimits,
    document_hash,
    select_memory,
)
from .memory_embeddings import MemoryEmbeddingTable

_APPLICATION_ID = 0x4C44504D
_VERSION = 1
_MAX_ENTRIES = 512
_DEFAULT_LIMITS = RetrievalLimits()


def _demonstration(episode: ToolEpisode, transcript: ToolTranscript) -> Demonstration:
    verify_tool_episode(episode, transcript)
    if transcript.stop_reason is not StopReason.COMPLETED:
        raise FormatError("memory learning requires a completed tool episode")
    final = transcript.attempts[-1].reply
    assert final is not None
    assert final.content is not None
    tools = {tool.name: tool for tool in episode.tools}
    calls: list[DemonstratedCall] = []
    for attempt in transcript.attempts:
        if attempt.reply is not None:
            calls.extend(
                DemonstratedCall.from_execution(tools[call.name], call, result)
                for call, result in zip(
                    attempt.reply.calls, attempt.tool_results, strict=False
                )
                if result.error is None
            )
    demonstration = Demonstration(
        transcript.episode_fingerprint,
        document_hash(transcript.to_dict()),
        tuple(
            message.content for message in episode.messages if message.role == "user"
        ),
        final.content,
        tuple(calls),
    )
    return Demonstration.from_dict(demonstration.to_dict())


def _check_database(connection: sqlite3.Connection, *, create: bool = False) -> None:
    application = connection.execute("PRAGMA application_id").fetchone()[0]
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if (application, version) == (_APPLICATION_ID, _VERSION):
        return
    if (
        not create
        or (application, version) != (0, 0)
        or connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
    ):
        raise FormatError("not a supported DecisionGraph tool memory database")
    connection.execute(
        "CREATE TABLE demonstrations (id TEXT PRIMARY KEY NOT NULL, document BLOB NOT NULL)"
    )
    connection.execute("""
        CREATE TABLE ratings (
            demonstration_id TEXT NOT NULL REFERENCES demonstrations(id),
            id TEXT NOT NULL,
            reward REAL NOT NULL CHECK (reward >= -1 AND reward <= 1),
            fingerprint TEXT NOT NULL,
            PRIMARY KEY (demonstration_id, id)
        )
        """)
    connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
    connection.execute(f"PRAGMA user_version = {_VERSION}")


def _ratings(
    connection: sqlite3.Connection, demonstration_id: str
) -> tuple[MemoryRating, ...]:
    records = connection.execute(
        "SELECT id, reward, fingerprint FROM ratings WHERE demonstration_id = ? ORDER BY id LIMIT ?",
        (demonstration_id, MAX_RATINGS + 1),
    ).fetchall()
    if len(records) > MAX_RATINGS:
        raise FormatError(f"demonstration has more than {MAX_RATINGS} ratings")
    return tuple(
        MemoryRating.from_dict({
            "id": label,
            "reward": reward,
            "feedback_sha256": fingerprint,
        })
        for label, reward, fingerprint in records
    )


def _prepare_feedback(
    episode: ToolEpisode, transcript: ToolTranscript, feedback: MemoryFeedback
) -> tuple[Demonstration, str, MemoryRating]:
    label = MemoryFeedback.from_dict(feedback.to_dict())
    demonstration = _demonstration(episode, transcript)
    if (
        label.reward > 0
        and label.expected_final is not None
        and demonstration.answer != label.expected_final
    ):
        raise FormatError(
            "positive feedback reference answer differs from the recorded final text"
        )
    demonstration_id = demonstration.id
    rating = MemoryRating(
        label.id,
        label.reward,
        document_hash({
            "demonstration_id": demonstration_id,
            "feedback": label.to_dict(),
        }),
    )
    return demonstration, demonstration_id, rating


def _apply_feedback(
    connection: sqlite3.Connection,
    demonstration: Demonstration,
    demonstration_id: str,
    rating: MemoryRating,
) -> tuple[MemoryEntry, bool]:
    payload = encode(demonstration.to_dict()).encode("ascii")
    stored = connection.execute(
        "SELECT document FROM demonstrations WHERE id = ?", (demonstration_id,)
    ).fetchone()
    if stored is None:
        if (
            connection.execute("SELECT COUNT(*) FROM demonstrations").fetchone()[0]
            >= _MAX_ENTRIES
        ):
            raise FormatError(
                f"memory store is limited to {_MAX_ENTRIES} demonstrations"
            )
        connection.execute(
            "INSERT INTO demonstrations VALUES (?, ?)", (demonstration_id, payload)
        )
    elif stored[0] != payload:
        raise FormatError("stored demonstration does not match its fingerprint")
    prior = _ratings(connection, demonstration_id)
    previous = next((item for item in prior if item.id == rating.id), None)
    if previous is not None:
        if previous != rating:
            raise FormatError(
                "feedback ID already has different content for this demonstration"
            )
        return MemoryEntry(demonstration, prior), False
    if len(prior) >= MAX_RATINGS:
        raise FormatError(f"demonstration is limited to {MAX_RATINGS} ratings")
    connection.execute(
        "INSERT INTO ratings VALUES (?, ?, ?, ?)",
        (demonstration_id, rating.id, rating.reward, rating.fingerprint),
    )
    return MemoryEntry(
        demonstration, tuple(sorted((*prior, rating), key=lambda item: item.id))
    ), True


class MemoryStore:
    """Retain up to 512 verified demonstrations and 64 ratings per demonstration."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()

    def learn(
        self,
        episode: ToolEpisode,
        transcript: ToolTranscript,
        feedback: MemoryFeedback,
    ) -> tuple[MemoryEntry, bool]:
        """Apply validated feedback and return the entry and whether it changed."""
        [result] = self.learn_many(((episode, transcript, feedback),))
        return result

    def learn_many(
        self,
        records: Iterable[tuple[ToolEpisode, ToolTranscript, MemoryFeedback]],
    ) -> tuple[tuple[MemoryEntry, bool], ...]:
        """Replay a bounded batch before applying its labels in one transaction."""
        bounded = tuple(islice(records, _MAX_ENTRIES + 1))
        if len(bounded) > _MAX_ENTRIES:
            raise FormatError(
                f"memory feedback batch is limited to {_MAX_ENTRIES} records"
            )
        prepared = tuple(starmap(_prepare_feedback, bounded))
        if not prepared:
            return ()
        try:
            with closing(sqlite3.connect(self.path)) as connection, connection:
                connection.execute("PRAGMA trusted_schema = OFF")
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("BEGIN IMMEDIATE")
                _check_database(connection, create=True)
                return tuple(_apply_feedback(connection, *item) for item in prepared)
        except sqlite3.Error as error:
            raise FormatError(
                f"cannot update memory store {self.path}: {error}"
            ) from error

    def _snapshot(self) -> tuple[tuple[MemoryEntry, ...], str]:
        entries = []
        try:
            with (
                closing(
                    sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
                ) as connection,
                connection,
            ):
                connection.execute("PRAGMA trusted_schema = OFF")
                connection.execute("BEGIN")
                _check_database(connection)
                records = connection.execute(
                    """
                    SELECT id, CASE WHEN length(document) <= ? THEN document END
                    FROM demonstrations ORDER BY id LIMIT ?
                    """,
                    (MAX_DEMONSTRATION_BYTES, _MAX_ENTRIES + 1),
                ).fetchall()
                if len(records) > _MAX_ENTRIES:
                    raise FormatError(
                        f"memory store has more than {_MAX_ENTRIES} demonstrations"
                    )
                for demonstration_id, payload in records:
                    if not isinstance(payload, bytes):
                        raise FormatError(
                            "stored demonstration has an invalid type or size"
                        )
                    demonstration = Demonstration.from_dict(decode(payload))
                    if demonstration.id != demonstration_id:
                        raise FormatError(
                            "stored demonstration does not match its fingerprint"
                        )
                    ratings = _ratings(connection, demonstration_id)
                    if not ratings:
                        raise FormatError("stored demonstration has no ratings")
                    entries.append(MemoryEntry(demonstration, ratings))
        except sqlite3.Error as error:
            raise FormatError(
                f"cannot read memory store {self.path}: {error}"
            ) from error
        fingerprint = document_hash({
            "schema": "decisiongraph.tool-memory-snapshot.v2",
            "entries": [item.to_dict() for item in entries],
        })
        return tuple(entries), fingerprint

    def select(
        self,
        episode: ToolEpisode,
        limits: RetrievalLimits = _DEFAULT_LIMITS,
        *,
        embeddings: MemoryEmbeddingTable | None = None,
    ) -> MemorySelection:
        """Rank similar positive demonstrations within the match and context limits."""
        entries, fingerprint = self._snapshot()
        return select_memory(
            episode, fingerprint, entries, limits, embeddings=embeddings
        )

    def verify_selection(
        self,
        episode: ToolEpisode,
        selection: MemorySelection,
        *,
        embeddings: MemoryEmbeddingTable | None = None,
    ) -> None:
        """Independently reproduce a selection from the original store snapshot."""
        if selection.embeddings is not None:
            if embeddings is None:
                raise FormatError(
                    "verifying semantic retrieval against the store requires its original embedding table"
                )
            if embeddings.fingerprint != selection.embeddings.table_fingerprint:
                raise ReplayMismatch(
                    "memory embedding table identity differs from the trace"
                )
        elif embeddings is not None:
            raise FormatError(
                "lexical memory selection does not use an embedding table"
            )
        actual = self.select(episode, selection.limits, embeddings=embeddings)
        if actual.fingerprint != selection.fingerprint:
            raise ReplayMismatch(
                "memory selection differs from the supplied store snapshot"
            )
