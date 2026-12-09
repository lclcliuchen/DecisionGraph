"""Persist verified neural trajectories in a bounded, transactional FIFO."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

from decisiongraph.formats import decode, encode
from decisiongraph.policy import PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_records import PolicyEpisode
from decisiongraph.policy_trace_source import read_trace_episodes
from decisiongraph.values import FormatError, integer

from .checkpoint import NeuralCheckpoint

MAX_BUFFER_EPISODES = 4096
_MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
_MAX_APPEND_TRACE_BYTES = 64 * 1024 * 1024
_APPEND_BATCH_SIZE = 32
_TRACE_ID_MEMORY_LIMIT = 4_096
_TRACE_ID_MEMORY_BYTES = 1 << 20
_TRACE_ID_CACHE_KIB = 256
_APPLICATION_ID = 0x4C445242
_VERSION = 1


def _document_hash(document: object) -> str:
    return hashlib.sha256(encode(document).encode("ascii")).hexdigest()


def _checkpoint_identity(document: Mapping[str, object]) -> str:
    fingerprint = document["sha256"]
    assert isinstance(fingerprint, str)
    return fingerprint


def verify_behavior(distribution: PolicyDistribution) -> None:
    """Require overlap with every action of the supplied environment."""
    if any(
        probability <= 0
        for state in distribution.probabilities.values()
        for probability in state.values()
    ):
        raise FormatError("behavior policy must give every action positive probability")


@dataclass(frozen=True, slots=True)
class ReplayExperience:
    behavior_fingerprint: str
    episode: PolicyEpisode

    @property
    def identity(self) -> str:
        return _document_hash([
            self.episode.graph_fingerprint,
            self.episode.environment_fingerprint,
            self.episode.seed,
        ])

    @property
    def fingerprint(self) -> str:
        return _document_hash([self.behavior_fingerprint, self.episode.to_dict()])


@dataclass(frozen=True, slots=True)
class ReplaySnapshot:
    capacity: int
    experiences: tuple[ReplayExperience, ...]
    behaviors: Mapping[str, NeuralCheckpoint]

    @property
    def fingerprint(self) -> str:
        return _document_hash({
            "schema": "decisiongraph.neural-replay-snapshot.v2",
            "capacity": self.capacity,
            "ordered_sha256": [
                experience.fingerprint for experience in self.experiences
            ],
        })

    def summary(self) -> dict[str, object]:
        return {
            "schema": "decisiongraph.neural-replay-buffer-summary.v2",
            "capacity": self.capacity,
            "episodes": len(self.experiences),
            "behavior_checkpoints": len(self.behaviors),
            "environment_sha256": sorted({
                item.episode.environment_fingerprint for item in self.experiences
            }),
            "buffer_sha256": self.fingerprint,
        }


def _initialized(connection: sqlite3.Connection) -> bool:
    (application,) = connection.execute("PRAGMA application_id").fetchone()
    (version,) = connection.execute("PRAGMA user_version").fetchone()
    return (application, version) == (_APPLICATION_ID, _VERSION)


def _capacity(connection: sqlite3.Connection) -> int:
    if not _initialized(connection):
        raise FormatError("not a supported DecisionGraph neural replay buffer")
    rows = connection.execute("SELECT capacity FROM metadata LIMIT 2").fetchall()
    if len(rows) != 1:
        raise FormatError("replay buffer requires one capacity record")
    return integer(rows[0][0], "replay buffer capacity", 1, MAX_BUFFER_EPISODES)


def _initialize(connection: sqlite3.Connection, capacity: int) -> None:
    if _initialized(connection):
        if _capacity(connection) != capacity:
            raise FormatError("existing replay buffer capacity differs")
        return
    (application,) = connection.execute("PRAGMA application_id").fetchone()
    (version,) = connection.execute("PRAGMA user_version").fetchone()
    if (application, version) != (0, 0) or connection.execute(
        "SELECT 1 FROM sqlite_schema LIMIT 1"
    ).fetchone():
        raise FormatError("not a supported DecisionGraph neural replay buffer")
    connection.execute("CREATE TABLE metadata (capacity INTEGER NOT NULL)")
    connection.execute(
        "CREATE TABLE behaviors (id TEXT PRIMARY KEY NOT NULL, document BLOB NOT NULL)"
    )
    connection.execute("""
        CREATE TABLE experiences (
            ordinal INTEGER PRIMARY KEY,
            id TEXT UNIQUE NOT NULL,
            behavior TEXT NOT NULL REFERENCES behaviors(id),
            document BLOB NOT NULL
        )
        """)
    connection.execute("INSERT INTO metadata VALUES (?)", (capacity,))
    connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
    connection.execute(f"PRAGMA user_version = {_VERSION}")


def _validate_storage(connection: sqlite3.Connection, capacity: int) -> None:
    size, experience_bytes = connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(length(document)), 0) FROM experiences"
    ).fetchone()
    policies, policy_bytes = connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(length(document)), 0) FROM behaviors"
    ).fetchone()
    if size > capacity or policies > size:
        raise FormatError(
            "replay buffer exceeds its capacity or has unused checkpoints"
        )
    if experience_bytes + policy_bytes > _MAX_SNAPSHOT_BYTES:
        raise FormatError(f"replay snapshot exceeds {_MAX_SNAPSHOT_BYTES:,} bytes")


def _decode_snapshot(connection: sqlite3.Connection, capacity: int) -> ReplaySnapshot:
    _validate_storage(connection, capacity)
    policies = {}
    for fingerprint, payload in connection.execute(
        "SELECT id, document FROM behaviors"
    ):
        if not isinstance(payload, bytes):
            raise FormatError("stored behavior checkpoint must be binary JSON")
        document = decode(payload)
        checkpoint = NeuralCheckpoint.from_dict(document)
        if _checkpoint_identity(document) != fingerprint:
            raise FormatError("stored behavior checkpoint fingerprint differs")
        policies[fingerprint] = checkpoint

    experiences = []
    for identity, fingerprint, payload in connection.execute(
        "SELECT id, behavior, document FROM experiences ORDER BY ordinal"
    ):
        if fingerprint not in policies:
            raise FormatError("stored experience is missing its behavior checkpoint")
        if not isinstance(payload, bytes):
            raise FormatError("stored replay experience must be binary JSON")
        item = ReplayExperience(fingerprint, PolicyEpisode.from_dict(decode(payload)))
        if item.identity != identity:
            raise FormatError("stored replay experience identity differs")
        experiences.append(item)
    if set(policies) != {item.behavior_fingerprint for item in experiences}:
        raise FormatError("stored replay buffer has unused behavior checkpoints")
    return ReplaySnapshot(capacity, tuple(experiences), MappingProxyType(policies))


def _verified_rows(
    distribution: PolicyDistribution,
    fingerprint: str,
    episodes: Iterable[PolicyEpisode],
) -> Iterator[tuple[str, str, bytes]]:
    for episode in episodes:
        raw = episode.to_dict()
        verified = PolicyEpisode.from_dict(raw)
        distribution.verify(verified)
        payload = encode(raw).encode("ascii")
        if len(payload) > _MAX_SNAPSHOT_BYTES:
            raise FormatError(
                f"replay experience exceeds {_MAX_SNAPSHOT_BYTES:,} bytes"
            )
        yield ReplayExperience(fingerprint, verified).identity, fingerprint, payload


@contextmanager
def _trace_id_table(initial: set[bytes]) -> Iterator[sqlite3.Connection]:
    with (
        TemporaryDirectory(prefix="decisiongraph-replay-ids-") as directory,
        closing(sqlite3.connect(Path(directory) / "ids.sqlite3")) as connection,
    ):
        # This index is recreated for every append and discarded on close.
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute(f"PRAGMA cache_size = -{_TRACE_ID_CACHE_KIB}")
        connection.execute(
            "CREATE TABLE episode_ids (id BLOB PRIMARY KEY) WITHOUT ROWID"
        )
        connection.executemany(
            "INSERT INTO episode_ids VALUES (?)", ((identity,) for identity in initial)
        )
        yield connection


def _file_episodes(
    path: Path,
    max_bytes: int | None,
    *,
    expected_source_sha256: str | None = None,
) -> Generator[PolicyEpisode, None, None]:
    identities: set[bytes] = set()
    retained_bytes = 0
    database = None
    with ExitStack() as scratch:
        try:
            for line, episode in read_trace_episodes(
                path,
                max_bytes=max_bytes,
                label="replay traces",
                expected_source_sha256=expected_source_sha256,
            ):
                identity = episode.id.encode("utf-8", "surrogatepass")
                if database is None:
                    duplicate = identity in identities
                    identities.add(identity)
                    retained_bytes += len(identity)
                    if not duplicate and (
                        len(identities) > _TRACE_ID_MEMORY_LIMIT
                        or retained_bytes > _TRACE_ID_MEMORY_BYTES
                    ):
                        database = scratch.enter_context(_trace_id_table(identities))
                        identities.clear()
                else:
                    inserted = database.execute(
                        "INSERT OR IGNORE INTO episode_ids VALUES (?)", (identity,)
                    ).rowcount
                    duplicate = inserted == 0
                if duplicate:
                    raise FormatError(
                        f"{path}:{line}: duplicate episode ID {episode.id!r}"
                    )
                yield episode
        except sqlite3.Error as error:
            raise FormatError(
                f"{path}: cannot check replay trace episode IDs: {error}"
            ) from error


def _append_batch(
    connection: sqlite3.Connection,
    rows: Iterable[tuple[str, str, bytes]],
    behavior: tuple[str, bytes],
    capacity: int,
) -> int:
    identity, payload = behavior
    stored = connection.execute(
        "SELECT document FROM behaviors WHERE id = ?", (identity,)
    ).fetchone()
    if stored is None:
        connection.execute("INSERT INTO behaviors VALUES (?, ?)", behavior)
    elif stored[0] != payload:
        raise FormatError("stored behavior checkpoint fingerprint differs")
    inserted = connection.executemany(
        "INSERT INTO experiences (id, behavior, document) VALUES (?, ?, ?) ON CONFLICT(id) DO NOTHING",
        rows,
    ).rowcount
    connection.execute(
        """
        DELETE FROM experiences WHERE ordinal IN (
            SELECT ordinal FROM experiences ORDER BY ordinal DESC LIMIT -1 OFFSET ?
        )
        """,
        (capacity,),
    )
    connection.execute(
        "DELETE FROM behaviors WHERE id NOT IN (SELECT behavior FROM experiences)"
    )
    _validate_storage(connection, capacity)
    return inserted


class ReplayBuffer:
    """Store FIFO experiences from one or more verified behavior checkpoints."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()

    @classmethod
    def create(cls, path: str | Path, *, capacity: int) -> ReplayBuffer:
        """Create a buffer or reopen one with the same declared capacity."""
        size = integer(capacity, "replay buffer capacity", 1, MAX_BUFFER_EPISODES)
        buffer = cls(path)
        try:
            descriptor = os.open(
                buffer.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
            )
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        with buffer._connection(write=True) as connection:
            _initialize(connection, size)
        return buffer

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        mode = "rw" if write else "ro"
        try:
            with (
                closing(
                    sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True)
                ) as connection,
                connection,
            ):
                connection.execute("PRAGMA trusted_schema = OFF")
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield connection
        except sqlite3.Error as error:
            raise FormatError(
                f"cannot access replay buffer {self.path}: {error}"
            ) from error

    def append(
        self,
        behavior: NeuralCheckpoint,
        environment: PolicyEnvironment,
        episodes: Iterable[PolicyEpisode],
    ) -> int:
        """Verify a batch, append its new experiences, and evict the oldest rows."""
        document = behavior.to_dict()
        fingerprint = _checkpoint_identity(document)
        source = (fingerprint, encode(document).encode("ascii"))
        distribution = NeuralCheckpoint.from_dict(document).actor().bind(environment)
        verify_behavior(distribution)
        rows = _verified_rows(distribution, fingerprint, episodes)

        inserted = 0
        with self._connection(write=True) as connection:
            capacity = _capacity(connection)
            _validate_storage(connection, capacity)
            for first in rows:
                batch = chain((first,), islice(rows, _APPEND_BATCH_SIZE - 1))
                inserted += _append_batch(connection, batch, source, capacity)
        return inserted

    def append_file(
        self,
        behavior: NeuralCheckpoint,
        environment: PolicyEnvironment,
        path: str | Path,
        *,
        max_bytes: int | None = _MAX_APPEND_TRACE_BYTES,
        expected_source_sha256: str | None = None,
    ) -> int:
        """Stream a checked JSONL file into one all-or-nothing append."""
        if max_bytes is not None and (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 1
        ):
            raise FormatError("replay trace byte limit must be a positive integer")
        source = Path(path)
        try:
            overlaps = source.samefile(self.path)
        except FileNotFoundError:
            overlaps = False
        if overlaps:
            raise FormatError("replay trace file refers to the destination buffer")
        with closing(
            _file_episodes(
                source, max_bytes, expected_source_sha256=expected_source_sha256
            )
        ) as episodes:
            return self.append(behavior, environment, episodes)

    def snapshot(self) -> ReplaySnapshot:
        """Read one ordered, content-checked set of evidence."""
        with self._connection() as connection:
            return _decode_snapshot(connection, _capacity(connection))

    def summary(self) -> dict[str, object]:
        return self.snapshot().summary()
