"""Transactional, ordered checkpoints for seeded policy batches."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from .experiment import ReplayMismatch
from .formats import decode, encode
from .policy_records import PolicyEpisode
from .values import FormatError

MAX_BATCH_EPISODES = 512
_MAX_RECORD_BYTES = 768 * 1024
_MAX_TRACE_BYTES = 16 * 1024 * 1024
_APPLICATION_ID = 0x4C445042
_VERSION = 1


class PolicyBatchCheckpoint:
    """Store one manifest-bound prefix, committing each episode independently."""

    def __init__(self, path: str | Path, manifest: str):
        self.path = Path(path)
        self.manifest = manifest

    def _bind(self, connection: sqlite3.Connection, *, create: bool = False) -> None:
        application = connection.execute("PRAGMA application_id").fetchone()[0]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if (application, version) == (_APPLICATION_ID, _VERSION):
            row = connection.execute("SELECT fingerprint FROM manifest").fetchall()
            if row != [(self.manifest,)]:
                raise ReplayMismatch(
                    "policy batch checkpoint belongs to a different manifest"
                )
            return
        if (
            not create
            or (application, version) != (0, 0)
            or connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
        ):
            raise FormatError("not a supported policy batch checkpoint")
        connection.execute("CREATE TABLE manifest (fingerprint TEXT NOT NULL)")
        connection.execute(
            "CREATE TABLE episodes (ordinal INTEGER PRIMARY KEY NOT NULL CHECK(ordinal >= 0), document BLOB NOT NULL)"
        )
        connection.execute("INSERT INTO manifest VALUES (?)", (self.manifest,))
        connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {_VERSION}")

    def load(self) -> tuple[PolicyEpisode, ...]:
        """Read a coherent prefix or initialize a new empty checkpoint."""
        try:
            with closing(sqlite3.connect(self.path)) as connection, connection:
                connection.execute("PRAGMA trusted_schema = OFF")
                connection.execute("BEGIN IMMEDIATE")
                self._bind(connection, create=True)
                count, size, largest = connection.execute(
                    "SELECT COUNT(*), COALESCE(SUM(length(document)), 0), "
                    "COALESCE(MAX(length(document)), 0) FROM episodes"
                ).fetchone()
                if (
                    count > MAX_BATCH_EPISODES
                    or size > _MAX_TRACE_BYTES
                    or largest > _MAX_RECORD_BYTES
                ):
                    raise FormatError(
                        "policy batch checkpoint exceeds its trace limits"
                    )
                records = connection.execute(
                    "SELECT ordinal, document FROM episodes ORDER BY ordinal"
                ).fetchall()
        except sqlite3.Error as error:
            raise FormatError(
                f"cannot read policy batch checkpoint {self.path}: {error}"
            ) from error
        return self._parse(records)

    @staticmethod
    def _parse(records: list[tuple[int, bytes]]) -> tuple[PolicyEpisode, ...]:
        episodes = []
        for expected, (ordinal, encoded) in enumerate(records):
            if ordinal != expected or not isinstance(encoded, bytes):
                raise ReplayMismatch(
                    "policy batch checkpoint is not a contiguous episode prefix"
                )
            try:
                episode = PolicyEpisode.from_dict(decode(encoded))
            except FormatError as error:
                raise ReplayMismatch(
                    f"invalid checkpoint episode {ordinal}: {error}"
                ) from error
            if encode(episode.to_dict()).encode("ascii") != encoded:
                raise ReplayMismatch(
                    f"policy batch checkpoint episode {ordinal} is not canonical"
                )
            episodes.append(episode)
        return tuple(episodes)

    def append(self, ordinal: int, episode: PolicyEpisode) -> None:
        """Commit one job, or accept an identical commit from a concurrent runner."""
        payload = encode(episode.to_dict()).encode("ascii")
        if len(payload) > _MAX_RECORD_BYTES:
            raise FormatError("policy batch episode exceeds its trace size limit")
        try:
            with closing(sqlite3.connect(self.path)) as connection, connection:
                connection.execute("PRAGMA trusted_schema = OFF")
                connection.execute("BEGIN IMMEDIATE")
                self._bind(connection)
                existing = connection.execute(
                    "SELECT document FROM episodes WHERE ordinal = ?", (ordinal,)
                ).fetchone()
                if existing is not None:
                    if existing[0] != payload:
                        raise ReplayMismatch(
                            f"conflicting policy batch episode at ordinal {ordinal}"
                        )
                    return
                count, size = connection.execute(
                    "SELECT COUNT(*), COALESCE(SUM(length(document)), 0) FROM episodes"
                ).fetchone()
                if count != ordinal:
                    raise ReplayMismatch(
                        "policy batch append would leave a gap in the checkpoint"
                    )
                if (
                    count >= MAX_BATCH_EPISODES
                    or size + len(payload) > _MAX_TRACE_BYTES
                ):
                    raise FormatError(
                        "policy batch checkpoint exceeds its trace limits"
                    )
                connection.execute(
                    "INSERT INTO episodes VALUES (?, ?)", (ordinal, payload)
                )
        except sqlite3.Error as error:
            raise FormatError(
                f"cannot write policy batch checkpoint {self.path}: {error}"
            ) from error
