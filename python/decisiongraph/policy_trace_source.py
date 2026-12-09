"""Check that a local policy trace source stays bound to its opened revision."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
from typing import BinaryIO

from .experiment import ReplayMismatch
from .formats import decode
from .policy_records import PolicyEpisode, _digest
from .values import FormatError

_MAX_TRACE_RECORD_BYTES = 64 * 1024 * 1024


def _revision(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _open_trace_descriptor(path: str, flags: int) -> int:
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0)
    return os.open(path, flags)


@contextmanager
def open_trace_source(
    path: Path, *, max_bytes: int | None, limit_error: str | None = None
) -> Iterator[BinaryIO]:
    """Open a trace and check its file identity and revision after successful replay."""
    if not S_ISREG(path.stat().st_mode):
        raise FormatError(f"{path}: policy trace source must be a regular file")
    # The custom opener avoids blocking if the path was replaced with a FIFO.
    with open(path, "rb", opener=_open_trace_descriptor) as source:
        before = os.fstat(source.fileno())
        if not S_ISREG(before.st_mode):
            raise FormatError(f"{path}: policy trace source must be a regular file")
        if max_bytes is not None and before.st_size > max_bytes:
            raise FormatError(
                limit_error or f"{path}: trace source exceeds {max_bytes:,} bytes"
            )
        yield source
        changed = f"{path}: policy trace source changed during replay"
        try:
            opened = _revision(os.fstat(source.fileno()))
            named = _revision(path.stat())
        except OSError as error:
            raise ReplayMismatch(changed) from error
        if not _revision(before) == opened == named:
            raise ReplayMismatch(changed)


def read_trace_episodes(
    path: Path,
    *,
    max_bytes: int | None,
    label: str,
    expected_source_sha256: str | None = None,
) -> Iterator[tuple[int, PolicyEpisode]]:
    """Yield numbered policy episodes from one checked JSONL source."""
    digest = None
    if expected_source_sha256 is not None:
        _digest(expected_source_sha256, "expected source SHA-256")
        digest = sha256()
    remaining = max_bytes
    line_number = 0
    record_limit = _MAX_TRACE_RECORD_BYTES + 2
    read_limit = record_limit if remaining is None else min(record_limit, remaining)
    limit_error = (
        f"{path}: {label} exceed {max_bytes:,} bytes" if max_bytes is not None else None
    )
    with open_trace_source(
        path, max_bytes=max_bytes, limit_error=limit_error
    ) as source:
        while line := source.readline(read_limit + 1):
            line_number += 1
            if remaining is not None:
                remaining -= len(line)
                if remaining < 0:
                    raise FormatError(limit_error)
                read_limit = min(record_limit, remaining)
            ending = 2 if line.endswith(b"\r\n") else int(line.endswith(b"\n"))
            if len(line) - ending > _MAX_TRACE_RECORD_BYTES:
                raise FormatError(
                    f"{path}:{line_number}: policy trace record exceeds "
                    f"{_MAX_TRACE_RECORD_BYTES:,} bytes"
                )
            try:
                episode = PolicyEpisode.from_dict(decode(line))
            except FormatError as error:
                raise FormatError(f"{path}:{line_number}: {error}") from error
            if digest is not None:
                digest.update(line)
            yield line_number, episode
    if digest is not None and digest.hexdigest() != expected_source_sha256:
        raise ReplayMismatch(
            f"{path}: policy trace source SHA-256 differs from expected digest"
        )
