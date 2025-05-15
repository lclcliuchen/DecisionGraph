"""Check that a local policy trace source stays bound to its opened revision."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from .experiment import ReplayMismatch
from .formats import decode
from .policy_records import PolicyEpisode
from .values import FormatError


def _revision(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def open_trace_source(
    path: Path, *, max_bytes: int, limit_error: str
) -> Iterator[BinaryIO]:
    """Open a trace and check its file identity and revision after successful replay."""
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        if before.st_size > max_bytes:
            raise FormatError(limit_error)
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
    path: Path, *, max_bytes: int, label: str
) -> Iterator[tuple[int, PolicyEpisode]]:
    """Yield numbered policy episodes from one checked JSONL source."""
    remaining = max_bytes
    line_number = 0
    limit_error = f"{path}: {label} exceed {max_bytes:,} bytes"
    with open_trace_source(
        path, max_bytes=max_bytes, limit_error=limit_error
    ) as source:
        while line := source.readline(remaining + 1):
            line_number += 1
            remaining -= len(line)
            if remaining < 0:
                raise FormatError(limit_error)
            try:
                episode = PolicyEpisode.from_dict(decode(line))
            except FormatError as error:
                raise FormatError(f"{path}:{line_number}: {error}") from error
            yield line_number, episode
