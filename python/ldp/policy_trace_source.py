"""Check that a local policy trace source stays bound to its opened revision."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from .experiment import ReplayMismatch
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
