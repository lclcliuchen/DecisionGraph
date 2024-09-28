"""Strict JSON parsing for the declarative local formats."""

from __future__ import annotations

import json
from collections.abc import Iterable
from hashlib import sha256
from typing import Any, NoReturn

from .values import FormatError


def _reject_constant(name: str) -> NoReturn:
    raise FormatError(f"invalid JSON number {name}")


def _unique_object(items: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in items:
        if key in obj:
            raise FormatError(f"duplicate JSON field {key!r}")
        obj[key] = value
    return obj


def decode(payload: bytes) -> Any:
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except FormatError:
        raise
    except (ValueError, RecursionError) as error:
        raise FormatError(f"invalid JSON: {error}") from error


def encode(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def document_hash(document: object) -> str:
    return sha256(encode(document).encode("ascii")).hexdigest()


def fields(
    value: object,
    where: str,
    *,
    required: set[str],
    optional: Iterable[str] = (),
) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise FormatError(f"{where} must be an object")
    if missing := required - value.keys():
        raise FormatError(f"{where} is missing fields: {', '.join(sorted(missing))}")
    if unknown := value.keys() - required - set(optional):
        raise FormatError(
            f"{where} contains unknown fields: {', '.join(sorted(unknown))}"
        )
    return value
