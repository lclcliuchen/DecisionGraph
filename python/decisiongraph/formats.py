"""Strict JSON parsing for the declarative local formats."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from hashlib import sha256
from math import isfinite
from typing import Any, NoReturn

from .values import FormatError


def _reject_constant(name: str) -> NoReturn:
    raise FormatError(f"invalid JSON number {name}")


def _finite_float(literal: str) -> float:
    value = float(literal)
    if not isfinite(value):
        raise FormatError("JSON number is outside the finite binary64 range")
    return value


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = dict(items)
    if len(obj) != len(items):
        seen: set[str] = set()
        for key, _ in items:
            if key in seen:
                raise FormatError(f"duplicate JSON field {key!r}")
            seen.add(key)
    return obj


_ENCODER = json.JSONEncoder(
    allow_nan=False, sort_keys=True, separators=(",", ":")
)
_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique_object,
    parse_constant=_reject_constant,
    parse_float=_finite_float,
)
_PLAIN_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique_object,
    parse_constant=_reject_constant,
)


def _decode_json(payload: bytes, *, parse_float: Callable[[str], float]) -> Any:
    try:
        if parse_float is _finite_float:
            return _DECODER.decode(payload.decode("utf-8"))
        if parse_float is float:
            return _PLAIN_DECODER.decode(payload.decode("utf-8"))
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=parse_float,
        )
    except FormatError:
        raise
    except (ValueError, RecursionError) as error:
        raise FormatError(f"invalid JSON: {error}") from error


def decode(payload: bytes) -> Any:
    try:
        return _DECODER.decode(payload.decode("utf-8"))
    except FormatError:
        raise
    except (ValueError, RecursionError) as error:
        raise FormatError(f"invalid JSON: {error}") from error


def encode(value: Any) -> str:
    return _ENCODER.encode(value)


def document_hash(document: object) -> str:
    return sha256(encode(document).encode("ascii")).hexdigest()


def fields(
    value: object,
    where: str,
    *,
    required: set[str] | frozenset[str],
    optional: Iterable[str] = (),
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FormatError(f"{where} must be an object")
    keys = value.keys()
    if keys == required:
        return value
    if not all(isinstance(key, str) for key in value):
        raise FormatError(f"{where} must be an object")
    if missing := required - keys:
        raise FormatError(f"{where} is missing fields: {', '.join(sorted(missing))}")
    allowed = required if not optional else required | set(optional)
    if unknown := keys - allowed:
        raise FormatError(
            f"{where} contains unknown fields: {', '.join(sorted(unknown))}"
        )
    return value
