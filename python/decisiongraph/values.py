"""Scalar types shared by graph definitions and experiment records."""

from __future__ import annotations

import math
import re
from functools import lru_cache
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import TypeAlias

Value: TypeAlias = float | bool | str
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")


class FormatError(ValueError):
    """A graph or record does not match the v2 data contract."""


class Kind(StrEnum):
    NUMBER = "number"
    BOOLEAN = "boolean"
    LABEL = "label"


@lru_cache(maxsize=8192)
def _is_name(value: str) -> bool:
    return _NAME.fullmatch(value) is not None


def identifier(value: object, where: str) -> str:
    if type(value) is str:
        if _is_name(value):
            return value
    elif isinstance(value, str) and _is_name(value):
        return value
    raise FormatError(f"{where} must be a name such as 'total-cost'")


def scalar(value: object, where: str) -> Value:
    kind = type(value)
    if kind is float:
        if math.isfinite(value):
            return value
    elif kind is int:
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number):
                return number
    elif kind is bool or isinstance(value, str):
        return value
    elif isinstance(value, (float, int)):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number):
                return number
    raise FormatError(f"{where} must be a finite number, boolean, or string")


def number(value: object, where: str) -> float:
    kind = type(value)
    if kind is float:
        if math.isfinite(value):
            return value
    elif kind is int:
        try:
            converted = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(converted):
                return converted
    elif kind is bool or kind is str:
        raise FormatError(f"{where} must be a number")
    else:
        parsed = scalar(value, where)
        if not isinstance(parsed, float):
            raise FormatError(f"{where} must be a number")
        return parsed
    raise FormatError(f"{where} must be a finite number, boolean, or string")


def integer(value: object, where: str, minimum: int, maximum: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not minimum <= value <= maximum
    ):
        raise FormatError(f"{where} must be an integer between {minimum} and {maximum}")
    return value


def kind_of(value: Value) -> Kind:
    kind = type(value)
    if kind is float:
        return Kind.NUMBER
    if kind is bool:
        return Kind.BOOLEAN
    if kind is str:
        return Kind.LABEL
    if isinstance(value, bool):
        return Kind.BOOLEAN
    if isinstance(value, str):
        return Kind.LABEL
    return Kind.NUMBER


def scalar_fields(values: object, where: str) -> Mapping[str, Value]:
    if type(values) is not dict and not isinstance(values, Mapping):
        raise FormatError(f"{where} must be an object")
    result = {}
    finite = math.isfinite
    is_name = _is_name
    validate_name = identifier
    convert = scalar
    for key, value in values.items():
        if type(key) is str and is_name(key):
            name = key
        else:
            name = validate_name(key, where)
        kind = type(value)
        if kind is float:
            if finite(value):
                result[name] = value
                continue
        elif kind is bool or kind is str:
            result[name] = value
            continue
        elif kind is int:
            try:
                number = float(value)
            except OverflowError:
                pass
            else:
                if finite(number):
                    result[name] = number
                    continue
        result[name] = convert(value, f"{where}.{key}")
    return MappingProxyType(result)
