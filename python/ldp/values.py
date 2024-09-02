"""Scalar types shared by graph definitions and experiment records."""

from __future__ import annotations

import math
import re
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


def identifier(value: object, where: str) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise FormatError(f"{where} must be a name such as 'total-cost'")
    return value


def scalar(value: object, where: str) -> Value:
    if isinstance(value, (bool, str)):
        return value
    if isinstance(value, (float, int)):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number):
                return number
    raise FormatError(f"{where} must be a finite number, boolean, or string")


def kind_of(value: Value) -> Kind:
    if isinstance(value, bool):
        return Kind.BOOLEAN
    if isinstance(value, str):
        return Kind.LABEL
    return Kind.NUMBER


def scalar_fields(values: object, where: str) -> Mapping[str, Value]:
    if not isinstance(values, Mapping):
        raise FormatError(f"{where} must be an object")
    return MappingProxyType({
        identifier(key, where): scalar(value, f"{where}.{key}")
        for key, value in values.items()
    })
