"""Numeric tolerances for typed tool evaluation outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from decisiongraph.formats import fields
from decisiongraph.values import FormatError, Value, number


@dataclass(frozen=True, slots=True)
class OutputTolerance:
    abs_tol: float = 0.0
    rel_tol: float = 0.0

    @classmethod
    def from_dict(cls, raw: object, scope: str) -> OutputTolerance:
        limits = fields(
            raw,
            f"{scope} numeric tolerance",
            required=set(),
            optional={"abs_tol", "rel_tol"},
        )
        absolute = number(
            limits.get("abs_tol", 0), f"absolute {scope} output tolerance"
        )
        relative = number(
            limits.get("rel_tol", 0), f"relative {scope} output tolerance"
        )
        if absolute < 0 or relative < 0:
            raise FormatError(f"{scope} output tolerances must be nonnegative")
        return cls(absolute, relative)

    def to_dict(self) -> dict[str, float]:
        return {"abs_tol": self.abs_tol, "rel_tol": self.rel_tol}


EXACT_OUTPUT = OutputTolerance()


def parse_output_tolerances(
    raw: object, expected: Mapping[str, Value] | None, *, scope: str
) -> Mapping[str, OutputTolerance]:
    numeric_outputs = {
        name for name, value in (expected or {}).items() if isinstance(value, float)
    }
    limits = fields(
        raw,
        f"{scope} tolerances for numeric outputs",
        required=set(),
        optional=numeric_outputs,
    )
    return MappingProxyType({
        name: OutputTolerance.from_dict(item, scope) for name, item in limits.items()
    })
