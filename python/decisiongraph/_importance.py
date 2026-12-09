"""Stable finite-horizon importance weight arithmetic and diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
)
from enum import StrEnum

ZERO = Decimal(0)
ONE = Decimal(1)
WEIGHT_CONTEXT = Context(
    prec=80,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[InvalidOperation, DivisionByZero, Overflow],
)


def log_weight(weight: Decimal) -> float | None:
    if not weight:
        return None
    power = weight.adjusted()
    return math.log(float(weight.scaleb(-power))) + power * math.log(10)


@dataclass(slots=True)
class SignedSum:
    total: Decimal = ZERO
    correction: Decimal = ZERO

    def add(self, term: Decimal) -> None:
        updated = self.total + term
        larger, smaller = (
            (self.total, term) if abs(self.total) >= abs(term) else (term, self.total)
        )
        self.correction += (larger - updated) + smaller
        self.total = updated

    @property
    def value(self) -> Decimal:
        return self.total + self.correction


@dataclass(slots=True)
class WeightTally:
    total: Decimal = ZERO
    squares: Decimal = ZERO
    maximum: Decimal = ZERO
    positive: int = 0

    def add(self, weight: Decimal) -> None:
        self.total += weight
        self.squares += weight * weight
        self.maximum = max(self.maximum, weight)
        self.positive += bool(weight)

    def merge(self, other: WeightTally) -> WeightTally:
        return WeightTally(
            self.total + other.total,
            self.squares + other.squares,
            max(self.maximum, other.maximum),
            self.positive + other.positive,
        )

    def describe(self, count: int) -> WeightDiagnostics:
        return WeightDiagnostics(
            self.positive,
            count - self.positive,
            float(min(Decimal(self.positive), self.total * self.total / self.squares))
            if self.squares
            else 0.0,
            log_weight(self.total),
            log_weight(self.maximum),
            float(self.maximum / self.total) if self.total else None,
        )


@dataclass(frozen=True, slots=True)
class WeightDiagnostics:
    positive: int
    zero: int
    effective_sample_size: float
    log_weight_sum: float | None
    max_log_weight: float | None
    max_weight_share: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "positive": self.positive,
            "zero": self.zero,
            "effective_sample_size": self.effective_sample_size,
            "log_weight_sum": self.log_weight_sum,
            "max_log_weight": self.max_log_weight,
            "max_weight_share": self.max_weight_share,
        }


class EstimateStatus(StrEnum):
    VALID = "valid"
    MISSING_POLICY_SUPPORT = "missing_policy_support"
    ZERO_SAMPLE_WEIGHT = "zero_sample_weight"
    OUTSIDE_BINARY64 = "outside_binary64"


@dataclass(frozen=True, slots=True)
class ReturnEstimate:
    value: float | None
    status: EstimateStatus
    decimal_value: str | None = None

    @classmethod
    def measured(cls, value: Decimal) -> ReturnEstimate:
        rounded = float(value)
        if not math.isfinite(rounded) or (not rounded and value):
            return cls(None, EstimateStatus.OUTSIDE_BINARY64, str(value.normalize()))
        return cls(rounded, EstimateStatus.VALID)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"value": self.value, "status": self.status.value}
        if self.decimal_value is not None:
            result["decimal_value"] = self.decimal_value
        return result
