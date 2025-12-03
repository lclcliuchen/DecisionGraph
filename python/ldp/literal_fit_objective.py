"""Scalar training objectives for quantitative and binary graph outputs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TypeAlias

from .decision import EvaluationError
from .formats import fields
from .scalar_operations import sigmoid, softplus
from .values import FormatError, Value, identifier, number

_BINARY_LOG_LOSS = "binary_log_loss"
_WEIGHTED_OUTPUT_LOSS = "weighted_output_loss"
_MAX_WEIGHTED_OUTPUTS = 64
_Residual: TypeAlias = float | Fraction
_LossInput: TypeAlias = tuple[_Residual, float]


@dataclass(frozen=True, slots=True)
class _FitLoss:
    delta: float | None = None
    binary: bool = False

    @classmethod
    def from_dict(cls, raw: object) -> _FitLoss:
        if isinstance(raw, dict):
            kind = raw.get("kind")
            if isinstance(kind, str) and kind in {
                _BINARY_LOG_LOSS,
                "mean_squared_error",
            }:
                fields(raw, "literal fit loss", required={"kind"})
                return cls(binary=kind == _BINARY_LOG_LOSS)
        document = fields(raw, "literal fit loss", required={"kind", "delta"})
        if document["kind"] != "huber":
            raise FormatError(
                "literal fit loss kind must be 'huber' or 'binary_log_loss'"
            )
        delta = number(document["delta"], "Huber transition delta")
        if delta <= 0:
            raise FormatError("Huber transition delta must be positive")
        return cls(delta)

    @property
    def metric(self) -> str:
        if self.binary:
            return _BINARY_LOG_LOSS
        return "mean_squared_error" if self.delta is None else "huber_loss"

    def to_dict(self) -> dict[str, object]:
        if self.delta is not None:
            return {"kind": "huber", "delta": self.delta}
        return {"kind": self.metric}

    def target(self, raw: Value, label: str) -> float:
        if self.binary and isinstance(raw, bool):
            return float(raw)
        target = number(raw, label)
        if self.binary and not 0 <= target <= 1:
            raise FormatError(f"{label} must be in [0, 1] for binary log loss")
        return target

    def mean(self, inputs: Sequence[_LossInput], label: str) -> float:
        if self.binary:
            return _mean_binary_log_loss(inputs)
        residuals = [value for value, _ in inputs]
        if self.delta is None:
            return _mean_squared_error(residuals, label)
        return _mean_huber_loss(residuals, self.delta, label)

    def _derivative(self, operand: _LossInput) -> tuple[_Residual, int]:
        residual, target = operand
        if self.binary:
            logit = float(residual)
            slope = (
                (1 - target) - sigmoid(-logit)
                if logit >= 0
                else sigmoid(logit) - target
            )
            return slope, 1
        if self.delta is None:
            return residual, 2
        return min(self.delta, max(-self.delta, residual)), 1

    def cotangent(self, operand: _LossInput, labels: int) -> float:
        derivative, factor = self._derivative(operand)
        return factor * (float(derivative) / labels)

    def weighted_cotangent(
        self, operand: _LossInput, labels: int, fraction: Fraction
    ) -> float:
        derivative, factor = self._derivative(operand)
        return float(Fraction(derivative) * factor * fraction / labels)


@dataclass(frozen=True, slots=True)
class _WeightedOutput:
    loss: _FitLoss
    weight: float
    fraction: Fraction


@dataclass(frozen=True, slots=True)
class _WeightedLoss:
    outputs: Mapping[str, _WeightedOutput]

    @classmethod
    def from_dict(cls, raw: object) -> _WeightedLoss:
        settings = fields(raw, "weighted fit loss", required={"kind", "outputs"})
        table = settings["outputs"]
        if not isinstance(table, dict) or not 1 <= len(table) <= _MAX_WEIGHTED_OUTPUTS:
            raise FormatError(
                f"weighted fit loss requires 1 to {_MAX_WEIGHTED_OUTPUTS} outputs"
            )
        outputs = {}
        for raw_name, raw_output in table.items():
            name = identifier(raw_name, "weighted fit output")
            output = fields(
                raw_output, f"weighted fit output {name!r}", required={"loss", "weight"}
            )
            weight = number(output["weight"], f"fit weight for {name!r}")
            if weight <= 0:
                raise FormatError(f"fit weight for {name!r} must be positive")
            outputs[name] = _FitLoss.from_dict(output["loss"]), weight
        total = sum(Fraction(weight) for _, weight in outputs.values())
        return cls(
            MappingProxyType({
                name: _WeightedOutput(loss, weight, Fraction(weight) / total)
                for name, (loss, weight) in sorted(outputs.items())
            })
        )

    @property
    def metric(self) -> str:
        return _WEIGHTED_OUTPUT_LOSS

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "weighted_outputs",
            "outputs": {
                name: {"loss": item.loss.to_dict(), "weight": item.weight}
                for name, item in self.outputs.items()
            },
        }


_FitObjective: TypeAlias = _FitLoss | _WeightedLoss


def _parse_fit_objective(raw: object) -> _FitObjective:
    if isinstance(raw, dict) and raw.get("kind") == "weighted_outputs":
        return _WeightedLoss.from_dict(raw)
    return _FitLoss.from_dict(raw)


def _loss_for_output(objective: _FitObjective, name: str) -> _FitLoss:
    if isinstance(objective, _FitLoss):
        return objective
    if name not in objective.outputs:
        raise FormatError(f"target {name!r} has no configured fit objective")
    return objective.outputs[name].loss


@dataclass(frozen=True, slots=True)
class _OutputScore:
    output: _WeightedOutput
    mean: float
    count: int

    @property
    def contribution(self) -> Fraction:
        return Fraction(self.mean) * self.output.fraction

    def to_dict(self) -> dict[str, object]:
        ratio = self.output.fraction
        return {
            "metric": self.output.loss.metric,
            "labels": self.count,
            "mean_loss": self.mean,
            "weight": self.output.weight,
            "normalized_weight": {
                "numerator": ratio.numerator,
                "denominator": ratio.denominator,
            },
            "weighted_loss": float(self.contribution),
        }


@dataclass(frozen=True, slots=True)
class _FitMeasurement:
    loss: float
    outputs: Mapping[str, _OutputScore] | None = None


def _output_details(outputs: Mapping[str, _OutputScore]) -> dict[str, object]:
    return {name: row.to_dict() for name, row in outputs.items()}


def _measure_loss(
    rows: Sequence[Mapping[str, _LossInput]], objective: _FitObjective, label: str
) -> _FitMeasurement:
    if isinstance(objective, _FitLoss):
        values = [value for row in rows for value in row.values()]
        return _FitMeasurement(objective.mean(values, label))
    grouped: dict[str, list[_LossInput]] = {name: [] for name in objective.outputs}
    for row in rows:
        for name, value in row.items():
            grouped[name].append(value)
    scores = {
        name: _OutputScore(
            item,
            item.loss.mean(grouped[name], f"{label} for {name!r}"),
            len(grouped[name]),
        )
        for name, item in objective.outputs.items()
    }
    loss = float(sum(score.contribution for score in scores.values()))
    return _FitMeasurement(loss, MappingProxyType(scores))


def _mean_squared_error(residuals: Sequence[_Residual], label: str) -> float:
    try:
        squared = math.fsum(value * value for value in residuals)
    except OverflowError:
        squared = math.inf
    if math.isfinite(squared):
        return squared / len(residuals)
    try:
        return float(sum(Fraction(value) ** 2 for value in residuals) / len(residuals))
    except OverflowError as error:
        raise EvaluationError(f"{label} is nonfinite") from error


def _mean_huber_loss(residuals: Sequence[_Residual], delta: float, label: str) -> float:
    magnitudes: list[_Residual] = [
        value if value >= 0 else -value for value in residuals
    ]

    def term(value: float) -> float:
        if value <= delta:
            return (0.5 * value) * value
        return delta * (value - delta / 2)

    try:
        total = math.fsum(term(float(value)) for value in magnitudes)
    except OverflowError:
        total = math.inf
    if math.isfinite(total):
        return total / len(residuals)
    threshold = Fraction(delta)
    exact = []
    for raw in magnitudes:
        value = Fraction(raw)
        exact.append(
            value * value / 2
            if value <= threshold
            else threshold * (value - threshold / 2)
        )
    try:
        return float(sum(exact) / len(residuals))
    except OverflowError as error:
        raise EvaluationError(f"{label} is nonfinite") from error


def _binary_log_loss(logit: float, target: float) -> float:
    penalty = (1 - target) * logit if logit >= 0 else -target * logit
    return penalty + softplus(-abs(logit))


def _mean_binary_log_loss(inputs: Sequence[_LossInput]) -> float:
    losses = [_binary_log_loss(float(logit), target) for logit, target in inputs]
    try:
        return math.fsum(losses) / len(losses)
    except OverflowError:
        return float(sum(map(Fraction, losses)) / len(losses))
