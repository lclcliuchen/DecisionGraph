"""Binary64 evaluation and scaled partials for numeric graph operations."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable

from .values import FormatError, Value

Pullback = Callable[[tuple[Value, ...], Value, int, float], float]


def _float(value: Value) -> float:
    assert isinstance(value, float)
    return value


def add_pullback(
    _values: tuple[Value, ...], _result: Value, _index: int, scale: float
) -> float:
    return scale


def subtract_pullback(
    _values: tuple[Value, ...], _result: Value, index: int, scale: float
) -> float:
    return scale if index == 0 else -scale


def multiply_pullback(
    values: tuple[Value, ...], _result: Value, index: int, scale: float
) -> float:
    return scale * _float(values[1 - index])


def divide_pullback(
    values: tuple[Value, ...], result: Value, index: int, scale: float
) -> float:
    denominator = _float(values[1])
    if index == 0:
        return scale / denominator
    quotient = _float(result)
    # Reuse x/y rather than forming y*y, which can underflow even when
    # both derivatives are representable.
    return -(scale / denominator) * quotient if quotient else 0.0


def _unary(pullback: Callable[[float, float, float], float]) -> Pullback:
    def scaled(
        values: tuple[Value, ...], result: Value, _index: int, scale: float
    ) -> float:
        return pullback(_float(values[0]), _float(result), scale)

    setattr(scaled, "scalar", pullback)
    return scaled


def _scaled_exp(exponent: float, factor: float, scale: float) -> float:
    if factor >= sys.float_info.min or not scale:
        return scale * factor
    # A subnormal or zero exp result can still yield a normal weighted
    # partial. Apply the scale before taking the exponential in that tail.
    return math.copysign(math.exp(math.log(abs(scale)) + exponent), scale)


def _exp_pullback(value: float, result: float, scale: float) -> float:
    return _scaled_exp(value, result, scale)


def log(value: float) -> float:
    if value <= 0:
        raise FormatError("log requires a positive input")
    return math.log(value)


def _log_pullback(value: float, _result: float, scale: float) -> float:
    return scale / value


def sigmoid(value: float) -> float:
    factor = math.exp(-abs(value))
    return (1.0 if value >= 0 else factor) / (1.0 + factor)


def _sigmoid_pullback(value: float, _result: float, scale: float) -> float:
    exponent = -abs(value)
    factor = math.exp(exponent)
    return _scaled_exp(exponent, factor, scale) / (1.0 + factor) ** 2


def softplus(value: float) -> float:
    return max(0.0, value) + math.log1p(math.exp(-abs(value)))


def _softplus_pullback(value: float, _result: float, scale: float) -> float:
    exponent = -abs(value)
    factor = math.exp(exponent)
    weighted = scale if value >= 0 else _scaled_exp(exponent, factor, scale)
    return weighted / (1.0 + factor)


def _tanh_pullback(value: float, _result: float, scale: float) -> float:
    exponent = -2.0 * abs(value)
    factor = math.exp(exponent)
    if factor >= sys.float_info.min:
        slope = min(1.0, 4.0 * factor / (1.0 + factor) ** 2)
        return scale * slope
    return 4.0 * _scaled_exp(exponent, factor, scale) / (1.0 + factor) ** 2


def sqrt(value: float) -> float:
    if value < 0:
        raise FormatError("sqrt requires a nonnegative input")
    return math.sqrt(value)


def _sqrt_pullback(_value: float, result: float, scale: float) -> float:
    if result == 0:
        raise FormatError("sqrt derivative is undefined at zero")
    return scale / (2.0 * result)


exp_pullback = _unary(_exp_pullback)
log_pullback = _unary(_log_pullback)
sigmoid_pullback = _unary(_sigmoid_pullback)
softplus_pullback = _unary(_softplus_pullback)
tanh_pullback = _unary(_tanh_pullback)
sqrt_pullback = _unary(_sqrt_pullback)
