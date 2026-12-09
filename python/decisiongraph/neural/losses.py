"""Differentiable masked and confidence-weighted CPU losses."""

from __future__ import annotations

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.values import FormatError

_MATRIX_RANK = 2


def _dense_cpu64(value: torch.Tensor) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and value.dtype == torch.float64
        and value.layout == torch.strided
    )


def _row_confidence(rows: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    if weights is None:
        return rows.new_ones(rows.shape[0])
    if not _dense_cpu64(weights) or weights.shape != (rows.shape[0],):
        raise FormatError("loss weights must be one CPU float64 value per row")
    confidence = weights.detach()
    if not confidence.isfinite().all().item() or (confidence < 0).any().item():
        raise FormatError("loss weights must be finite and nonnegative")
    return confidence


def masked_weighted_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average squared residuals over observed entries and differentiate predictions.

    Vectors represent one row. Matrix weights are nonnegative confidence values
    for each row. A false mask or zero weight removes the coordinate from both
    numerator and denominator. Targets and weights are held constant.
    """
    if not _dense_cpu64(prediction) or not _dense_cpu64(target):
        raise FormatError("loss operands must be dense CPU float64 tensors")
    shape = prediction.shape
    if (
        target.shape != shape
        or not 1 <= prediction.ndim <= _MATRIX_RANK
        or not prediction.numel()
    ):
        raise FormatError(
            "loss operands must have the same nonempty vector or matrix shape"
        )
    prediction_rows = prediction.reshape(-1, shape[-1])
    reference = target.detach().reshape_as(prediction_rows)
    if mask is None:
        observed = torch.ones_like(prediction_rows, dtype=torch.bool)
    else:
        if (
            not isinstance(mask, torch.Tensor)
            or mask.shape != shape
            or mask.dtype != torch.bool
            or mask.device.type != "cpu"
            or mask.layout != torch.strided
        ):
            raise FormatError("loss mask must be a matching dense CPU boolean tensor")
        observed = mask.reshape_as(prediction_rows)
    confidence = _row_confidence(prediction_rows, weights)
    active = observed & (confidence > 0).unsqueeze(1)
    if not active.any().item():
        raise FormatError(
            "loss requires positive weight on at least one observed entry"
        )
    confidence = confidence.masked_fill(~active.any(dim=1), 0.0)
    mass = (confidence / confidence.amax()).unsqueeze(1) * active
    actual = prediction_rows.masked_fill(~active, 0.0)
    desired = reference.masked_fill(~active, 0.0)
    if not actual.isfinite().all().item() or not desired.isfinite().all().item():
        raise EvaluationError("observed loss values must be finite")
    scaled = (actual - desired) * (mass / mass.sum()).sqrt()
    value = scaled.square().sum()
    if not value.isfinite().item():
        raise EvaluationError("weighted squared loss is not finite")
    return value
