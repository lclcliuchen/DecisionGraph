"""Strict JSON records for small CPU float64 tensors."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from decisiongraph.formats import fields
from decisiongraph.values import FormatError, number


def tensor_document(values: Mapping[str, torch.Tensor]) -> dict[str, object]:
    return {
        name: {
            "shape": list(tensor.shape),
            "values": tensor.detach().reshape(-1).tolist(),
        }
        for name, tensor in values.items()
    }


def parse_tensors(
    raw: object,
    templates: Mapping[str, torch.Tensor],
    where: str,
) -> dict[str, torch.Tensor]:
    tensors = fields(raw, where, required=set(templates))
    parsed = {}
    for name, template in templates.items():
        path = f"{where}.{name}"
        item = fields(tensors[name], path, required={"shape", "values"})
        shape = item["shape"]
        if (
            not isinstance(shape, list)
            or any(type(dim) is not int for dim in shape)
            or shape != list(template.shape)
        ):
            raise FormatError(f"{path}.shape must be {list(template.shape)}")
        values = item["values"]
        if not isinstance(values, list) or len(values) != template.numel():
            raise FormatError(f"{path}.values must have {template.numel()} entries")
        parsed[name] = torch.tensor(
            [number(value, f"{path}.values") for value in values],
            dtype=torch.float64,
            device="cpu",
        ).reshape(shape)
    return parsed
