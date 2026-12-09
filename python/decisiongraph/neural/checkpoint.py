"""Atomic, content-verified neural policy checkpoints without code loading."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch

from decisiongraph.formats import decode, encode, fields
from decisiongraph.records import write_traces
from decisiongraph.values import FormatError, integer

from .actor import NeuralActor
from .specification import MAX_ENVIRONMENTS, TrainerSpec
from .tensor_records import parse_tensors, tensor_document

_SCHEMA = "decisiongraph.neural-checkpoint.v2"
_MAX_BYTES = 16 * 1024 * 1024
_DIGEST = re.compile(r"[0-9a-f]{64}")
MAX_CHECKPOINT_STEPS = 1_000_000


def _sha256(document: object) -> str:
    try:
        return hashlib.sha256(encode(document).encode("ascii")).hexdigest()
    except (TypeError, ValueError, RecursionError) as error:
        raise FormatError("checkpoint values must be finite JSON data") from error


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class NeuralCheckpoint:
    """A frozen model snapshot and the state required to continue training."""

    spec: TrainerSpec
    training_fingerprints: tuple[str, ...]
    completed_steps: int
    _weights: Mapping[str, torch.Tensor]
    _first: Mapping[str, torch.Tensor]
    _second: Mapping[str, torch.Tensor]

    @classmethod
    def capture(
        cls,
        spec: TrainerSpec,
        training_fingerprints: tuple[str, ...],
        completed_steps: int,
        actor: NeuralActor,
        first: Mapping[str, torch.Tensor],
        second: Mapping[str, torch.Tensor],
    ) -> NeuralCheckpoint:
        return cls(
            spec,
            training_fingerprints,
            completed_steps,
            MappingProxyType({
                name: weight.detach().clone()
                for name, weight in actor.named_parameters()
            }),
            MappingProxyType({
                name: tensor.detach().clone() for name, tensor in first.items()
            }),
            MappingProxyType({
                name: tensor.detach().clone() for name, tensor in second.items()
            }),
        )

    @classmethod
    def from_dict(cls, raw: object) -> NeuralCheckpoint:
        record = fields(
            raw,
            "checkpoint",
            required={
                "schema",
                "trainer",
                "training_sha256",
                "completed_steps",
                "weights",
                "adam_first",
                "adam_second",
                "sha256",
            },
        )
        if record["schema"] != _SCHEMA:
            raise FormatError(f"checkpoint schema must be {_SCHEMA!r}")
        digest = record["sha256"]
        if not _valid_sha256(digest) or digest != _sha256({
            key: value for key, value in record.items() if key != "sha256"
        }):
            raise FormatError("checkpoint SHA-256 does not match its contents")
        fingerprints = record["training_sha256"]
        if (
            not isinstance(fingerprints, list)
            or not 1 <= len(fingerprints) <= MAX_ENVIRONMENTS
            or not all(_valid_sha256(value) for value in fingerprints)
            or fingerprints != sorted(set(fingerprints))
        ):
            raise FormatError(
                "checkpoint requires sorted unique training environment fingerprints"
            )
        spec = TrainerSpec.from_dict(record["trainer"])
        steps = integer(
            record["completed_steps"], "completed steps", 0, MAX_CHECKPOINT_STEPS
        )
        templates = dict(NeuralActor(spec.actor, seed=spec.seed).named_parameters())
        weights = parse_tensors(record["weights"], templates, "weights")
        first = parse_tensors(record["adam_first"], templates, "adam_first")
        second = parse_tensors(record["adam_second"], templates, "adam_second")
        if any((moment < 0).any().item() for moment in second.values()):
            raise FormatError("Adam second moments must be nonnegative")
        return cls(
            spec,
            tuple(fingerprints),
            steps,
            MappingProxyType(weights),
            MappingProxyType(first),
            MappingProxyType(second),
        )

    @classmethod
    def load(cls, path: str | Path) -> NeuralCheckpoint:
        with Path(path).open("rb") as handle:
            payload = handle.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise FormatError(f"{path}: neural checkpoint exceeds {_MAX_BYTES:,} bytes")
        try:
            return cls.from_dict(decode(payload))
        except FormatError as error:
            raise FormatError(f"{path}: {error}") from error

    def to_dict(self) -> dict[str, object]:
        document = {
            "schema": _SCHEMA,
            "trainer": self.spec.to_dict(),
            "training_sha256": list(self.training_fingerprints),
            "completed_steps": self.completed_steps,
            "weights": tensor_document(self._weights),
            "adam_first": tensor_document(self._first),
            "adam_second": tensor_document(self._second),
        }
        return {**document, "sha256": _sha256(document)}

    def save(self, path: str | Path) -> None:
        write_traces(path, (self,))

    def actor(self) -> NeuralActor:
        """Restore only the actor, without requiring any training environment files."""
        actor = NeuralActor(self.spec.actor, seed=self.spec.seed)
        with torch.no_grad():
            for name, weight in actor.named_parameters():
                weight.copy_(self._weights[name])
        return actor

    def moments(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        return (
            {name: value.clone() for name, value in self._first.items()},
            {name: value.clone() for name, value in self._second.items()},
        )
