"""Checkpointed imitation of confidence-weighted categorical action labels."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import decode, document_hash, encode, fields
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.records import write_document
from decisiongraph.values import FormatError, integer

from .actor import NeuralActor
from .checkpoint import MAX_CHECKPOINT_STEPS, NeuralCheckpoint, _valid_sha256
from .imitation_data import DemonstrationBatch, ImitationDataset
from .losses import masked_weighted_mse
from .specification import TrainerSpec
from .tensor_records import tensor_document
from .training import MAX_TRAIN_CALL_STEPS, PolicyTrainer

_SCHEMA = "decisiongraph.neural-imitation-checkpoint.v2"
_MAX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ImitationCheckpoint:
    dataset_fingerprint: str
    neural_checkpoint: NeuralCheckpoint

    @classmethod
    def from_dict(cls, raw: object) -> ImitationCheckpoint:
        record = fields(
            raw,
            "imitation checkpoint",
            required={
                "schema",
                "dataset_sha256",
                "checkpoint",
                "sha256",
            },
        )
        if record["schema"] != _SCHEMA:
            raise FormatError(f"imitation checkpoint schema must be {_SCHEMA!r}")
        dataset = record["dataset_sha256"]
        if not _valid_sha256(dataset):
            raise FormatError("invalid imitation dataset fingerprint")
        body = {key: value for key, value in record.items() if key != "sha256"}
        try:
            expected = document_hash(body)
        except (RecursionError, TypeError, ValueError) as error:
            raise FormatError(
                "imitation checkpoint requires finite JSON data"
            ) from error
        if record["sha256"] != expected:
            raise FormatError("imitation checkpoint SHA-256 differs")
        return cls(dataset, NeuralCheckpoint.from_dict(record["checkpoint"]))

    @classmethod
    def load(cls, path: str | Path) -> ImitationCheckpoint:
        with Path(path).open("rb") as handle:
            payload = handle.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise FormatError("imitation checkpoint exceeds the size limit")
        return cls.from_dict(decode(payload))

    def to_dict(self) -> dict[str, object]:
        body = {
            "schema": _SCHEMA,
            "dataset_sha256": self.dataset_fingerprint,
            "checkpoint": self.neural_checkpoint.to_dict(),
        }
        return {**body, "sha256": document_hash(body)}

    def save(self, path: str | Path) -> None:
        record = self.to_dict()
        if len(encode(record)) + 1 > _MAX_BYTES:
            raise FormatError("imitation checkpoint exceeds the size limit")
        write_document(path, record)

    def actor(self) -> NeuralActor:
        return self.neural_checkpoint.actor()


@dataclass(frozen=True, slots=True)
class ImitationEvaluation:
    dataset_fingerprint: str
    actor_fingerprint: str
    mean_squared_error: float
    top_action_agreement: float
    example_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "decisiongraph.neural-imitation-evaluation.v2",
            "dataset_sha256": self.dataset_fingerprint,
            "actor_sha256": self.actor_fingerprint,
            "mean_squared_error": self.mean_squared_error,
            "top_action_agreement": self.top_action_agreement,
            "examples": self.example_count,
        }


def _loss(probabilities: torch.Tensor, batch: DemonstrationBatch) -> torch.Tensor:
    return masked_weighted_mse(
        probabilities, batch.targets, mask=batch.masks, weights=batch.weights
    )


def _evaluate(
    actor: NeuralActor, batch: DemonstrationBatch, dataset: str
) -> ImitationEvaluation:
    with torch.no_grad():
        probabilities = batch.probabilities(actor)
        error = _loss(probabilities, batch).item()
        chosen = probabilities.argmax(dim=1) == batch.targets.argmax(dim=1)
        confidence = batch.weights / batch.weights.amax()
        agreement = (chosen * confidence).sum().item() / confidence.sum().item()
    return ImitationEvaluation(
        dataset, actor.fingerprint, float(error), float(agreement), len(batch.ids)
    )


class ImitationTrainer:
    """Learn masked teacher distributions using deterministic CPU minibatches."""

    def __init__(
        self,
        spec: TrainerSpec,
        environments: Sequence[PolicyEnvironment],
        dataset: ImitationDataset,
        *,
        checkpoint: ImitationCheckpoint | None = None,
    ) -> None:
        self.spec = TrainerSpec.from_dict(spec.to_dict())
        if self.spec.entropy_weight:
            raise FormatError("imitation requires zero entropy weight")
        training = ImitationDataset.from_dict(dataset.to_dict())
        self.dataset_fingerprint = training.fingerprint
        if (
            checkpoint is not None
            and checkpoint.dataset_fingerprint != self.dataset_fingerprint
        ):
            raise FormatError("checkpoint imitation dataset fingerprint differs")
        self._data = DemonstrationBatch.compile(self.spec.actor, training, environments)
        self._eligible = tuple(
            index
            for index, case in enumerate(training.cases)
            if case.weight > 0 and len(case.target) > 1
        )
        if not self._eligible:
            raise FormatError(
                "imitation requires positive weight on a choice among multiple actions"
            )
        self._training_inputs = frozenset(map(tuple, self._data.states.tolist()))
        inner = checkpoint.neural_checkpoint if checkpoint is not None else None
        self._trainer = PolicyTrainer(self.spec, environments, checkpoint=inner)

    @property
    def actor(self) -> NeuralActor:
        return self._trainer.actor

    @property
    def completed_steps(self) -> int:
        return self._trainer.completed_steps

    def checkpoint(self) -> ImitationCheckpoint:
        return ImitationCheckpoint(self.dataset_fingerprint, self._trainer.checkpoint())

    def evaluate(self) -> ImitationEvaluation:
        return _evaluate(self.actor, self._data, self.dataset_fingerprint)

    def evaluate_holdout(
        self, dataset: ImitationDataset, environments: Sequence[PolicyEnvironment]
    ) -> ImitationEvaluation:
        holdout, batch = self._compile_holdout(dataset, environments)
        return _evaluate(self.actor, batch, holdout.fingerprint)

    def _compile_holdout(
        self, dataset: ImitationDataset, environments: Sequence[PolicyEnvironment]
    ) -> tuple[ImitationDataset, DemonstrationBatch]:
        holdout = ImitationDataset.from_dict(dataset.to_dict())
        batch = DemonstrationBatch.compile(self.spec.actor, holdout, environments)
        if not self._training_inputs.isdisjoint(map(tuple, batch.states.tolist())):
            raise FormatError(
                "holdout and training demonstrations share encoded actor inputs"
            )
        return holdout, batch

    def _minibatch(self) -> DemonstrationBatch:
        size = self.spec.batch_size
        if size >= len(self._eligible):
            return self._data.take(self._eligible)
        steps_per_epoch = math.ceil(len(self._eligible) / size)
        epoch, slot = divmod(self.completed_steps, steps_per_epoch)

        def key(index: int) -> bytes:
            case = self._data.ids[index]
            return hashlib.sha256(
                f"{self.spec.seed}:{epoch}:{case}".encode("ascii")
            ).digest()

        order = sorted(self._eligible, key=key)
        return self._data.take(order[slot * size : (slot + 1) * size])

    def gradient_report(self) -> dict[str, object]:
        """Seal the gradient of the next minibatch loss before clipping or Adam."""
        batch = self._minibatch()
        parameters = dict(self.actor.named_parameters())
        with torch.enable_grad():
            loss = _loss(batch.probabilities(self.actor), batch)
            gradients = torch.autograd.grad(loss, tuple(parameters.values()))
        if any(not gradient.isfinite().all().item() for gradient in gradients):
            raise EvaluationError("imitation gradients are not finite")
        body = {
            "schema": "decisiongraph.neural-imitation-gradient.v2",
            "dataset_sha256": self.dataset_fingerprint,
            "trainer_sha256": document_hash(self.spec.to_dict()),
            "actor_sha256": self.actor.fingerprint,
            "completed_steps": self.completed_steps,
            "case_ids": list(batch.ids),
            "loss": loss.item(),
            "gradients": tensor_document(dict(zip(parameters, gradients, strict=True))),
        }
        return {**body, "sha256": document_hash(body)}

    def verify_gradient_report(self, raw: object) -> None:
        """Recompute the report from the current actor, dataset and step."""
        try:
            supplied = encode(raw)
        except (RecursionError, TypeError, ValueError) as error:
            raise FormatError(
                "imitation gradient report must be finite JSON data"
            ) from error
        if supplied != encode(self.gradient_report()):
            raise ReplayMismatchError(
                "imitation gradient report does not match the current training step"
            )

    def step(self) -> float:
        """Apply an Adam descent update and return the pre-update loss."""
        batch = self._minibatch()
        return -self._trainer._train_step(
            lambda: -_loss(batch.probabilities(self.actor), batch)
        )

    def fit(self, steps: int) -> tuple[float, ...]:
        maximum = min(MAX_TRAIN_CALL_STEPS, MAX_CHECKPOINT_STEPS - self.completed_steps)
        return tuple(
            self.step()
            for _ in range(integer(steps, "imitation training steps", 1, maximum))
        )
