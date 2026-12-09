"""Portable validation history and checkpoint selection records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from decisiongraph.formats import decode, encode, fields
from decisiongraph.records import write_document
from decisiongraph.values import FormatError, integer, number

from .checkpoint import _sha256, _valid_sha256
from .imitation import _MAX_BYTES as _MAX_IMITATION_BYTES
from .imitation import ImitationCheckpoint
from .training import MAX_TRAIN_CALL_STEPS

_SCHEMA = "decisiongraph.neural-imitation-selection.v2"
_MAX_BYTES = 2 * _MAX_IMITATION_BYTES + 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ImitationSelectionSettings:
    max_steps: int
    eval_every: int
    patience: int
    min_delta: float = 0.0

    @classmethod
    def from_dict(cls, raw: object) -> ImitationSelectionSettings:
        record = fields(
            raw,
            "imitation selection settings",
            required={"max_steps", "eval_every", "patience"},
            optional={"min_delta"},
        )
        delta = number(record.get("min_delta", 0), "selection.min_delta")
        if delta < 0:
            raise FormatError("selection minimum improvement must be nonnegative")
        return cls(
            integer(
                record["max_steps"], "selection.max_steps", 1, MAX_TRAIN_CALL_STEPS
            ),
            integer(
                record["eval_every"], "selection.eval_every", 1, MAX_TRAIN_CALL_STEPS
            ),
            integer(record["patience"], "selection.patience", 1, MAX_TRAIN_CALL_STEPS),
            delta,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "max_steps": self.max_steps,
            "eval_every": self.eval_every,
            "patience": self.patience,
            "min_delta": self.min_delta,
        }

    def evaluates(self, step: int) -> bool:
        return step % self.eval_every == 0 or step == self.max_steps


@dataclass(frozen=True, slots=True)
class ValidationPoint:
    completed_steps: int
    actor_fingerprint: str
    mean_squared_error: float

    @classmethod
    def from_dict(cls, raw: object) -> ValidationPoint:
        row = fields(
            raw,
            "validation point",
            required={"completed_steps", "actor_sha256", "mean_squared_error"},
        )
        digest = row["actor_sha256"]
        if not _valid_sha256(digest):
            raise FormatError("invalid validation actor fingerprint")
        error = number(row["mean_squared_error"], "validation mean squared error")
        if error < 0:
            raise FormatError("validation mean squared error must be nonnegative")
        return cls(
            integer(row["completed_steps"], "validation step", 0, MAX_TRAIN_CALL_STEPS),
            digest,
            error,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "completed_steps": self.completed_steps,
            "actor_sha256": self.actor_fingerprint,
            "mean_squared_error": self.mean_squared_error,
        }

    def improves(
        self, best: ValidationPoint, settings: ImitationSelectionSettings
    ) -> bool:
        return best.mean_squared_error - self.mean_squared_error > settings.min_delta


def selection_state(
    points: tuple[ValidationPoint, ...], settings: ImitationSelectionSettings
) -> tuple[ValidationPoint, int]:
    best, missed = points[0], 0
    for point in points[1:]:
        if missed >= settings.patience:
            raise FormatError("validation history continues after patience expired")
        if point.improves(best, settings):
            best, missed = point, 0
        else:
            missed += 1
    return best, missed


def _validate_history(
    settings: ImitationSelectionSettings,
    current: ImitationCheckpoint,
    selected: ImitationCheckpoint,
    points: tuple[ValidationPoint, ...],
) -> None:
    latest, winner = current.neural_checkpoint, selected.neural_checkpoint
    step = latest.completed_steps
    if step > settings.max_steps:
        raise FormatError("selection checkpoint exceeds the configured step limit")
    expected = tuple(range(0, step + 1, settings.eval_every))
    if step == settings.max_steps and expected[-1] != step:
        expected = (*expected, step)
    if tuple(point.completed_steps for point in points) != expected:
        raise FormatError("validation history does not match the evaluation schedule")
    best, missed = selection_state(points, settings)
    if winner.completed_steps != best.completed_steps:
        raise FormatError("selected checkpoint step differs from validation history")
    if missed >= settings.patience and step != points[-1].completed_steps:
        raise FormatError("current checkpoint continues after patience expired")
    if (
        current.dataset_fingerprint != selected.dataset_fingerprint
        or latest.spec != winner.spec
        or latest.training_fingerprints != winner.training_fingerprints
    ):
        raise FormatError(
            "current and selected checkpoints require the same training inputs"
        )


@dataclass(frozen=True, slots=True)
class ImitationSelectionCheckpoint:
    """Current and selected optimizer states with an auditable validation history."""

    settings: ImitationSelectionSettings
    validation_fingerprint: str
    current: ImitationCheckpoint
    selected: ImitationCheckpoint
    history: tuple[ValidationPoint, ...]

    @classmethod
    def from_dict(cls, raw: object) -> ImitationSelectionCheckpoint:
        record = fields(
            raw,
            "imitation selection checkpoint",
            required={
                "schema",
                "settings",
                "validation_sha256",
                "current",
                "selected",
                "history",
                "sha256",
            },
        )
        if record["schema"] != _SCHEMA:
            raise FormatError(
                f"imitation selection checkpoint schema must be {_SCHEMA!r}"
            )
        if record["sha256"] != _sha256({
            key: value for key, value in record.items() if key != "sha256"
        }):
            raise FormatError("imitation selection checkpoint SHA-256 differs")
        validation = record["validation_sha256"]
        if not _valid_sha256(validation):
            raise FormatError("invalid imitation validation fingerprint")
        history = record["history"]
        if (
            not isinstance(history, list)
            or not 1 <= len(history) <= MAX_TRAIN_CALL_STEPS + 1
        ):
            raise FormatError(
                "imitation selection requires a bounded nonempty validation history"
            )
        current = ImitationCheckpoint.from_dict(record["current"])
        selected = ImitationCheckpoint.from_dict(record["selected"])
        settings = ImitationSelectionSettings.from_dict(record["settings"])
        points = tuple(ValidationPoint.from_dict(row) for row in history)
        _validate_history(settings, current, selected, points)
        return cls(settings, validation, current, selected, points)

    @classmethod
    def load(cls, path: str | Path) -> ImitationSelectionCheckpoint:
        with Path(path).open("rb") as handle:
            payload = handle.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise FormatError("imitation selection checkpoint exceeds the size limit")
        return cls.from_dict(decode(payload))

    def to_dict(self) -> dict[str, object]:
        body = {
            "schema": _SCHEMA,
            "settings": self.settings.to_dict(),
            "validation_sha256": self.validation_fingerprint,
            "current": self.current.to_dict(),
            "selected": self.selected.to_dict(),
            "history": [point.to_dict() for point in self.history],
        }
        return {**body, "sha256": _sha256(body)}

    def save(self, path: str | Path) -> None:
        record = self.to_dict()
        if len(encode(record)) + 1 > _MAX_BYTES:
            raise FormatError("imitation selection checkpoint exceeds the size limit")
        write_document(path, record)
