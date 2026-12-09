"""Validation-selected imitation training with reproducible resume and evaluation."""

from __future__ import annotations

from collections.abc import Sequence

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.values import FormatError, integer

from .actor import NeuralActor
from .imitation import (
    ImitationCheckpoint,
    ImitationEvaluation,
    ImitationTrainer,
    _evaluate,
)
from .imitation_data import ImitationDataset
from .imitation_selection_records import (
    ImitationSelectionCheckpoint,
    ImitationSelectionSettings,
    ValidationPoint,
    selection_state,
)
from .specification import TrainerSpec
from .training import MAX_TRAIN_CALL_STEPS


class ValidatedImitationTrainer:
    """Select CPU actors using a validation split separate from optimizer inputs."""

    def __init__(
        self,
        spec: TrainerSpec,
        training: ImitationDataset,
        training_environments: Sequence[PolicyEnvironment],
        validation: ImitationDataset,
        validation_environments: Sequence[PolicyEnvironment],
        settings: ImitationSelectionSettings,
        *,
        checkpoint: ImitationSelectionCheckpoint | None = None,
    ) -> None:
        self.settings = ImitationSelectionSettings.from_dict(settings.to_dict())
        self._training = ImitationDataset.from_dict(training.to_dict())
        self._training_environments = tuple(training_environments)
        self._validation_environments = tuple(validation_environments)
        saved = (
            ImitationSelectionCheckpoint.from_dict(checkpoint.to_dict())
            if checkpoint
            else None
        )
        inner = saved.current if saved is not None else None
        self._trainer = ImitationTrainer(
            spec, self._training_environments, self._training, checkpoint=inner
        )
        self._validation, self._batch = self._trainer._compile_holdout(
            validation, self._validation_environments
        )
        if not any(
            case.weight > 0 and len(case.target) > 1 for case in self._validation.cases
        ):
            raise FormatError(
                "validation requires positive weight on a choice among multiple actions"
            )
        self.validation_fingerprint = self._validation.fingerprint
        self._validation_inputs = frozenset(map(tuple, self._batch.states.tolist()))
        if saved is None:
            self._best = self._score(self._trainer.actor, 0)
            self._selected = self._trainer.checkpoint()
            self._history = [self._best]
            self._missed = 0
        else:
            self._restore(saved)

    def _score(self, actor: NeuralActor, step: int) -> ValidationPoint:
        result = _evaluate(actor, self._batch, self.validation_fingerprint)
        return ValidationPoint(
            step, result.actor_fingerprint, result.mean_squared_error
        )

    def _restore(self, saved: ImitationSelectionCheckpoint) -> None:
        if saved.settings != self.settings:
            raise FormatError("checkpoint imitation selection settings differ")
        if saved.validation_fingerprint != self.validation_fingerprint:
            raise FormatError("checkpoint imitation validation fingerprint differs")
        best, missed = selection_state(saved.history, self.settings)
        if self._score(saved.selected.actor(), best.completed_steps) != best:
            raise ReplayMismatchError(
                "selected checkpoint does not match its validation point"
            )
        last = saved.history[-1]
        if (
            last.completed_steps == self.completed_steps
            and self._score(self._trainer.actor, self.completed_steps) != last
        ):
            raise ReplayMismatchError(
                "current checkpoint does not match its validation point"
            )
        self._best, self._missed = best, missed
        self._selected = saved.selected
        self._history = list(saved.history)

    @property
    def completed_steps(self) -> int:
        return self._trainer.completed_steps

    @property
    def stop_reason(self) -> str | None:
        if self.completed_steps >= self.settings.max_steps:
            return "step_limit"
        if self._missed >= self.settings.patience:
            return "patience"
        return None

    @property
    def validation_history(self) -> tuple[ValidationPoint, ...]:
        return tuple(self._history)

    @property
    def selected_checkpoint(self) -> ImitationCheckpoint:
        return self._selected

    def checkpoint(self) -> ImitationSelectionCheckpoint:
        return ImitationSelectionCheckpoint(
            self.settings,
            self.validation_fingerprint,
            self._trainer.checkpoint(),
            self._selected,
            self.validation_history,
        )

    def _step(self) -> float:
        if not self.settings.evaluates(self.completed_steps + 1):
            return self._trainer.step()
        previous = self._trainer.checkpoint()
        loss = self._trainer.step()
        try:
            point = self._score(self._trainer.actor, self.completed_steps)
            selected = (
                self._trainer.checkpoint()
                if point.improves(self._best, self.settings)
                else None
            )
        except Exception:
            self._trainer = ImitationTrainer(
                self._trainer.spec,
                self._training_environments,
                self._training,
                checkpoint=previous,
            )
            raise
        if selected is None:
            self._missed += 1
        else:
            self._selected, self._best, self._missed = selected, point, 0
        self._history.append(point)
        return loss

    def fit(self, steps: int | None = None) -> tuple[float, ...]:
        """Continue from the current checkpoint up to the budget or validation stop."""
        remaining = self.settings.max_steps - self.completed_steps
        budget = (
            remaining
            if steps is None
            else min(
                remaining,
                integer(steps, "selection training steps", 1, MAX_TRAIN_CALL_STEPS),
            )
        )
        losses = []
        for _ in range(budget):
            if self.stop_reason is not None:
                break
            losses.append(self._step())
        return tuple(losses)

    def evaluate_selected(
        self,
        holdout: ImitationDataset,
        environments: Sequence[PolicyEnvironment],
    ) -> ImitationEvaluation:
        """Evaluate the selected actor on a third split without updating selection."""
        dataset, batch = self._trainer._compile_holdout(holdout, environments)
        if not self._validation_inputs.isdisjoint(map(tuple, batch.states.tolist())):
            raise FormatError(
                "holdout and validation demonstrations share encoded actor inputs"
            )
        return _evaluate(self._selected.actor(), batch, dataset.fingerprint)

    def verify_checkpoint(self, checkpoint: ImitationSelectionCheckpoint) -> None:
        """Replay from the configured seed and compare all states and validation points."""
        saved = ImitationSelectionCheckpoint.from_dict(checkpoint.to_dict())
        if (
            saved.settings != self.settings
            or saved.validation_fingerprint != self.validation_fingerprint
        ):
            raise ReplayMismatchError(
                "imitation selection checkpoint uses a different validation configuration"
            )
        replay = ValidatedImitationTrainer(
            self._trainer.spec,
            self._training,
            self._training_environments,
            self._validation,
            self._validation_environments,
            self.settings,
        )
        steps = saved.current.neural_checkpoint.completed_steps
        if steps:
            replay.fit(steps)
        if encode(replay.checkpoint().to_dict()) != encode(saved.to_dict()):
            raise ReplayMismatchError(
                "imitation selection checkpoint differs from deterministic replay"
            )
