"""Training-only KL and return checks for conservative replay updates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.formats import fields
from decisiongraph.values import FormatError, integer, number

from .actor import NeuralActor
from .batch import EnvironmentBatch

_SCHEMA = "decisiongraph.conservative-replay-settings.v2"
_VALUE_TOLERANCE = 1e-12
_DIRECTION_TOLERANCE = 1e-12
_PROJECTION_ITERATIONS = 32


@dataclass(frozen=True, slots=True)
class ConservativeReplaySettings:
    max_step_kl: float = 0.005
    max_anchor_kl: float = 0.02
    max_backtracks: int = 8

    def __post_init__(self) -> None:
        step_kl = number(self.max_step_kl, "conservative replay step KL")
        anchor_kl = number(self.max_anchor_kl, "conservative replay anchor KL")
        if not 0 < step_kl <= anchor_kl <= 1:
            raise FormatError(
                "conservative replay requires 0 < step KL <= anchor KL <= 1"
            )
        integer(self.max_backtracks, "conservative replay backtracks", 0, 16)
        object.__setattr__(self, "max_step_kl", step_kl)
        object.__setattr__(self, "max_anchor_kl", anchor_kl)

    @classmethod
    def from_dict(cls, raw: object) -> ConservativeReplaySettings:
        value = fields(
            raw,
            "conservative replay settings",
            required={
                "schema",
                "max_step_kl",
                "max_anchor_kl",
                "max_backtracks",
            },
        )
        if value["schema"] != _SCHEMA:
            raise FormatError(f"conservative replay schema must be {_SCHEMA!r}")
        return cls(
            value["max_step_kl"], value["max_anchor_kl"], value["max_backtracks"]
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "max_step_kl": self.max_step_kl,
            "max_anchor_kl": self.max_anchor_kl,
            "max_backtracks": self.max_backtracks,
        }


@dataclass(frozen=True, slots=True)
class GuardDecision:
    mode: str
    step_scale: float
    step_kl: float
    anchor_kl: float
    before: tuple[float, ...]
    after: tuple[float, ...]

    def rank(self) -> tuple[float, float]:
        gains = tuple(
            (after - before) / max(1.0, abs(before))
            for before, after in zip(self.before, self.after, strict=True)
        )
        return min(gains), math.fsum(gains)


class RejectedReplayStepError(Exception):
    """Every nonzero proposal failed the configured training guards."""


def _kl_rows(reference: torch.Tensor, proposed: torch.Tensor) -> torch.Tensor:
    probabilities = reference.exp()
    contributions = torch.where(
        probabilities > 0, probabilities * (reference - proposed), 0.0
    )
    return contributions.sum(dim=1)


def _maximum_kl(reference: torch.Tensor, proposed: torch.Tensor) -> float:
    return _kl_rows(reference, proposed).max().clamp_min(0).item()


def _flat(tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.flatten() for tensor in tensors.values()])


def _unflatten(
    flat: torch.Tensor, template: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    return {
        name: chunk.reshape_as(original)
        for (name, original), chunk in zip(
            template.items(),
            flat.split([item.numel() for item in template.values()]),
            strict=True,
        )
    }


def _directions(
    actor: NeuralActor,
    batch: EnvironmentBatch,
    anchor: torch.Tensor,
    anchor_limit: float,
) -> torch.Tensor:
    params = tuple(actor.parameters())
    with torch.enable_grad():
        logits = actor(batch.features)
        values = tuple(batch.returns_from_logits(logits).unbind())
        drift = _kl_rows(anchor, logits.log_softmax(dim=1)).max()
        if drift.item() >= 0.8 * anchor_limit:
            values = (*values, -drift)
        gradients = [
            torch.cat([
                part.flatten()
                for part in torch.autograd.grad(
                    value, params, retain_graph=index + 1 < len(values)
                )
            ])
            for index, value in enumerate(values)
        ]
    matrix = torch.stack(gradients)
    if not torch.isfinite(matrix).all().item():
        raise RejectedReplayStepError("training value gradients are not finite")
    peak = matrix.abs().amax(dim=1)
    positive = peak > 0
    scaled = matrix[positive] / peak[positive, None]
    return scaled / scaled.norm(dim=1, keepdim=True)


def _common_direction(normals: torch.Tensor) -> torch.Tensor:
    if not len(normals):
        raise RejectedReplayStepError("every training value gradient is zero")
    # The nearest point to the origin in the convex hull of the normalized
    # gradients gives a common ascent direction when the constraints permit one.
    mean = normals.mean(dim=0)
    for _ in range(_PROJECTION_ITERATIONS):
        vertex = normals[torch.argmin(normals @ mean)]
        edge = vertex - mean
        length_squared = edge.dot(edge)
        if length_squared.item() <= _DIRECTION_TOLERANCE**2:
            break
        factor = (-mean.dot(edge) / length_squared).clamp(0, 1)
        if factor.item() <= _DIRECTION_TOLERANCE:
            break
        mean = mean + factor * edge
    norm = mean.norm().item()
    if norm <= _DIRECTION_TOLERANCE:
        raise RejectedReplayStepError("no common training ascent direction was found")
    return mean / norm


def _guarded_direction(
    actor: NeuralActor,
    batch: EnvironmentBatch,
    proposed: torch.Tensor,
    anchor: torch.Tensor,
    anchor_limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    normals = _directions(actor, batch, anchor, anchor_limit)
    common = _common_direction(normals)
    alignment = normals @ common
    length = proposed.norm().item()
    if (
        not math.isfinite(length)
        or not length
        or (alignment <= _DIRECTION_TOLERANCE).any().item()
    ):
        raise RejectedReplayStepError("no finite common training correction was found")
    current = normals @ proposed
    # Keep the replay displacement and add enough common ascent to point into
    # every training constraint. Use a small interior margin before backtracking.
    amount = (0.05 * length - current / alignment).max().clamp_min(0)
    corrected = proposed + amount * common
    corrected *= length / corrected.norm().item()
    return corrected, (corrected + common * length) / 2


class ReplayGuard:
    def __init__(
        self,
        actor: NeuralActor,
        batch: EnvironmentBatch,
        anchor: torch.Tensor,
        settings: ConservativeReplaySettings,
    ):
        self.actor = actor
        self.batch = batch
        self.anchor = anchor
        self.settings = settings
        with torch.no_grad():
            logits = actor(batch.features)
            self.old = logits.log_softmax(dim=1)
            self.before = tuple(batch.returns_from_logits(logits).tolist())
        self.decision: GuardDecision | None = None

    def _check(
        self, weights: Mapping[str, torch.Tensor], mode: str, scale: float
    ) -> GuardDecision | None:
        logits = torch.func.functional_call(
            self.actor, dict(weights), (self.batch.features,)
        )
        proposed = logits.log_softmax(dim=1)
        step_kl = _maximum_kl(self.old, proposed)
        anchor_kl = _maximum_kl(self.anchor, proposed)
        if (
            not step_kl <= self.settings.max_step_kl
            or not anchor_kl <= self.settings.max_anchor_kl
        ):
            return None
        try:
            after = tuple(self.batch.returns_from_logits(logits).tolist())
        except EvaluationError:
            return None
        scale_limit = max(1.0, *(abs(value) for value in self.before))
        loss = _VALUE_TOLERANCE * scale_limit
        changes = tuple(
            next_value - previous
            for next_value, previous in zip(after, self.before, strict=True)
        )
        if min(changes) < -loss or math.fsum(changes) <= loss:
            return None
        return GuardDecision(mode, scale, step_kl, anchor_kl, self.before, after)

    def _backtrack(
        self,
        current: Mapping[str, torch.Tensor],
        proposed: Mapping[str, torch.Tensor],
        mode: str,
    ) -> tuple[Mapping[str, torch.Tensor], GuardDecision] | None:
        for reduction in range(self.settings.max_backtracks + 1):
            scale = 0.5**reduction
            weights = (
                proposed
                if not reduction
                else {
                    name: torch.lerp(value, proposed[name], scale)
                    for name, value in current.items()
                }
            )
            decision = self._check(weights, mode, scale)
            if decision is not None:
                return weights, decision
        return None

    @torch.no_grad()
    def select(
        self, proposed: Mapping[str, torch.Tensor]
    ) -> Mapping[str, torch.Tensor]:
        current = dict(self.actor.named_parameters())
        direct = self._backtrack(current, proposed, "replay")
        choices = [] if direct is None else [direct]
        origin = _flat(current)
        try:
            corrected, balanced = _guarded_direction(
                self.actor,
                self.batch,
                _flat(proposed) - origin,
                self.anchor,
                self.settings.max_anchor_kl,
            )
        except RejectedReplayStepError:
            if not choices:
                raise
        else:
            for mode, displacement in (
                ("projected", corrected),
                ("balanced", balanced),
            ):
                accepted = self._backtrack(
                    current, _unflatten(origin + displacement, current), mode
                )
                if accepted is not None:
                    choices.append(accepted)
        if not choices:
            raise RejectedReplayStepError(
                "all backtracks violated the training return or KL bounds"
            )
        selected, self.decision = max(
            choices, key=lambda candidate: candidate[1].rank()
        )
        return selected
