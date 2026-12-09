"""Adaptive replay proposals with exact integer-mass sampling."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from enum import StrEnum
from itertools import accumulate, groupby
from typing import TYPE_CHECKING

from decisiongraph.formats import fields
from decisiongraph.values import FormatError, integer, number

from .checkpoint import _sha256
from .replay_training import _log_surprise

if TYPE_CHECKING:
    from random import Random

_SCHEMA = "decisiongraph.adaptive-replay-settings.v2"
_SAMPLE_SCHEMA = "decisiongraph.adaptive-replay-plan.v2"
_TICKS = 1 << 48
_MAX_PRIORITY_TERMS = 1_000_000
_MIN_UNIFORM_MASS = 0.01


class PriorityMode(StrEnum):
    MAGNITUDE = "magnitude"
    RANK = "rank"


@dataclass(frozen=True, slots=True)
class AdaptiveReplaySettings:
    priority: PriorityMode = PriorityMode.MAGNITUDE
    alpha: float = 0.6
    uniform_mass: float = 0.1
    max_priority_terms: int = 262_144

    def __post_init__(self) -> None:
        try:
            priority = PriorityMode(self.priority)
        except ValueError as error:
            raise FormatError(
                "adaptive replay priority must be magnitude or rank"
            ) from error
        alpha = number(self.alpha, "adaptive replay alpha")
        uniform = number(self.uniform_mass, "adaptive replay uniform mass")
        if not 0 <= alpha <= 1:
            raise FormatError("adaptive replay alpha must be between 0 and 1")
        if not _MIN_UNIFORM_MASS <= uniform <= 1:
            raise FormatError(
                f"adaptive replay uniform mass must be between {_MIN_UNIFORM_MASS} and 1"
            )
        integer(
            self.max_priority_terms,
            "adaptive replay priority term limit",
            1,
            _MAX_PRIORITY_TERMS,
        )
        object.__setattr__(self, "priority", priority)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "uniform_mass", uniform)

    @classmethod
    def from_dict(cls, raw: object) -> AdaptiveReplaySettings:
        value = fields(
            raw,
            "adaptive replay settings",
            required={
                "schema",
                "priority",
                "alpha",
                "uniform_mass",
                "max_priority_terms",
            },
        )
        if value["schema"] != _SCHEMA:
            raise FormatError(f"adaptive replay settings schema must be {_SCHEMA!r}")
        return cls(
            value["priority"],
            value["alpha"],
            value["uniform_mass"],
            value["max_priority_terms"],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "priority": self.priority.value,
            "alpha": self.alpha,
            "uniform_mass": self.uniform_mass,
            "max_priority_terms": self.max_priority_terms,
        }

    @property
    def fingerprint(self) -> str:
        return _sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class ReplayCandidate:
    index: int
    episode_id: str
    seed: int
    logged_return: float


def _rank_priorities(surprises: tuple[float, ...]) -> tuple[float, ...]:
    ranked = sorted(range(len(surprises)), key=lambda index: -surprises[index])
    scores = [0.0] * len(surprises)
    start = 1
    for _, tied in groupby(ranked, key=surprises.__getitem__):
        indices = tuple(tied)
        # Equal errors receive the mean rank of their tie group.
        score = -math.log(start + (len(indices) - 1) / 2)
        for index in indices:
            scores[index] = score
        start += len(indices)
    return tuple(scores)


@dataclass(frozen=True, slots=True)
class ReplayProposal:
    environment_fingerprint: str
    target_expected_return: float
    candidates: tuple[ReplayCandidate, ...]
    masses: tuple[int, ...]
    cumulative: tuple[int, ...]

    @classmethod
    def build(
        cls,
        fingerprint: str,
        expected: float,
        candidates: tuple[ReplayCandidate, ...],
        settings: AdaptiveReplaySettings,
    ) -> ReplayProposal:
        surprises = tuple(
            _log_surprise(item.logged_return, expected) for item in candidates
        )
        scores = (
            _rank_priorities(surprises)
            if settings.priority is PriorityMode.RANK
            else surprises
        )
        peak = max(scores)
        values = tuple(math.exp(settings.alpha * (score - peak)) for score in scores)
        total = math.fsum(values)
        uniform = settings.uniform_mass / len(candidates)
        masses = tuple(
            max(
                1,
                round(_TICKS * (uniform + (1 - settings.uniform_mass) * value / total)),
            )
            for value in values
        )
        return cls(fingerprint, expected, candidates, masses, tuple(accumulate(masses)))

    @property
    def total_mass(self) -> int:
        return self.cumulative[-1]

    def draw(self, rng: Random, denominator: int) -> ReplayDraw:
        item = bisect_right(self.cumulative, rng.randrange(self.total_mass))
        candidate = self.candidates[item]
        mass = self.masses[item]
        return ReplayDraw(
            candidate.index,
            self.environment_fingerprint,
            mass / self.total_mass,
            self.total_mass / (denominator * len(self.candidates) * mass),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "environment_sha256": self.environment_fingerprint,
            "target_expected_return": self.target_expected_return,
            "total_mass": self.total_mass,
            "candidates": [
                {
                    "index": candidate.index,
                    "episode_id": candidate.episode_id,
                    "seed": candidate.seed,
                    "logged_return": candidate.logged_return,
                    "mass": mass,
                    "conditional_probability": mass / self.total_mass,
                }
                for candidate, mass in zip(self.candidates, self.masses, strict=True)
            ],
        }


@dataclass(frozen=True, slots=True)
class ReplayDraw:
    index: int
    environment_fingerprint: str
    conditional_probability: float | None
    objective_weight: float

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "environment_sha256": self.environment_fingerprint,
            "conditional_probability": self.conditional_probability,
            "objective_weight": self.objective_weight,
        }


class SamplingMode(StrEnum):
    CENSUS = "census"
    STRATIFIED = "stratified"
    HIERARCHICAL = "hierarchical"


@dataclass(frozen=True, slots=True)
class ReplaySamplingPlan:
    step: int
    actor_fingerprint: str
    buffer_fingerprint: str
    sampler_fingerprint: str
    mode: SamplingMode
    proposals: tuple[ReplayProposal, ...]
    draws: tuple[ReplayDraw, ...]

    def summary(self) -> dict[str, object]:
        observed = {item.environment_fingerprint for item in self.draws}
        return {
            "completed_steps": self.step,
            "actor_sha256": self.actor_fingerprint,
            "buffer_sha256": self.buffer_fingerprint,
            "sampler_sha256": self.sampler_fingerprint,
            "mode": self.mode.value,
            "environments": len(self.proposals),
            "sampled_environments": len(observed),
            "draws": len(self.draws),
            "maximum_objective_weight": max(
                item.objective_weight for item in self.draws
            ),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SAMPLE_SCHEMA,
            "summary": self.summary(),
            "proposals": [item.to_dict() for item in self.proposals],
            "draws": [item.to_dict() for item in self.draws],
        }


def select_draws(
    proposals: tuple[ReplayProposal, ...],
    batch_size: int,
    step: int,
    rng: Random,
) -> tuple[SamplingMode, tuple[ReplayDraw, ...]]:
    count = len(proposals)
    if batch_size >= sum(len(group.candidates) for group in proposals):
        return SamplingMode.CENSUS, tuple(
            ReplayDraw(
                item.index,
                group.environment_fingerprint,
                None,
                1 / (count * len(group.candidates)),
            )
            for group in proposals
            for item in group.candidates
        )
    if batch_size < count:
        return SamplingMode.HIERARCHICAL, tuple(
            proposals[rng.randrange(count)].draw(rng, batch_size)
            for _ in range(batch_size)
        )
    base, extra = divmod(batch_size, count)
    samples: list[ReplayDraw] = []
    for index, group in enumerate(proposals):
        slots = base + ((index - step) % count < extra)
        samples.extend(group.draw(rng, count * slots) for _ in range(slots))
    return SamplingMode.STRATIFIED, tuple(samples)
