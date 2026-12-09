"""Bounded environment, action-mask, and sampler bindings for neural training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import torch

from decisiongraph.formats import document_hash, fields
from decisiongraph.policy import PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_batch import (
    _MAX_ENVIRONMENTS,
    _MAX_STEPS,
    _assets,
    _distinct_environments,
)
from decisiongraph.policy_batch_checkpoint import MAX_BATCH_EPISODES
from decisiongraph.values import FormatError, identifier, integer, number

from .actor import NeuralActor, _masked_action_logits
from .batch import EnvironmentBatch
from .specification import ActorSpec, TrainerSpec

_SCHEMA = "decisiongraph.neural-on-policy.v2"
_MAX_FEATURE_CELLS = 4_000_000
_MAX_BASELINE_TERMS = 2_000_000
_MAX_REUSE_DECISIONS = 1_000_000


@dataclass(frozen=True, slots=True)
class NeuralRolloutDomain:
    """A local environment with optional per-state action availability."""

    environment: PolicyEnvironment
    masks: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        known_actions = set(self.environment.actions)
        seen = set()
        validated = []
        for state, values in self.masks:
            state = identifier(state, "action mask state")
            if state not in self.environment.states:
                raise FormatError(f"unknown action mask state {state!r}")
            if state in seen:
                raise FormatError(f"duplicate action mask state {state!r}")
            seen.add(state)
            if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= len(
                known_actions
            ):
                raise FormatError(
                    f"action mask for {state!r} requires a nonempty bounded action list"
                )
            actions = tuple(identifier(value, "available action") for value in values)
            if len(set(actions)) != len(actions) or not known_actions.issuperset(
                actions
            ):
                raise FormatError(
                    f"action mask for {state!r} has duplicate or unknown actions"
                )
            validated.append((state, actions))
        object.__setattr__(self, "masks", tuple(validated))

    @classmethod
    def from_dict(cls, raw: object) -> NeuralRolloutDomain:
        record = fields(
            raw,
            "neural rollout domain",
            required={"environment"},
            optional={"available_actions"},
        )
        environment = PolicyEnvironment.from_dict(record["environment"])
        masks = record.get("available_actions", {})
        if not isinstance(masks, dict):
            raise FormatError(
                "available_actions must map states to nonempty action lists"
            )
        explicit = []
        for state, values in masks.items():
            if not isinstance(values, list):
                raise FormatError(
                    f"action mask for {state!r} requires a nonempty bounded action list"
                )
            explicit.append((state, tuple(values)))
        parsed = cls(environment, tuple(explicit))
        restricted = (
            (state, tuple(sorted(actions)))
            for state, actions in parsed.masks
            if len(actions) < len(environment.actions)
        )
        return cls(environment, tuple(sorted(restricted)))

    @property
    def fingerprint(self) -> str:
        return document_hash({
            "environment_sha256": self.environment.fingerprint,
            "masks": dict(self.masks),
        })

    def bind(self, actor: NeuralActor) -> PolicyDistribution:
        return PreparedDomain.compile(self, actor.spec).distribution(actor)


@dataclass(frozen=True, slots=True)
class PreparedDomain:
    domain: NeuralRolloutDomain
    batch: EnvironmentBatch
    available: torch.Tensor | None

    @classmethod
    def compile(cls, domain: NeuralRolloutDomain, spec: ActorSpec) -> PreparedDomain:
        batch = EnvironmentBatch.compile(spec, (domain.environment,))
        allowed = dict(domain.masks)
        mask = None
        if allowed:
            mask = torch.tensor(
                [
                    [
                        action in allowed.get(state, spec.actions)
                        for action in spec.actions
                    ]
                    for state in domain.environment.states
                ],
                dtype=torch.bool,
                device="cpu",
            )
        return cls(domain, batch, mask)

    def logits(self, actor: NeuralActor) -> torch.Tensor:
        return _masked_action_logits(actor(self.batch.features), self.available)

    def distribution(self, actor: NeuralActor) -> PolicyDistribution:
        environment = self.domain.environment
        with torch.no_grad():
            probabilities = self.logits(actor).softmax(dim=-1).tolist()
        columns = {name: index for index, name in enumerate(actor.spec.actions)}
        table = {
            state: MappingProxyType({
                name: row[columns[name]] for name in environment.actions
            })
            for state, row in zip(environment.states, probabilities, strict=True)
        }
        identity = actor.fingerprint
        if self.available is not None:
            identity = document_hash([
                "decisiongraph.masked-neural-policy.v2",
                identity,
                self.domain.fingerprint,
            ])
        return PolicyDistribution(identity, environment, MappingProxyType(table))

    def expected_return(self, actor: NeuralActor) -> float:
        with torch.no_grad():
            return self.batch.returns_from_logits(
                actor(self.batch.features), available=self.available
            ).item()


def _domains(raw: object) -> Mapping[str, NeuralRolloutDomain]:
    domains = _assets(raw, "domain", _MAX_ENVIRONMENTS, NeuralRolloutDomain.from_dict)
    return MappingProxyType(dict(sorted(domains.items())))


def _clip_ratio(value: object) -> float:
    clip = number(value, "rollout reuse clip ratio")
    if not 0 < clip < 1:
        raise FormatError("rollout reuse clip ratio must be between zero and one")
    return clip


@dataclass(frozen=True, slots=True)
class RolloutReuseSettings:
    """Bound updates and clipping around a sampled actor's probabilities."""

    updates: int
    clip_ratio: float

    def __post_init__(self) -> None:
        integer(self.updates, "rollout reuse updates", 2, 8)
        _clip_ratio(self.clip_ratio)

    @classmethod
    def from_dict(cls, raw: object) -> RolloutReuseSettings:
        data = fields(raw, "rollout reuse settings", required={"updates", "clip_ratio"})
        return cls(data["updates"], data["clip_ratio"])

    def to_dict(self) -> dict[str, object]:
        return {"updates": self.updates, "clip_ratio": self.clip_ratio}


@dataclass(frozen=True, slots=True)
class NeuralOnPolicyManifest:
    """Fixed training epochs and independent evaluation with bounded rollouts."""

    spec: TrainerSpec
    training: Mapping[str, NeuralRolloutDomain]
    holdout: Mapping[str, NeuralRolloutDomain]
    epochs: int
    repetitions: int
    max_total_steps: int
    value_baseline: bool = False
    rollout_reuse: RolloutReuseSettings | None = None

    @classmethod
    def from_dict(cls, raw: object) -> NeuralOnPolicyManifest:
        record = fields(
            raw,
            "neural on-policy manifest",
            required={
                "schema",
                "trainer",
                "training",
                "holdout",
                "epochs",
                "repetitions",
                "max_total_steps",
            },
            optional={"value_baseline", "rollout_reuse"},
        )
        if record["schema"] != _SCHEMA:
            raise FormatError(f"neural on-policy schema must be {_SCHEMA!r}")
        result = cls(
            TrainerSpec.from_dict(record["trainer"]),
            _domains(record["training"]),
            _domains(record["holdout"]),
            integer(record["epochs"], "neural on-policy epochs", 1, 64),
            integer(record["repetitions"], "neural on-policy repetitions", 1, 64),
            integer(
                record["max_total_steps"],
                "neural on-policy max_total_steps",
                1,
                _MAX_STEPS,
            ),
            record.get("value_baseline", False),
            RolloutReuseSettings.from_dict(record["rollout_reuse"])
            if "rollout_reuse" in record
            else None,
        )
        result.validate()
        return result

    def validate(self) -> None:
        environments = _distinct_environments(
            {name: domain.environment for name, domain in self.training.items()},
            {name: domain.environment for name, domain in self.holdout.items()},
        )
        if self.spec.entropy_weight:
            raise FormatError("neural on-policy training requires zero entropy weight")
        if not isinstance(self.value_baseline, bool):
            raise FormatError("neural on-policy value_baseline must be a boolean")
        if any(
            set(environment.actions) != set(self.spec.actor.actions)
            for environment in environments
        ):
            raise FormatError(
                "neural on-policy environment actions must match the actor"
            )
        if (
            self.reserved_episodes > MAX_BATCH_EPISODES
            or self.reserved_steps > self.max_total_steps
        ):
            raise FormatError("neural on-policy plan exceeds its fixed rollout budget")
        features = (
            sum(len(environment.states) for environment in environments)
            * self.spec.actor.input_width
        )
        if features > _MAX_FEATURE_CELLS:
            raise FormatError("neural on-policy plan exceeds its encoded state limit")
        if self.value_baseline and self._baseline_terms() > _MAX_BASELINE_TERMS:
            raise FormatError("neural on-policy plan exceeds its value baseline budget")
        if self.rollout_reuse is not None:
            if not isinstance(self.rollout_reuse, RolloutReuseSettings):
                raise FormatError(
                    "neural on-policy rollout reuse must use rollout reuse settings"
                )
            if (
                self._reserved_training_steps * self.rollout_reuse.updates
                > _MAX_REUSE_DECISIONS
            ):
                raise FormatError(
                    "neural on-policy plan exceeds its rollout reuse decision budget"
                )

    def _baseline_terms(self) -> int:
        return self.epochs * sum(
            item.environment.horizon
            * sum(
                len(outcomes)
                for state in item.environment.states.values()
                for outcomes in state.actions.values()
            )
            for item in self.training.values()
        )

    @property
    def reserved_episodes(self) -> int:
        return self.repetitions * (
            self.epochs * len(self.training) + 2 * len(self.holdout)
        )

    @property
    def _reserved_training_steps(self) -> int:
        training = sum(item.environment.horizon for item in self.training.values())
        return self.repetitions * self.epochs * training

    @property
    def reserved_steps(self) -> int:
        holdout = sum(item.environment.horizon for item in self.holdout.values())
        return self._reserved_training_steps + 2 * self.repetitions * holdout

    @property
    def reserved_updates(self) -> int:
        size = self.spec.batch_size
        batches_per_epoch = (len(self.training) + size - 1) // size
        steps_per_batch = (
            1 if self.rollout_reuse is None else self.rollout_reuse.updates
        )
        return self.epochs * batches_per_epoch * steps_per_batch

    def bindings(self) -> dict[str, object]:
        document: dict[str, object] = {
            "schema": _SCHEMA,
            "trainer": self.spec.to_dict(),
            "epochs": self.epochs,
            "repetitions": self.repetitions,
            "max_total_steps": self.max_total_steps,
            "training": {
                name: item.fingerprint for name, item in self.training.items()
            },
            "holdout": {name: item.fingerprint for name, item in self.holdout.items()},
        }
        if self.value_baseline:
            document["value_baseline"] = True
        if self.rollout_reuse is not None:
            document["rollout_reuse"] = self.rollout_reuse.to_dict()
        return document

    @property
    def fingerprint(self) -> str:
        return document_hash(self.bindings())
