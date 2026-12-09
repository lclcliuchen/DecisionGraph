"""Validated feature, network, and training declarations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

from decisiongraph.formats import fields
from decisiongraph.policy_records import MAX_POLICY_SEED
from decisiongraph.values import FormatError, Kind, Value, identifier, integer, kind_of, number

_ACTOR_SCHEMA = "decisiongraph.neural-actor.v2"
_TRAINER_SCHEMA = "decisiongraph.neural-trainer.v2"
_MAX_FEATURE_WIDTH = 256
_MAX_PARAMETERS = 65_536
_MAX_ACTIONS = 128
_MAX_HIDDEN_LAYERS = 4
MAX_ENVIRONMENTS = 256


@dataclass(frozen=True, slots=True)
class Feature:
    name: str
    kind: Kind
    center: float = 0.0
    scale: float = 1.0
    labels: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: object) -> Feature:
        declaration = fields(
            raw,
            "feature",
            required={"name", "type"},
            optional={"center", "scale", "values"},
        )
        name = identifier(declaration["name"], "feature.name")
        where = f"feature {name!r}"
        try:
            kind = Kind(declaration["type"])
        except ValueError as error:
            raise FormatError(f"{where} has an unknown type") from error
        required = {"name", "type"}
        if kind is Kind.NUMBER:
            fields(raw, where, required=required, optional={"center", "scale"})
            center = number(declaration.get("center", 0), f"{where}.center")
            scale = number(declaration.get("scale", 1), f"{where}.scale")
            if scale <= 0:
                raise FormatError(f"{where}.scale must be positive")
            return cls(name, kind, center, scale)
        if kind is Kind.LABEL:
            fields(raw, where, required=required | {"values"})
            values = declaration["values"]
            if (
                not isinstance(values, list)
                or not 1 <= len(values) <= _MAX_FEATURE_WIDTH
            ):
                raise FormatError(
                    f"{where}.values must have 1 to {_MAX_FEATURE_WIDTH} labels"
                )
            if not all(isinstance(value, str) for value in values) or len(
                set(values)
            ) != len(values):
                raise FormatError(f"{where}.values must contain unique strings")
            return cls(name, kind, labels=tuple(values))
        fields(raw, where, required=required)
        return cls(name, kind)

    @property
    def width(self) -> int:
        return len(self.labels) or 1

    def encode(self, value: Value) -> tuple[float, ...]:
        if kind_of(value) != self.kind:
            raise FormatError(f"feature {self.name!r} expects {self.kind}")
        if self.kind is Kind.NUMBER:
            numeric = number(value, self.name)
            normalized = (numeric - self.center) / self.scale
            if not math.isfinite(normalized) and self.scale > 1:
                normalized = numeric / self.scale - self.center / self.scale
            if not math.isfinite(normalized):
                raise FormatError(f"normalized feature {self.name!r} is not finite")
            return (normalized,)
        if self.kind is Kind.BOOLEAN:
            return (1.0 if value else 0.0,)
        if value not in self.labels:
            raise FormatError(f"feature {self.name!r} has unknown label {value!r}")
        return tuple(1.0 if value == label else 0.0 for label in self.labels)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"name": self.name, "type": self.kind}
        if self.kind is Kind.NUMBER:
            result.update(center=self.center, scale=self.scale)
        if self.kind is Kind.LABEL:
            result["values"] = list(self.labels)
        return result


@dataclass(frozen=True, slots=True)
class ActorSpec:
    """Ordered typed feature encoders and widths of the dense actor."""

    features: tuple[Feature, ...]
    actions: tuple[str, ...]
    hidden: tuple[int, ...]

    @property
    def input_width(self) -> int:
        return sum(feature.width for feature in self.features)

    @property
    def layers(self) -> tuple[tuple[int, int], ...]:
        widths = (self.input_width, *self.hidden, len(self.actions))
        return tuple(pairwise(widths))

    @classmethod
    def from_dict(cls, raw: object) -> ActorSpec:
        declaration = fields(
            raw, "actor", required={"schema", "features", "actions", "hidden"}
        )
        if declaration["schema"] != _ACTOR_SCHEMA:
            raise FormatError(f"actor schema must be {_ACTOR_SCHEMA!r}")
        features, actions, hidden = (
            declaration[key] for key in ("features", "actions", "hidden")
        )
        if (
            not isinstance(features, list)
            or not 1 <= len(features) <= _MAX_FEATURE_WIDTH
        ):
            raise FormatError(
                f"actor.features must have 1 to {_MAX_FEATURE_WIDTH} entries"
            )
        if not isinstance(actions, list) or not 1 <= len(actions) <= _MAX_ACTIONS:
            raise FormatError(f"actor.actions must have 1 to {_MAX_ACTIONS} names")
        if not isinstance(hidden, list) or not 1 <= len(hidden) <= _MAX_HIDDEN_LAYERS:
            raise FormatError(
                f"actor.hidden must have 1 to {_MAX_HIDDEN_LAYERS} layer widths"
            )
        spec = cls(
            tuple(Feature.from_dict(item) for item in features),
            tuple(identifier(action, "actor action") for action in actions),
            tuple(integer(width, "hidden layer width", 1, 256) for width in hidden),
        )
        if len({feature.name for feature in spec.features}) != len(spec.features):
            raise FormatError("actor feature names must be unique")
        if len(set(spec.actions)) != len(spec.actions):
            raise FormatError("actor action names must be unique")
        if spec.input_width > _MAX_FEATURE_WIDTH:
            raise FormatError(
                f"actor has more than {_MAX_FEATURE_WIDTH} encoded inputs"
            )
        if (
            sum((source + 1) * target for source, target in spec.layers)
            > _MAX_PARAMETERS
        ):
            raise FormatError(
                f"actor has more than {_MAX_PARAMETERS:,} trainable parameters"
            )
        return spec

    def encode(self, inputs: Mapping[str, Value]) -> tuple[float, ...]:
        encoded: list[float] = []
        for feature in self.features:
            if feature.name not in inputs:
                raise FormatError(f"missing feature {feature.name!r}")
            encoded.extend(feature.encode(inputs[feature.name]))
        return tuple(encoded)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _ACTOR_SCHEMA,
            "features": [feature.to_dict() for feature in self.features],
            "actions": list(self.actions),
            "hidden": list(self.hidden),
        }


@dataclass(frozen=True, slots=True)
class TrainerSpec:
    actor: ActorSpec
    seed: int
    learning_rate: float
    batch_size: int
    gradient_clip: float
    entropy_weight: float = 0.0

    @classmethod
    def from_dict(cls, raw: object) -> TrainerSpec:
        declaration = fields(
            raw,
            "neural trainer",
            required={"schema", "actor", "seed", "learning_rate", "batch_size"},
            optional={"gradient_clip", "entropy_weight"},
        )
        if declaration["schema"] != _TRAINER_SCHEMA:
            raise FormatError(f"neural trainer schema must be {_TRAINER_SCHEMA!r}")
        rate = number(declaration["learning_rate"], "trainer.learning_rate")
        clip = number(declaration.get("gradient_clip", 1), "trainer.gradient_clip")
        entropy = number(declaration.get("entropy_weight", 0), "trainer.entropy_weight")
        if rate <= 0 or clip <= 0:
            raise FormatError(
                "trainer learning rate and gradient clip must be positive"
            )
        if entropy < 0:
            raise FormatError("trainer entropy weight must be nonnegative")
        return cls(
            ActorSpec.from_dict(declaration["actor"]),
            integer(declaration["seed"], "trainer.seed", 0, MAX_POLICY_SEED),
            rate,
            integer(
                declaration["batch_size"], "trainer.batch_size", 1, MAX_ENVIRONMENTS
            ),
            clip,
            entropy,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _TRAINER_SCHEMA,
            "actor": self.actor.to_dict(),
            "seed": self.seed,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "gradient_clip": self.gradient_clip,
            "entropy_weight": self.entropy_weight,
        }
