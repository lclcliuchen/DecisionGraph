"""Canonical weighted policy demonstrations bound to declared environment states."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.formats import document_hash, fields
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.values import FormatError, identifier, number

from .actor import NeuralActor
from .checkpoint import _valid_sha256
from .specification import MAX_ENVIRONMENTS, ActorSpec

_SCHEMA = "decisiongraph.neural-demonstrations.v2"
_MAX_CASES = 4096
_MAX_ACTIONS = 128
_MASS_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class Demonstration:
    id: str
    environment_fingerprint: str
    state: str
    target: tuple[tuple[str, float], ...]
    weight: float

    @classmethod
    def from_dict(cls, raw: object) -> Demonstration:
        record = fields(
            raw,
            "demonstration",
            required={"id", "environment_sha256", "state", "target"},
            optional={"weight"},
        )
        name = identifier(record["id"], "demonstration.id")
        digest = record["environment_sha256"]
        if not _valid_sha256(digest):
            raise FormatError(
                f"demonstration {name!r} requires an environment fingerprint"
            )
        weight = number(record.get("weight", 1.0), "demonstration.weight")
        if weight < 0:
            raise FormatError("demonstration weight must be nonnegative")
        target = record["target"]
        if not isinstance(target, dict) or not 1 <= len(target) <= _MAX_ACTIONS:
            raise FormatError(
                "demonstration target must give probabilities on a nonempty action set"
            )
        values = tuple(
            sorted(
                (
                    identifier(action, "target action"),
                    number(probability, "target probability"),
                )
                for action, probability in target.items()
            )
        )
        if any(not 0 <= probability <= 1 for _, probability in values):
            raise FormatError("target probabilities must be between zero and one")
        mass = math.fsum(probability for _, probability in values)
        if not math.isclose(mass, 1.0, rel_tol=0, abs_tol=_MASS_TOLERANCE):
            raise FormatError("target probabilities must sum to one")
        return cls(
            name,
            digest,
            identifier(record["state"], "demonstration.state"),
            values,
            weight,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "environment_sha256": self.environment_fingerprint,
            "state": self.state,
            "target": dict(self.target),
            "weight": self.weight,
        }


@dataclass(frozen=True, slots=True)
class ImitationDataset:
    """A canonical set of confidence-weighted labels tied to environment states."""

    cases: tuple[Demonstration, ...]

    @classmethod
    def from_dict(cls, raw: object) -> ImitationDataset:
        record = fields(raw, "imitation dataset", required={"schema", "cases"})
        if record["schema"] != _SCHEMA:
            raise FormatError(f"imitation dataset schema must be {_SCHEMA!r}")
        items = record["cases"]
        if not isinstance(items, list) or not 1 <= len(items) <= _MAX_CASES:
            raise FormatError(f"imitation dataset requires 1 to {_MAX_CASES} cases")
        cases = tuple(
            sorted(
                (Demonstration.from_dict(item) for item in items),
                key=lambda item: item.id,
            )
        )
        if len({item.id for item in cases}) != len(cases):
            raise FormatError("demonstration case IDs must be unique")
        return cls(cases)

    def to_dict(self) -> dict[str, object]:
        return {"schema": _SCHEMA, "cases": [item.to_dict() for item in self.cases]}

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class DemonstrationBatch:
    ids: tuple[str, ...]
    states: torch.Tensor
    targets: torch.Tensor
    masks: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def compile(
        cls,
        spec: ActorSpec,
        data: ImitationDataset,
        environments: Sequence[PolicyEnvironment],
    ) -> DemonstrationBatch:
        by_fingerprint = {
            environment.fingerprint: environment for environment in environments
        }
        if (
            not 1 <= len(environments) <= MAX_ENVIRONMENTS
            or len(by_fingerprint) != len(environments)
            or by_fingerprint.keys()
            != {case.environment_fingerprint for case in data.cases}
        ):
            raise FormatError(
                "demonstration environments must match the supplied unique environments"
            )
        actions = set(spec.actions)
        if any(set(item.actions) != actions for item in environments):
            raise FormatError("demonstration environment actions must match the actor")
        states, targets, masks = [], [], []
        for case in data.cases:
            environment = by_fingerprint[case.environment_fingerprint]
            state = environment.states.get(case.state)
            if state is None:
                raise FormatError(f"demonstration {case.id!r} names an unknown state")
            target = dict(case.target)
            if not target.keys() <= actions:
                raise FormatError(f"demonstration {case.id!r} names an unknown action")
            states.append(spec.encode(state.inputs))
            targets.append([target.get(action, 0.0) for action in spec.actions])
            masks.append([action in target for action in spec.actions])
        return cls(
            tuple(case.id for case in data.cases),
            torch.tensor(states, dtype=torch.float64, device="cpu"),
            torch.tensor(targets, dtype=torch.float64, device="cpu"),
            torch.tensor(masks, dtype=torch.bool, device="cpu"),
            torch.tensor(
                [case.weight for case in data.cases], dtype=torch.float64, device="cpu"
            ),
        )

    def take(self, indices: Sequence[int]) -> DemonstrationBatch:
        rows = torch.tensor(indices, dtype=torch.long, device="cpu")
        return DemonstrationBatch(
            tuple(self.ids[index] for index in indices),
            self.states[rows],
            self.targets[rows],
            self.masks[rows],
            self.weights[rows],
        )

    def probabilities(self, actor: NeuralActor) -> torch.Tensor:
        logits = actor(self.states)
        if not logits.isfinite().all().item():
            raise EvaluationError("imitation actor logits must be finite")
        return logits.masked_fill(~self.masks, -math.inf).softmax(dim=1)
