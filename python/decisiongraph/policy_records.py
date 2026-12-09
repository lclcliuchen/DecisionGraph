"""Serializable evidence from one stochastic local policy episode."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise

from .formats import fields
from .records import record_id
from .values import FormatError, identifier, integer, number

_TRACE_SCHEMA = "decisiongraph.policy-trace.v2"
_DIGEST = re.compile(r"[0-9a-f]{64}")
MAX_POLICY_HORIZON = 1024
MAX_POLICY_OUTCOMES = 32
MAX_POLICY_SEED = 2**64 - 1


def _digest(value: object, name: str) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise FormatError(f"{name} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True)
class PolicyStep:
    state: str
    action: str
    draw: float
    probability: float
    outcome: int
    outcome_draw: float | None
    outcome_probability: float
    reward: float
    next_state: str | None

    @classmethod
    def from_dict(cls, raw: object) -> PolicyStep:
        row = fields(
            raw,
            "policy step",
            required={
                "state",
                "action",
                "draw",
                "probability",
                "outcome",
                "outcome_draw",
                "outcome_probability",
                "reward",
                "next_state",
            },
        )
        draw = number(row["draw"], "policy step.draw")
        probability = number(row["probability"], "policy step.probability")
        if not 0 <= draw < 1 or not 0 < probability <= 1:
            raise FormatError(
                "policy step requires a draw in [0, 1) and a probability in (0, 1]"
            )
        outcome = integer(
            row["outcome"], "policy step.outcome", 0, MAX_POLICY_OUTCOMES - 1
        )
        outcome_probability = number(
            row["outcome_probability"], "policy step.outcome_probability"
        )
        outcome_draw = row["outcome_draw"]
        if outcome_draw is not None:
            outcome_draw = number(outcome_draw, "policy step.outcome_draw")
            if not 0 <= outcome_draw < 1 or not 0 < outcome_probability <= 1:
                raise FormatError(
                    "policy outcome requires a draw in [0, 1) and a probability in (0, 1]"
                )
        elif outcome or outcome_probability != 1:
            raise FormatError(
                "deterministic policy outcome must have index 0 and probability 1"
            )
        next_state = row["next_state"]
        return cls(
            identifier(row["state"], "policy step.state"),
            identifier(row["action"], "policy step.action"),
            draw,
            probability,
            outcome,
            outcome_draw,
            outcome_probability,
            number(row["reward"], "policy step.reward"),
            identifier(next_state, "policy step.next_state")
            if next_state is not None
            else None,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state,
            "action": self.action,
            "draw": self.draw,
            "probability": self.probability,
            "outcome": self.outcome,
            "outcome_draw": self.outcome_draw,
            "outcome_probability": self.outcome_probability,
            "reward": self.reward,
            "next_state": self.next_state,
        }


@dataclass(frozen=True, slots=True)
class PolicyEpisode:
    id: str
    graph_fingerprint: str
    environment_fingerprint: str
    seed: int
    steps: tuple[PolicyStep, ...]
    discounted_return: float

    @property
    def terminated(self) -> bool:
        return self.steps[-1].next_state is None

    @classmethod
    def from_dict(cls, raw: object) -> PolicyEpisode:
        row = fields(
            raw,
            "policy trace",
            required={
                "schema",
                "id",
                "graph_sha256",
                "environment_sha256",
                "seed",
                "steps",
                "discounted_return",
            },
        )
        if row["schema"] != _TRACE_SCHEMA:
            raise FormatError(f"policy trace schema must be {_TRACE_SCHEMA!r}")
        if (
            not isinstance(row["steps"], list)
            or not 1 <= len(row["steps"]) <= MAX_POLICY_HORIZON
        ):
            raise FormatError(
                f"policy trace must have between 1 and {MAX_POLICY_HORIZON} steps"
            )
        steps = tuple(PolicyStep.from_dict(raw) for raw in row["steps"])
        if any(left.next_state != right.state for left, right in pairwise(steps)):
            raise FormatError("policy trace states do not form a continuous episode")
        return cls(
            record_id(row["id"]),
            _digest(row["graph_sha256"], "graph_sha256"),
            _digest(row["environment_sha256"], "environment_sha256"),
            integer(row["seed"], "policy seed", 0, MAX_POLICY_SEED),
            steps,
            number(row["discounted_return"], "policy trace.discounted_return"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _TRACE_SCHEMA,
            "id": self.id,
            "graph_sha256": self.graph_fingerprint,
            "environment_sha256": self.environment_fingerprint,
            "seed": self.seed,
            "steps": [step.to_dict() for step in self.steps],
            "discounted_return": self.discounted_return,
        }
