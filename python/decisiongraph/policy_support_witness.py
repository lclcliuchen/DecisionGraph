"""Find a modeled path to an action outside the behavior policy's support."""

from __future__ import annotations

from dataclasses import dataclass
from math import log

from .off_policy import _MAX_SUPPORT_TERMS
from .policy import PolicyDistribution
from .values import FormatError, integer


@dataclass(frozen=True, slots=True)
class _Arrival:
    target_log_probability: float
    predecessor: _Arrival | None = None
    transition: tuple[str, str, int] | None = None


@dataclass(frozen=True, slots=True)
class _Gap:
    arrival: _Arrival
    state: str
    action: str
    target_log_probability: float


def _successors(
    target: PolicyDistribution,
    state: str,
    action: str,
    arrival: _Arrival,
    action_log_probability: float,
    following: dict[str, _Arrival],
) -> None:
    for index, edge in enumerate(target.environment.states[state].actions[action]):
        successor = edge.next_state
        if successor is None:
            continue
        score = action_log_probability + log(edge.probability)
        previous = following.get(successor)
        if previous is None or score > previous.target_log_probability:
            following[successor] = _Arrival(score, arrival, (state, action, index))


def _advance(
    behavior: PolicyDistribution,
    target: PolicyDistribution,
    frontier: dict[str, _Arrival],
    remaining: int,
) -> tuple[dict[str, _Arrival], _Gap | None, int]:
    environment = target.environment
    following: dict[str, _Arrival] = {}
    gap = None
    for state, arrival in sorted(frontier.items()):
        for action in environment.actions:
            probability = target.probabilities[state][action]
            if probability <= 0:
                continue
            remaining -= len(environment.states[state].actions[action])
            if remaining < 0:
                raise FormatError("support witness exceeds its transition term limit")
            score = arrival.target_log_probability + log(probability)
            if behavior.probabilities[state][action] > 0:
                _successors(target, state, action, arrival, score, following)
            elif gap is None or score > gap.target_log_probability:
                gap = _Gap(arrival, state, action, score)
    return following, gap, remaining


def _report(
    behavior: PolicyDistribution, target: PolicyDistribution, gap: _Gap
) -> dict[str, object]:
    path = []
    arrival: _Arrival | None = gap.arrival
    while arrival is not None and arrival.transition is not None:
        path.append(arrival.transition)
        arrival = arrival.predecessor
    prefix = []
    for step, (state, action, outcome) in enumerate(reversed(path)):
        edge = target.environment.states[state].actions[action][outcome]
        prefix.append({
            "step": step,
            "state": state,
            "action": action,
            "outcome": outcome,
            "next_state": edge.next_state,
            "transition_probability": edge.probability,
            "behavior_action_probability": behavior.probabilities[state][action],
            "target_action_probability": target.probabilities[state][action],
        })
    return {
        "schema": "decisiongraph.policy-support-witness.v2",
        "environment_sha256": target.environment.fingerprint,
        "behavior_graph_sha256": behavior.fingerprint,
        "target_graph_sha256": target.fingerprint,
        "prefix": prefix,
        "step": len(prefix),
        "state": gap.state,
        "action": gap.action,
        "behavior_action_probability": behavior.probabilities[gap.state][gap.action],
        "target_action_probability": target.probabilities[gap.state][gap.action],
        "target_prefix_log_probability": gap.arrival.target_log_probability,
        "target_through_action_log_probability": gap.target_log_probability,
    }


def find_support_witness(
    behavior: PolicyDistribution,
    target: PolicyDistribution,
    *,
    max_terms: int,
) -> dict[str, object] | None:
    """Return a high-probability target prefix at the earliest structural gap."""
    environment = target.environment
    if behavior.environment.fingerprint != environment.fingerprint:
        raise FormatError(
            "support witness requires the same behavior and target environment"
        )
    remaining = integer(
        max_terms, "support witness transition limit", 1, _MAX_SUPPORT_TERMS
    )
    frontier = {environment.initial: _Arrival(0.0)}
    for _ in range(environment.horizon):
        if not frontier:
            break
        frontier, gap, remaining = _advance(behavior, target, frontier, remaining)
        if gap is not None:
            return _report(behavior, target, gap)
    return None
