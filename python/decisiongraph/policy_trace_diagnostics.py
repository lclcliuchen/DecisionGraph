"""Explain local policy episodes using exact finite-horizon action values."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

from .formats import document_hash
from .policy import PolicyDistribution, Transition
from .policy_records import PolicyEpisode, PolicyStep
from .values import integer


def _finite(value: float) -> float | None:
    return value if isfinite(value) else None


def _difference(left: float | None, right: float | None) -> float | None:
    return None if left is None or right is None else _finite(left - right)


def _expected_action(
    policy: PolicyDistribution,
    outcomes: tuple[Transition, ...],
    future: Mapping[str, float],
) -> float | None:
    try:
        return _finite(policy._action_value(outcomes, future))
    except (OverflowError, ValueError):
        return None


def _explain_step(
    policy: PolicyDistribution,
    recorded: PolicyStep,
    ordinal: int,
    values: list[dict[str, float]],
    masks: Mapping[str, tuple[str, ...]],
) -> dict[str, object]:
    remaining = policy.environment.horizon - ordinal + 1
    state = recorded.state
    futures = values[remaining - 1]
    state_value = values[remaining][state]
    by_action = policy.environment.states[state].actions
    available = masks.get(state)
    actions = by_action if available is None else available
    estimates = {
        action: _expected_action(policy, by_action[action], futures)
        for action in actions
    }
    finite = {action: value for action, value in estimates.items() if value is not None}
    best = max(finite.values()) if len(finite) == len(estimates) else None
    chosen = estimates[recorded.action]
    edge = by_action[recorded.action][recorded.outcome]
    branch = _finite(policy._outcome_value(edge, futures))
    return {
        "step": ordinal,
        "remaining_steps": remaining,
        "observed": recorded.to_dict(),
        "expected_policy_return": state_value,
        "actions": [
            {
                "action": action,
                "policy_probability": policy.probabilities[state][action],
                "expected_return": estimates[action],
            }
            for action in sorted(estimates)
        ],
        "best_actions": None
        if best is None
        else sorted(action for action, value in finite.items() if value == best),
        "chosen_action_expected_return": chosen,
        "chosen_action_gap": _difference(best, chosen),
        "chosen_action_advantage": _difference(chosen, state_value),
        "realized_branch_expected_return": branch,
        "realized_branch_delta": _difference(branch, chosen),
    }


def explain_policy_episode(
    policy: PolicyDistribution, episode: PolicyEpisode, *, step: int | None = None
) -> dict[str, object]:
    """Replay an episode and explain one-action alternatives under its fixed policy tail."""
    return _explain_policy_episode(policy, episode, step=step, masks={})


def _explain_policy_episode(
    policy: PolicyDistribution,
    episode: PolicyEpisode,
    *,
    step: int | None,
    masks: Mapping[str, tuple[str, ...]],
) -> dict[str, object]:
    policy.verify(episode)
    if step is None:
        positions = range(1, len(episode.steps) + 1)
    else:
        index = integer(step, "explanation step", 1, len(episode.steps))
        positions = range(index, index + 1)
    values = policy._value_table()
    return {
        "schema": "decisiongraph.policy-trace-explanation.v2",
        "graph_sha256": policy.fingerprint,
        "environment_sha256": policy.environment.fingerprint,
        "episode_sha256": document_hash(episode.to_dict()),
        "id": episode.id,
        "seed": episode.seed,
        "observed_discounted_return": episode.discounted_return,
        "discount": policy.environment.discount,
        "horizon": policy.environment.horizon,
        "termination": "terminal" if episode.terminated else "horizon",
        "steps": [
            _explain_step(policy, episode.steps[index - 1], index, values, masks)
            for index in positions
        ],
    }
