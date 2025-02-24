"""Compare verified trace visits with the declared policy's finite-horizon mass."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from math import fsum

from .policy import PolicyDistribution, PolicyEnvironment
from .policy_records import PolicyEpisode
from .values import FormatError

_MAX_COVERAGE_ROWS = 16_384


def _report_states(
    environment: PolicyEnvironment, state: str | None
) -> tuple[str, ...]:
    if state is not None and state not in environment.states:
        raise FormatError(f"unknown policy trace state {state!r}")
    names = tuple(environment.states) if state is None else (state,)
    rows = sum(
        1 + len(outcomes)
        for name in names
        for outcomes in environment.states[name].actions.values()
    )
    if rows > _MAX_COVERAGE_ROWS:
        raise FormatError(
            f"policy coverage exceeds {_MAX_COVERAGE_ROWS:,} action and outcome rows. "
            "Select a state."
        )
    return names


def _expected_visits(
    policy: PolicyDistribution,
) -> tuple[dict[str, float], float, float]:
    environment = policy.environment
    frontier = {environment.initial: 1.0}
    visits: dict[str, float] = defaultdict(float)
    terminal = 0.0
    for _ in range(environment.horizon):
        if not frontier:
            break
        following: dict[str, float] = defaultdict(float)
        for state, mass in frontier.items():
            visits[state] += mass
            for action, probability in policy.probabilities[state].items():
                if probability <= 0:
                    continue
                for outcome in environment.states[state].actions[action]:
                    branch = mass * probability * outcome.probability
                    if outcome.next_state is None:
                        terminal += branch
                    else:
                        # Keep support even if the binary64 path mass underflows.
                        following[outcome.next_state] += branch
        frontier = following
    return visits, terminal, fsum(frontier.values())


def _measure(expected: float, observed: int, episodes: int) -> dict[str, float | int]:
    return {
        "expected_per_episode": expected,
        "recorded_count": observed,
        "recorded_per_episode": observed / episodes,
    }


def _status(*, legal: bool, probability: float, reachable: bool, recorded: int) -> str:
    if not legal:
        return "unavailable"
    if probability == 0:
        return "zero_probability"
    if not reachable:
        return "unreachable"
    return "observed" if recorded else "unobserved"


def _state_coverage(
    policy: PolicyDistribution,
    name: str,
    mass: float | None,
    counts: Counter[tuple[str, int]],
    episodes: int,
    mask: tuple[str, ...] | None,
) -> dict[str, object]:
    expected = 0.0 if mass is None else mass
    actions = []
    for action, probability in policy.probabilities[name].items():
        legal = mask is None or action in mask
        action_mass = expected * probability
        outcomes = policy.environment.states[name].actions[action]
        recorded = sum(counts[action, index] for index in range(len(outcomes)))
        actions.append({
            "action": action,
            "status": _status(
                legal=legal,
                probability=probability,
                reachable=mass is not None,
                recorded=recorded,
            ),
            "policy_probability": probability,
            **_measure(action_mass, recorded, episodes),
            "outcomes": [
                {
                    "outcome": index,
                    "next": edge.next_state,
                    "reward": edge.reward,
                    "transition_probability": edge.probability,
                    **_measure(
                        action_mass * edge.probability, counts[action, index], episodes
                    ),
                }
                for index, edge in enumerate(outcomes)
            ],
        })
    return {
        "state": name,
        "reachable": mass is not None,
        **_measure(expected, counts.total(), episodes),
        "actions": actions,
    }


def _coverage(
    policy: PolicyDistribution,
    episodes: Sequence[PolicyEpisode],
    *,
    masks: Mapping[str, tuple[str, ...]],
    state: str | None,
    include_repeated_seeds: bool,
) -> dict[str, object]:
    names = _report_states(policy.environment, state)
    first_by_seed: dict[int, PolicyEpisode] = {}
    for episode in episodes:
        first_by_seed.setdefault(episode.seed, episode)
    cohort = episodes if include_repeated_seeds else tuple(first_by_seed.values())
    size = len(cohort)

    counts: dict[str, Counter[tuple[str, int]]] = defaultdict(Counter)
    for episode in cohort:
        for step in episode.steps:
            counts[step.state][step.action, step.outcome] += 1
    terminal = sum(episode.terminated for episode in cohort)
    masses, terminal_mass, cutoff_mass = _expected_visits(policy)
    return {
        "schema": "ldp.policy-trace-coverage.v2",
        "horizon": policy.environment.horizon,
        "state": state,
        "verified_episodes": len(episodes),
        "distinct_seeds": len(first_by_seed),
        "included_episodes": size,
        "include_repeated_seeds": include_repeated_seeds,
        "excluded_repeated_episodes": len(episodes) - size,
        "steps": _measure(
            fsum(masses.values()), sum(len(episode.steps) for episode in cohort), size
        ),
        "terminal": _measure(terminal_mass, terminal, size),
        "horizon_cutoff": _measure(cutoff_mass, size - terminal, size),
        "states": [
            _state_coverage(
                policy, name, masses.get(name), counts[name], size, masks.get(name)
            )
            for name in names
        ],
    }
