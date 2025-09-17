"""Audit state-step coverage of a sealed adaptive policy against replayed traces."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from pathlib import Path

from .adaptive import StateDecision
from .adaptive_rollouts import AdaptiveRolloutPolicy, _checked_cohort, _load_policy
from .formats import encode
from .policy_records import PolicyEpisode
from .policy_return_distribution import _weighted_edges
from .values import FormatError, integer

_MAX_OUTCOMES = 16_384
_MAX_ROW_BYTES = 16 * 1024 * 1024
_MAX_MASS_BITS = 4_096
_ZERO = Fraction(0)


@dataclass(frozen=True, slots=True)
class _RecordedVisits:
    outcomes: Counter[tuple[int, str, int]]
    terminal: int
    distinct_seeds: int
    included: int


def _recorded_visits(
    episodes: Sequence[PolicyEpisode], include_repeated_seeds: bool
) -> _RecordedVisits:
    outcomes: Counter[tuple[int, str, int]] = Counter()
    seeds: set[int] = set()
    terminal = included = 0
    for episode in episodes:
        if episode.seed in seeds and not include_repeated_seeds:
            continue
        seeds.add(episode.seed)
        included += 1
        terminal += episode.terminated
        outcomes.update(
            (step, observation.state, observation.outcome)
            for step, observation in enumerate(episode.steps)
        )
    return _RecordedVisits(outcomes, terminal, len(seeds), included)


def _bounded(mass: Fraction) -> Fraction:
    if max(mass.numerator.bit_length(), mass.denominator.bit_length()) > _MAX_MASS_BITS:
        raise FormatError(
            f"adaptive coverage exceeds the {_MAX_MASS_BITS:,}-bit mass limit"
        )
    return mass


def _measure(expected: Fraction, observed: int, included: int) -> dict[str, str | int]:
    return {
        "expected_per_episode": str(expected),
        "recorded_count": observed,
        "recorded_per_episode": str(Fraction(observed, included)),
    }


@dataclass(slots=True)
class _ModeledVisits:
    recorded: _RecordedVisits
    steps: Fraction = _ZERO
    terminal: Fraction = _ZERO
    reachable: int = 0

    def decision_row(
        self,
        policy: AdaptiveRolloutPolicy,
        decision: StateDecision,
        mass: Fraction,
        following: dict[str, Fraction],
    ) -> dict[str, object]:
        state, step, action = decision.state, decision.step, decision.selected.action
        actions = policy.environment.states[state].actions
        outcome_rows = []
        recorded = 0
        self.steps = _bounded(self.steps + mass)
        self.reachable += bool(mass)
        for outcome, (edge, weight) in enumerate(
            _weighted_edges(actions, {action: 1.0})
        ):
            branch = _bounded(mass * weight)
            count = self.recorded.outcomes[step, state, outcome]
            recorded += count
            if edge.next_state is None:
                self.terminal = _bounded(self.terminal + branch)
            elif branch:
                following[edge.next_state] = _bounded(
                    following.get(edge.next_state, _ZERO) + branch
                )
            outcome_rows.append({
                "outcome": outcome,
                "next": edge.next_state,
                "transition_probability": str(weight),
                **_measure(branch, count, self.recorded.included),
            })
        return {
            "state": state,
            "step": step,
            "action": action,
            "reachable": bool(mass),
            **_measure(mass, recorded, self.recorded.included),
            "outcomes": outcome_rows,
        }


def _audit(policy: AdaptiveRolloutPolicy, counts: _RecordedVisits) -> dict[str, object]:
    frontier = {policy.environment.initial: Fraction(1)}
    modeled = _ModeledVisits(counts)
    decisions = []
    row_bytes = 0
    for _, layer in groupby(policy.plan.decisions, key=lambda item: item.step):
        following: dict[str, Fraction] = {}
        for decision in layer:
            mass = frontier.get(decision.state, _ZERO)
            row = modeled.decision_row(policy, decision, mass, following)
            row_bytes += len(encode(row)) + 1
            if row_bytes > _MAX_ROW_BYTES:
                raise FormatError(
                    f"adaptive coverage rows exceed {_MAX_ROW_BYTES:,} bytes"
                )
            decisions.append(row)
        frontier = following
    return {
        "steps": _measure(modeled.steps, counts.outcomes.total(), counts.included),
        "terminal": _measure(modeled.terminal, counts.terminal, counts.included),
        "horizon_cutoff": _measure(
            _bounded(sum(frontier.values(), _ZERO)),
            counts.included - counts.terminal,
            counts.included,
        ),
        "reachable_state_steps": modeled.reachable,
        "decisions": decisions,
    }


def audit_adaptive_rollouts(
    policy: AdaptiveRolloutPolicy,
    trace: str | Path,
    *,
    expected_source_sha256: str | None = None,
    include_repeated_seeds: bool = False,
    max_outcomes: int = _MAX_OUTCOMES,
) -> dict[str, object]:
    """Compare replayed visit counts with exact mass for each sealed decision."""
    limit = integer(max_outcomes, "adaptive coverage outcome limit", 1, _MAX_OUTCOMES)
    if not isinstance(include_repeated_seeds, bool):
        raise FormatError("include_repeated_seeds must be a boolean")
    outcome_rows = sum(
        len(policy.environment.states[decision.state].actions[decision.selected.action])
        for decision in policy.plan.decisions
    )
    if outcome_rows > limit:
        raise FormatError(f"adaptive coverage exceeds the {limit:,}-outcome limit")

    episodes, source = _checked_cohort(policy, Path(trace), expected_source_sha256)
    counts = _recorded_visits(episodes, include_repeated_seeds)
    return {
        "schema": "ldp.adaptive-rollout-coverage.v2",
        "environment_sha256": policy.environment.fingerprint,
        "horizon": policy.plan.horizon,
        **source,
        "verified_episodes": len(episodes),
        "included_episodes": counts.included,
        "distinct_seeds": counts.distinct_seeds,
        "include_repeated_seeds": include_repeated_seeds,
        "excluded_repeated_episodes": len(episodes) - counts.included,
        "outcome_rows": outcome_rows,
        **_audit(policy, counts),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ldp.adaptive_coverage", description=__doc__
    )
    for name in ("environment", "settings", "report", "trace"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--expected-source-sha256", help="require this SHA-256 of the raw trace bytes"
    )
    parser.add_argument(
        "--include-repeated-seeds",
        action="store_true",
        help="count every verified trace",
    )
    parser.add_argument("--max-outcomes", type=int, default=_MAX_OUTCOMES)
    options = parser.parse_args(argv)
    try:
        policy = _load_policy(options.environment, options.settings, options.report)
        report = audit_adaptive_rollouts(
            policy,
            options.trace,
            expected_source_sha256=options.expected_source_sha256,
            include_repeated_seeds=options.include_repeated_seeds,
            max_outcomes=options.max_outcomes,
        )
        print(encode(report))
    except (OSError, ValueError) as error:
        print(f"ldp adaptive coverage: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
