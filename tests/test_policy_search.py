"""Check bounded beam search against deterministic and weighted reference trees."""

import json
import math
from copy import deepcopy
from dataclasses import replace
from decimal import localcontext
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random

import pytest

from decisiongraph.decision import EvaluationError
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.search import (
    BeamSearchSettings,
    BranchStatus,
    SearchStop,
    search_policy_environment,
    verify_policy_search,
)
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _exhaustive_value(raw, actions):
    """Enumerate every chance outcome using exact arithmetic on the input weights."""
    state = raw["initial"]
    discount = Fraction(str(raw["discount"]))
    current = {(state, Fraction()): Fraction(1)}
    finished = []
    for depth, action in enumerate(actions):
        next_paths = {}
        for (previous, accrued), prior_probability in current.items():
            declared = raw["states"][previous]["actions"][action]
            outcomes = declared.get("outcomes", [{**declared, "weight": 1}])
            weight_sum = sum(outcome["weight"] for outcome in outcomes)
            for outcome in outcomes:
                probability = prior_probability * Fraction(
                    outcome["weight"], weight_sum
                )
                reward = accrued + discount**depth * Fraction(outcome["reward"])
                if outcome["next"] is None:
                    finished.append(probability * reward)
                else:
                    key = outcome["next"], reward
                    next_paths[key] = next_paths.get(key, Fraction()) + probability
        current = next_paths
    return sum(finished, Fraction()) + sum(
        probability * reward for (_, reward), probability in current.items()
    )


def test_width_two_recovers_optimum_pruned_by_width_one():
    raw = _read("service.policy.environment.json")
    env = PolicyEnvironment.from_dict(raw)
    narrow = BeamSearchSettings.from_dict(_read("service.policy.narrow-search.json"))
    wide = BeamSearchSettings.from_dict(_read("service.policy.search.json"))
    planned = search_policy_environment(env, wide)
    truncated = search_policy_environment(env, narrow)
    exhaustive = max(
        _exhaustive_value(raw, path) for path in product(env.actions, repeat=2)
    )

    assert planned.best.actions == ("allocate", "defer")
    assert planned.best.expected_return == pytest.approx(float(exhaustive))
    assert planned.best.status is BranchStatus.TERMINAL
    assert planned.stop_reason is SearchStop.FRONTIER_EXHAUSTED
    assert planned.rounds[0].frontier == (2, 1)
    assert planned.rounds[1].frontier == ()
    assert planned.expanded == planned.transition_terms == 6
    assert truncated.best.actions == ("defer", "allocate")
    assert truncated.best.expected_return == 0.8
    assert truncated.rounds[0].frontier == (2,)
    assert truncated.expanded == truncated.transition_terms == 4
    assert (
        verify_policy_search(env, wide, json.loads(json.dumps(planned.to_dict())))
        == planned
    )


def test_weighted_open_loop_averages_outcomes_and_merges_live_states():
    raw = {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "s",
        "horizon": 2,
        "discount": 0.5,
        "states": {
            "s": {
                "inputs": {},
                "actions": {
                    "a": {
                        "outcomes": [
                            {"reward": 10, "next": None, "weight": 1},
                            {"reward": 0, "next": "joined", "weight": 1},
                            {"reward": 0, "next": "joined", "weight": 2},
                        ]
                    },
                    "b": {"reward": 3, "next": None},
                },
            },
            "joined": {
                "inputs": {},
                "actions": {
                    "a": {"reward": 0, "next": None},
                    "b": {"reward": 4, "next": None},
                },
            },
        },
    }
    env = PolicyEnvironment.from_dict(raw)
    settings = BeamSearchSettings(2, 2, 32, 32)
    report = search_policy_environment(env, settings)
    assert report.best.actions == ("a", "b")
    assert (
        report.best.expected_return
        == float(_exhaustive_value(raw, report.best.actions))
        == 4
    )
    assert report.expanded == 4
    assert report.transition_terms == 6
    first, second = report.rounds[0].expansions
    assert first.live_probability == 0.75
    assert first.expected_return == 2.5
    assert second.status is BranchStatus.TERMINAL
    assert report.rounds[0].frontier == (first.id,)
    assert [item.transition_terms for item in report.rounds[1].expansions] == [1, 1]

    # A rare 100 reward must compete on its expectation rather than its best outcome.
    raw["states"]["s"]["actions"]["a"]["outcomes"][0]["reward"] = 100
    raw["states"]["s"]["actions"]["a"]["outcomes"][1]["weight"] = 100
    risky = search_policy_environment(PolicyEnvironment.from_dict(raw), settings)
    assert risky.best.actions == ("b",)
    assert risky.best.expected_return == 3


def test_seeded_weighted_trees_match_independent_exhaustive_values():
    random = Random(208)
    actions = ("act", "defer", "end")
    state_names = ("x", "y", "z")
    for _ in range(16):
        raw = {
            "schema": "decisiongraph.policy-environment.v2",
            "initial": "x",
            "horizon": 3,
            "discount": random.choice((0, 0.25, 0.5, 1)),
            "states": {
                state: {
                    "inputs": {},
                    "actions": {
                        action: {
                            "outcomes": [
                                {
                                    "reward": random.randint(-6, 7),
                                    "next": random.choice((*state_names, None)),
                                    "weight": random.randint(1, 5),
                                }
                                for _ in range(2)
                            ]
                        }
                        for action in actions
                    },
                }
                for state in state_names
            },
        }
        env = PolicyEnvironment.from_dict(raw)
        settings = BeamSearchSettings(9, 3, 64, 512)
        report = search_policy_environment(env, settings)
        exhaustive = max(
            _exhaustive_value(raw, path) for path in product(actions, repeat=3)
        )
        assert report.best.expected_return == pytest.approx(
            float(exhaustive), abs=1e-13
        )
        assert _exhaustive_value(raw, report.best.actions) == exhaustive
        assert report.stop_reason in {
            SearchStop.DEPTH_LIMIT,
            SearchStop.FRONTIER_EXHAUSTED,
        }
        assert verify_policy_search(env, settings, report.to_dict()) == report


def test_limits_stop_before_partial_expansion_and_keep_bound_record():
    env = PolicyEnvironment.from_dict(_read("service.policy.environment.json"))
    full = BeamSearchSettings(2, 2, 16, 64)
    node_budget = search_policy_environment(env, replace(full, max_expansions=1))
    assert node_budget.expanded == node_budget.transition_terms == 1
    assert node_budget.stop_reason is SearchStop.EXPANSION_LIMIT
    assert node_budget.best.status is BranchStatus.LIVE
    assert node_budget.best.actions == ("allocate",)
    assert node_budget.rounds[0].cutoff.action == "defer"

    uncertain = PolicyEnvironment.from_dict(_read("service.neural.uncertain.json"))
    state_budget = search_policy_environment(
        uncertain, replace(full, max_transition_terms=1)
    )
    assert state_budget.expanded == state_budget.transition_terms == 0
    assert state_budget.stop_reason is SearchStop.TRANSITION_LIMIT
    assert state_budget.rounds[0].cutoff.transition_terms == 2
    assert state_budget.best.actions == ()
    assert state_budget.best.live_probability == 1

    depth_budget = search_policy_environment(env, replace(full, max_depth=1))
    assert depth_budget.stop_reason is SearchStop.DEPTH_LIMIT
    assert depth_budget.best.status is BranchStatus.DEPTH_LIMIT
    assert depth_budget.best.actions == ("defer",)
    assert depth_budget.rounds[0].frontier == ()
    exact_budget = search_policy_environment(
        env, replace(full, max_expansions=6, max_transition_terms=6)
    )
    assert exact_budget.stop_reason is SearchStop.FRONTIER_EXHAUSTED

    interrupted = search_policy_environment(env, replace(full, max_expansions=5))
    assert interrupted.stop_reason is SearchStop.EXPANSION_LIMIT
    assert interrupted.best.status is BranchStatus.TERMINAL
    assert interrupted.best.actions == ("defer", "allocate")


def test_ties_use_action_sequence_and_replay_rejects_frontier_or_value_tampering():
    raw = _read("service.policy.environment.json")
    raw["states"]["request"]["actions"]["allocate"]["reward"] = 0
    env = PolicyEnvironment.from_dict(raw)
    settings = BeamSearchSettings(1, 2, 16, 64)
    result = search_policy_environment(env, settings)
    assert result.rounds[0].frontier == (1,)
    assert result.best.actions == ("allocate", "defer")
    document = result.to_dict()
    tamper = deepcopy(document)
    tamper["rounds"][0]["frontier"] = [2]
    with pytest.raises(ReplayMismatch, match="round 1 differs"):
        verify_policy_search(env, settings, tamper)
    tamper = deepcopy(document)
    tamper["rounds"][1]["expansions"][0]["state_mass_sha256"] = "0" * 64
    with pytest.raises(ReplayMismatch, match="round 2 differs"):
        verify_policy_search(env, settings, tamper)
    tamper = deepcopy(document)
    tamper["summary"]["best"]["expected_return"] = 10
    with pytest.raises(ReplayMismatch, match="summary differs"):
        verify_policy_search(env, settings, tamper)
    with pytest.raises(ReplayMismatch, match="environment or settings identity"):
        verify_policy_search(env, replace(settings, width=2), document)
    with pytest.raises(FormatError, match="search width"):
        BeamSearchSettings(
            width=True, max_depth=2, max_expansions=16, max_transition_terms=64
        )


def test_rare_live_mass_preserves_future_payoff_and_decimal_context():
    stages = 36
    initial = "state0"
    states = {
        f"state{index}": {
            "inputs": {},
            "actions": {
                "advance": {
                    "outcomes": [
                        {"reward": 0, "next": f"state{index + 1}", "weight": 1},
                        {"reward": 0, "next": None, "weight": 2**31 - 1},
                    ]
                }
            },
        }
        for index in range(stages)
    }
    states[f"state{stages}"] = {
        "inputs": {},
        "actions": {"advance": {"reward": 1e308, "next": None}},
    }
    env = PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": initial,
        "horizon": stages + 1,
        "discount": 1,
        "states": states,
    })
    settings = BeamSearchSettings(1, stages + 1, 64, 128)
    result = search_policy_environment(env, settings)
    assert result.best.expected_return == math.ldexp(1e308, -31 * stages)
    assert result.rounds[-2].expansions[0].live_probability == 0
    assert result.rounds[-2].frontier
    assert result.best.status is BranchStatus.TERMINAL
    with localcontext(prec=2):
        assert verify_policy_search(env, settings, result.to_dict()) == result


def test_unrepresentable_expected_return_fails_with_evaluation_error():
    raw = {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "loop",
        "horizon": 2,
        "discount": 1,
        "states": {
            "loop": {
                "inputs": {},
                "actions": {"step": {"reward": 1e308, "next": "loop"}},
            },
        },
    }
    with pytest.raises(EvaluationError, match="expected return is not finite"):
        search_policy_environment(
            PolicyEnvironment.from_dict(raw), BeamSearchSettings(1, 2, 8, 8)
        )
