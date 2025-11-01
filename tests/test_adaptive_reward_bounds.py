from fractions import Fraction
from itertools import product

import pytest

from ldp.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from ldp.adaptive_reward_bounds import adaptive_reward_bounds
from ldp.adaptive_rollouts import AdaptiveRolloutPolicy
from ldp.experiment import ReplayMismatch
from ldp.policy import PolicyEnvironment
from ldp.values import FormatError


def _environment(discount=0.5):
    return PolicyEnvironment.from_dict({
        "schema": "ldp.policy-environment.v2",
        "initial": "loop",
        "horizon": 4,
        "discount": discount,
        "states": {
            "loop": {
                "inputs": {},
                "actions": {
                    "collect": {
                        "outcomes": [
                            {"reward": 1, "next": "loop", "weight": 1},
                            {"reward": 2, "next": None, "weight": 1},
                        ]
                    },
                    "stop": {"reward": 1, "next": None},
                },
            },
        },
    })


def _plans(environment, depth=3):
    baseline = AdaptivePolicySettings(depth, 8, 32)
    candidate = AdaptivePolicySettings(
        depth, 8, 32, available_actions_by_step=((1, (("loop", ("stop",)),)),)
    )
    return tuple(
        AdaptiveRolloutPolicy(
            environment, item, solve_adaptive_policy(environment, item).to_dict()
        )
        for item in (baseline, candidate)
    )


def _path_mean(actions, rewards, step=0):
    if step == len(actions):
        return Fraction(0)
    if actions[step] == "stop":
        return rewards[2]
    continued = rewards[0] + Fraction(1, 2) * _path_mean(actions, rewards, step + 1)
    return (continued + rewards[1]) / 2


def test_reward_bounds_match_independent_shared_reward_corners():
    baseline, candidate = _plans(_environment())
    before = tuple(baseline.plan.action("loop", step) for step in range(3))
    after = tuple(candidate.plan.action("loop", step) for step in range(2))
    assert before == ("collect", "collect", "collect")
    assert after == ("collect", "stop")

    radius = Fraction(1, 2)
    report = adaptive_reward_bounds(baseline, candidate, reward_radius=radius)
    assert report["baseline_policy_sha256"] == baseline.fingerprint
    assert report["candidate_policy_sha256"] == candidate.fingerprint
    assert report["state_steps"] == 5
    assert report["transition_terms"] == 9

    nominal_rewards = (Fraction(1), Fraction(2), Fraction(1))
    nominal = _path_mean(after, nominal_rewards) - _path_mean(before, nominal_rewards)
    changes = []
    for corner in product((-radius, radius), repeat=3):
        rewards = tuple(
            value + change
            for value, change in zip(nominal_rewards, corner, strict=True)
        )
        changes.append(_path_mean(after, rewards) - _path_mean(before, rewards))
    assert nominal == Fraction(-7, 32)
    assert report["nominal_expected_change"] == str(nominal)
    assert report["lower_expected_change"] == str(min(changes)) == "-1/2"
    assert report["upper_expected_change"] == str(max(changes)) == "1/16"
    assert report["absolute_coefficient_sum"] == "9/16"
    assert [row["discounted_visit_change"] for row in report["coefficients"]] == [
        "-5/32",
        "-5/32",
        "1/4",
    ]
    assert [(row["action"], row["outcome"]) for row in report["coefficients"]] == [
        ("collect", 0),
        ("collect", 1),
        ("stop", 0),
    ]
    reversed_report = adaptive_reward_bounds(candidate, baseline, reward_radius=radius)
    assert Fraction(reversed_report["lower_expected_change"]) == -max(changes)
    assert Fraction(reversed_report["upper_expected_change"]) == -min(changes)


def test_reward_bounds_cancel_shared_paths_and_ignore_zero_discount_tail():
    baseline, candidate = _plans(_environment())
    shared = adaptive_reward_bounds(baseline, baseline, reward_radius=7)
    assert shared["coefficients"] == []
    assert shared["absolute_coefficient_sum"] == shared["lower_expected_change"] == "0"
    zero_radius = adaptive_reward_bounds(baseline, candidate, reward_radius=0)
    assert (
        zero_radius["lower_expected_change"]
        == zero_radius["upper_expected_change"]
        == "-7/32"
    )

    baseline, candidate = _plans(_environment(discount=0.0))
    result = adaptive_reward_bounds(baseline, candidate, reward_radius=7)
    assert result["horizon"] == 3
    assert result["state_steps"] == 2
    assert result["transition_terms"] == 4
    assert result["coefficients"] == []
    assert result["nominal_expected_change"] == result["upper_expected_change"] == "0"


def test_reward_bounds_reject_invalid_pairs_radii_and_work_limits():
    environment = _environment()
    baseline, candidate = _plans(environment)
    shorter, _ = _plans(environment, depth=2)
    changed, _ = _plans(_environment(discount=1.0))
    with pytest.raises(ReplayMismatch, match="different effective horizons"):
        adaptive_reward_bounds(baseline, shorter, reward_radius=0)
    with pytest.raises(ReplayMismatch, match="different environment fingerprints"):
        adaptive_reward_bounds(baseline, changed, reward_radius=0)
    with pytest.raises(FormatError, match="reward radius must be nonnegative"):
        adaptive_reward_bounds(baseline, candidate, reward_radius=-1)
    for bad in (True, float("inf"), float("nan")):
        with pytest.raises(FormatError, match="reward radius must be a finite number"):
            adaptive_reward_bounds(baseline, candidate, reward_radius=bad)
    with pytest.raises(FormatError, match="exceed the state step limit"):
        adaptive_reward_bounds(baseline, candidate, reward_radius=0, max_state_steps=4)
    with pytest.raises(FormatError, match="exceed the transition term limit"):
        adaptive_reward_bounds(
            baseline, candidate, reward_radius=0, max_transition_terms=8
        )


def test_reward_bounds_limit_fraction_field_and_serialized_record_sizes(monkeypatch):
    baseline, candidate = _plans(_environment())
    with monkeypatch.context() as patch:
        patch.setattr("ldp.adaptive_reward_bounds._MAX_RATIONAL_BITS", 4)
        with pytest.raises(FormatError, match="4-bit rational limit"):
            adaptive_reward_bounds(baseline, candidate, reward_radius=Fraction(1, 2))
    with monkeypatch.context() as patch:
        patch.setattr("ldp.adaptive_reward_bounds._MAX_REWARD_FIELDS", 1)
        with pytest.raises(FormatError, match="exceed 1 reward fields"):
            adaptive_reward_bounds(baseline, candidate, reward_radius=0)
    monkeypatch.setattr("ldp.adaptive_reward_bounds._MAX_ROW_BYTES", 1)
    with pytest.raises(FormatError, match="coefficient rows exceed 1 bytes"):
        adaptive_reward_bounds(baseline, candidate, reward_radius=0)
