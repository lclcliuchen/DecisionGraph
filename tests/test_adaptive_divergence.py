from fractions import Fraction

import pytest

from ldp.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from ldp.adaptive_divergence import adaptive_action_divergence
from ldp.adaptive_rollouts import AdaptiveRolloutPolicy
from ldp.experiment import ReplayMismatch
from ldp.policy import PolicyEnvironment
from ldp.values import FormatError


def _environment(discount=0.0):
    def branch(weight, destination):
        return {"reward": 1, "next": destination, "weight": weight}

    def choice(*outcomes):
        return {
            "advance": {"outcomes": list(outcomes)},
            "stop": {"reward": -1, "next": None},
        }

    return PolicyEnvironment.from_dict({
        "schema": "ldp.policy-environment.v2",
        "initial": "source",
        "horizon": 4,
        "discount": discount,
        "states": {
            "source": {
                "inputs": {},
                "actions": choice(
                    branch(6, "stable"),
                    branch(1, "stable"),
                    branch(1, "rare"),
                    branch(8, None),
                ),
            },
            "stable": {
                "inputs": {},
                "actions": choice(branch(1, "stable"), branch(1, None)),
            },
            "rare": {"inputs": {}, "actions": choice(branch(1, "stable"))},
        },
    })


def _policy(environment, *, depth=3, schedule=()):
    settings = AdaptivePolicySettings(depth, 16, 64, available_actions_by_step=schedule)
    return AdaptiveRolloutPolicy(
        environment, settings, solve_adaptive_policy(environment, settings).to_dict()
    )


@pytest.fixture
def plans():
    environment = _environment()
    baseline = _policy(environment)
    candidate = _policy(environment, schedule=((1, (("rare", ("stop",)),)),))
    return baseline, candidate


def test_adaptive_divergence_finds_a_rare_change_without_a_sampled_witness(plans):
    baseline, candidate = plans
    for seed in (0, 3, 4, 5):
        first = baseline.sample("trial", seed=seed)
        second = candidate.sample("trial", seed=seed)
        assert first.steps == second.steps

    result = adaptive_action_divergence(baseline, candidate)
    assert result["baseline_policy_sha256"] == baseline.fingerprint
    assert result["candidate_policy_sha256"] == candidate.fingerprint
    assert result["environment_sha256"] == baseline.environment.fingerprint
    assert result["horizon"] == 3
    assert result["state_steps"] == 4
    assert result["transition_terms"] == 8
    assert result["first_differences"] == [
        {
            "state": "rare",
            "step": 1,
            "baseline_action": "advance",
            "candidate_action": "stop",
            "probability": "1/16",
        }
    ]

    # Independently enumerate the complete common prefixes, keeping both hidden
    # arrivals at the stable state and counting terminal outcomes at the last step.
    stable_prefixes = [
        (weight * probability, ending)
        for weight in (Fraction(6, 16), Fraction(1, 16))
        for probability, ending in (
            (Fraction(1, 2), "terminal"),
            (Fraction(1, 4), "terminal"),
            (Fraction(1, 4), "horizon_cutoff"),
        )
    ]
    prefixes = [
        (Fraction(8, 16), "terminal"),
        (Fraction(1, 16), "divergence"),
        *stable_prefixes,
    ]
    fields = {
        "terminal": "equal_action_terminal_probability",
        "horizon_cutoff": "equal_action_horizon_cutoff_probability",
        "divergence": "divergence_probability",
    }
    for ending, field in fields.items():
        assert Fraction(result[field]) == sum(
            mass for mass, end in prefixes if end == ending
        )
    assert sum(Fraction(result[field]) for field in fields.values()) == 1

    reversed_order = adaptive_action_divergence(candidate, baseline)
    assert reversed_order["divergence_probability"] == result["divergence_probability"]
    assert reversed_order["first_differences"][0]["baseline_action"] == "stop"


def test_adaptive_divergence_handles_equal_and_immediately_different_plans(plans):
    baseline, _ = plans
    equal = adaptive_action_divergence(baseline, baseline)
    assert equal["divergence_probability"] == "0"
    assert equal["first_differences"] == []
    assert equal["equal_action_terminal_probability"] == "55/64"
    assert equal["equal_action_horizon_cutoff_probability"] == "9/64"
    assert equal["transition_terms"] == 9

    immediate = _policy(baseline.environment, schedule=((0, (("source", ("stop",)),)),))
    changed = adaptive_action_divergence(
        baseline, immediate, max_state_steps=1, max_transition_terms=1
    )
    assert changed["divergence_probability"] == "1"
    assert changed["first_differences"][0]["step"] == 0
    assert changed["state_steps"] == 1
    assert changed["transition_terms"] == 0
    assert changed["equal_action_terminal_probability"] == "0"
    assert changed["equal_action_horizon_cutoff_probability"] == "0"


def test_adaptive_divergence_checks_environment_horizon_and_work_limits(plans):
    baseline, candidate = plans
    with pytest.raises(ReplayMismatch, match="different effective horizons"):
        adaptive_action_divergence(baseline, _policy(baseline.environment, depth=2))
    with pytest.raises(ReplayMismatch, match="different environment fingerprints"):
        adaptive_action_divergence(baseline, _policy(_environment(discount=1.0)))
    assert (
        adaptive_action_divergence(
            baseline, candidate, max_state_steps=4, max_transition_terms=8
        )["divergence_probability"]
        == "1/16"
    )
    with pytest.raises(FormatError, match="exceeds the state step limit"):
        adaptive_action_divergence(baseline, candidate, max_state_steps=3)
    with pytest.raises(FormatError, match="exceeds the transition term limit"):
        adaptive_action_divergence(baseline, candidate, max_transition_terms=7)


def test_adaptive_divergence_bounds_exact_mass_and_report_rows(plans, monkeypatch):
    baseline, candidate = plans
    with monkeypatch.context() as patch:
        patch.setattr("ldp.adaptive_divergence._MAX_MASS_BITS", 4)
        with pytest.raises(FormatError, match="4-bit mass limit"):
            adaptive_action_divergence(baseline, candidate)
    monkeypatch.setattr("ldp.adaptive_divergence._MAX_ROW_BYTES", 1)
    with pytest.raises(FormatError, match="divergence rows exceed 1 bytes"):
        adaptive_action_divergence(baseline, candidate)
