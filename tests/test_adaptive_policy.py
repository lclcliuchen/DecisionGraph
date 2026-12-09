"""Verify finite state-dependent plans against exact local reference oracles."""

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
from random import Random

import pytest

from decisiongraph import adaptive
from decisiongraph.adaptive import (
    AdaptivePolicySettings,
    solve_adaptive_policy,
    verify_adaptive_policy,
)
from decisiongraph.adaptive_rollouts import AdaptiveRolloutPolicy
from decisiongraph.cli import main
from decisiongraph.decision import EvaluationError
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.policy_return_distribution import policy_return_distribution
from decisiongraph.search import BeamSearchSettings, search_policy_environment
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def test_adaptive_policy_cli_writes_and_verifies_report(tmp_path, capsys):
    environment = str(_EXAMPLES / "service.neural.uncertain.json")
    settings = str(_EXAMPLES / "service.policy.adaptive.json")
    report = tmp_path / "policy.json"
    arguments = [environment, settings, str(report)]
    assert main(["policy-solve", *arguments]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["expected_return"] == pytest.approx(0.94)
    assert summary["policy_sha256"] == json.loads(report.read_text())["sha256"]
    assert main(["replay-policy-solve", *arguments]) == 0
    assert json.loads(capsys.readouterr().out) == summary
    assert main(["policy-solve", environment, settings, settings]) == 1
    assert "overwrite input" in capsys.readouterr().err


def _environment(states, *, initial="start", horizon=2, discount=1):
    return {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": initial,
        "horizon": horizon,
        "discount": discount,
        "states": {
            name: {"inputs": {}, "actions": actions} for name, actions in states.items()
        },
    }


def _outcomes(edge):
    outcomes = edge.get("outcomes", [{**edge, "weight": 1}])
    total = sum(item["weight"] for item in outcomes)
    return [
        (Fraction(item["weight"], total), Fraction(item["reward"]), item["next"])
        for item in outcomes
    ]


def _policy_return(raw, policy, effective_depth):
    """Enumerate chance branches under one fully specified finite policy."""
    discount = Fraction(str(raw["discount"]))

    def visit(state, step):
        if state is None or step == effective_depth:
            return Fraction()
        edge = raw["states"][state]["actions"][policy[step, state]]
        return sum(
            probability * (reward + discount * visit(successor, step + 1))
            for probability, reward, successor in _outcomes(edge)
        )

    return visit(raw["initial"], 0)


def _reference_options(raw, effective_depth):
    discount = Fraction(str(raw["discount"]))

    @cache
    def options(state, step):
        available = raw["states"][state]["actions"]
        results = {}
        for action, edges in available.items():
            reward = terminal = truncated = Fraction()
            for probability, immediate, successor in _outcomes(edges):
                if successor is None:
                    future = Fraction(), Fraction(1), Fraction()
                elif step + 1 == effective_depth:
                    future = Fraction(), Fraction(), Fraction(1)
                else:
                    choice = options(successor, step + 1)
                    future = choice[
                        min(choice, key=lambda name: (-choice[name][0], name))
                    ]
                reward += probability * (immediate + discount * future[0])
                terminal += probability * future[1]
                truncated += probability * future[2]
            results[action] = (reward, terminal, truncated)
        return results

    return options


def test_adaptive_masks_prune_unavailable_branches_and_bind_the_sealed_policy():
    raw = _environment(
        {
            "start": {
                "hold": {"reward": 2, "next": "start"},
                "jump": {
                    "outcomes": [
                        {"reward": 80, "next": "bonus", "weight": 1},
                        {"reward": 20, "next": "bonus", "weight": 3},
                    ],
                },
                "stop": {"reward": 1, "next": None},
            },
            "bonus": {
                "hold": {"reward": 8, "next": "bonus"},
                "jump": {"reward": 4, "next": None},
                "stop": {"reward": 6, "next": None},
            },
        },
        horizon=3,
        discount=0.5,
    )
    environment = PolicyEnvironment.from_dict(raw)
    assert (
        solve_adaptive_policy(environment, AdaptivePolicySettings(3, 10, 64)).action(
            "start", 0
        )
        == "jump"
    )
    with pytest.raises(FormatError, match="needs more than"):
        solve_adaptive_policy(environment, AdaptivePolicySettings(3, 3, 6))
    settings = AdaptivePolicySettings(3, 3, 6, (("start", ("stop", "hold")),))
    canonical = settings.to_dict()
    assert canonical["available_actions"] == {"start": ["hold", "stop"]}
    reordered = AdaptivePolicySettings.from_dict({
        **canonical,
        "available_actions": {"start": ["stop", "hold"]},
    })
    assert reordered.fingerprint == settings.fingerprint
    report = solve_adaptive_policy(environment, settings)
    assert report.transition_terms == 6
    assert [(item.step, item.state) for item in report.decisions] == [
        (0, "start"),
        (1, "start"),
        (2, "start"),
    ]
    assert {tuple(row.action for row in item.actions) for item in report.decisions} == {
        ("hold", "stop")
    }
    expected = _policy_return(raw, {(step, "start"): "hold" for step in range(3)}, 3)
    assert expected == Fraction(7, 2)
    assert report.summary()["expected_return"] == float(expected)
    assert report.summary()["truncation_probability"] == 1.0
    assert verify_adaptive_policy(environment, reordered, report.to_dict()) == report

    policy = AdaptiveRolloutPolicy(environment, settings, report.to_dict())
    trace = policy.sample("masked-strategy", seed=19)
    assert [step.action for step in trace.steps] == ["hold", "hold", "hold"]
    assert trace.discounted_return == float(expected)
    policy.verify(trace)

    revised = replace(settings, available_actions=(("start", ("jump", "hold")),))
    with pytest.raises(ReplayMismatch, match="settings identity differs"):
        verify_adaptive_policy(environment, revised, report.to_dict())


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        (["start"], "must map states to action arrays"),
        ({"start": "hold"}, "must be an array"),
        ({"start": []}, "must be nonempty"),
        ({"start": ["hold", "hold"]}, "has duplicate actions"),
    ],
)
def test_adaptive_mask_settings_reject_invalid_shapes(mask, expected):
    raw = AdaptivePolicySettings(1, 1, 1).to_dict()
    assert "available_actions" not in raw
    with pytest.raises(FormatError, match=expected):
        AdaptivePolicySettings.from_dict({**raw, "available_actions": mask})


@pytest.mark.parametrize(
    ("state", "action", "expected"),
    [("alien", "hold", "has unknown state"), ("start", "alien", "has unknown actions")],
)
def test_adaptive_policy_mask_rejects_unknown_names(state, action, expected):
    environment = PolicyEnvironment.from_dict(
        _environment({"start": {"hold": {"reward": 1, "next": None}}})
    )
    settings = AdaptivePolicySettings(2, 2, 2, ((state, (action,)),))
    with pytest.raises(FormatError, match=expected):
        solve_adaptive_policy(environment, settings)


def test_adaptive_step_masks_change_sealed_execution_and_return_risk():
    raw = _environment(
        {
            "start": {
                "hold": {"reward": 2, "next": "start"},
                "stop": {"reward": 1, "next": None},
            },
        },
        horizon=3,
        discount=0.5,
    )
    environment = PolicyEnvironment.from_dict(raw)
    base = AdaptivePolicySettings(3, 3, 6, (("start", ("hold", "stop")),))
    assert "available_actions_by_step" not in base.to_dict()
    scheduled = AdaptivePolicySettings.from_dict({
        **base.to_dict(),
        "available_actions_by_step": {
            "2": {"start": ["stop", "hold"]},
            "1": {"start": ["stop"]},
        },
    })
    assert scheduled.to_dict()["available_actions_by_step"] == {
        "1": {"start": ["stop"]},
        "2": {"start": ["hold", "stop"]},
    }
    assert scheduled.fingerprint != base.fingerprint
    original = solve_adaptive_policy(environment, base)
    plan = solve_adaptive_policy(environment, scheduled)
    assert original.action("start", 1) == "hold"
    assert plan.action("start", 0) == "hold"
    assert plan.action("start", 1) == "stop"
    assert tuple(action.action for action in plan.decision("start", 1).actions) == (
        "stop",
    )
    assert plan.transition_terms == 3
    assert plan.summary()["expected_return"] == float(Fraction(5, 2))
    assert plan.summary()["terminal_probability"] == 1
    policy = AdaptiveRolloutPolicy(environment, scheduled, plan.to_dict())
    trace = policy.sample("scheduled", seed=4)
    assert [turn.action for turn in trace.steps] == ["hold", "stop"]
    assert trace.discounted_return == 2.5
    policy.verify(trace)
    original_policy = AdaptiveRolloutPolicy(environment, base, original.to_dict())
    threshold = Fraction(11, 4)
    assert (
        policy_return_distribution(original_policy).probability_at_or_below(threshold)
        == 0
    )
    assert policy_return_distribution(policy).probability_at_or_below(threshold) == 1
    with pytest.raises(ReplayMismatch, match="settings identity differs"):
        verify_adaptive_policy(environment, base, plan.to_dict())


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({"01": {"start": ["hold"]}}, "canonical zero-based integers"),
        ({"-1": {"start": ["hold"]}}, "canonical zero-based integers"),
        ({"1": ["hold"]}, "must map states to action arrays"),
        ({"1": {"start": []}}, "must be nonempty"),
    ],
)
def test_adaptive_step_masks_validate_serialized_locations(entries, message):
    base = AdaptivePolicySettings(2, 2, 2)
    with pytest.raises(FormatError, match=message):
        AdaptivePolicySettings.from_dict({
            **base.to_dict(),
            "available_actions_by_step": entries,
        })


@pytest.mark.parametrize(
    ("step", "actions", "message"),
    [
        (1, ("hold",), "outside the solved horizon"),
        (0, ("stop",), "actions excluded by its state mask"),
        (0, ("missing",), "has unknown actions"),
    ],
)
def test_adaptive_step_masks_fail_before_any_transition_expansion(
    monkeypatch, step, actions, message
):
    environment = PolicyEnvironment.from_dict(
        _environment(
            {
                "start": {
                    "hold": {"reward": 2, "next": "start"},
                    "stop": {"reward": 0, "next": None},
                },
            },
            horizon=1,
        )
    )
    settings = AdaptivePolicySettings(
        4, 4, 8, (("start", ("hold",)),), ((step, (("start", actions),)),)
    )
    monkeypatch.setattr(
        adaptive, "_reachable", lambda *_: pytest.fail("traversal started")
    )
    with pytest.raises(FormatError, match=message):
        solve_adaptive_policy(environment, settings)


def test_contingent_actions_beat_the_best_open_loop_plan():
    raw = _read("service.neural.uncertain.json")
    environment = PolicyEnvironment.from_dict(raw)
    settings = AdaptivePolicySettings.from_dict(_read("service.policy.adaptive.json"))
    policy = solve_adaptive_policy(environment, settings)
    open_loop = search_policy_environment(environment, BeamSearchSettings(2, 2, 16, 64))
    assert policy.action("request", 0) == "allocate"
    assert policy.action("served", 1) == "defer"
    assert policy.action("waiting", 1) == "allocate"
    assert policy.summary()["state_steps"] == 3
    assert policy.transition_terms == 7

    keys = tuple(product(range(2), sorted(raw["states"])))
    choices = tuple(product(environment.actions, repeat=len(keys)))
    optimum = max(
        _policy_return(raw, dict(zip(keys, plan, strict=True)), 2) for plan in choices
    )
    actual = policy.summary()["expected_return"]
    assert optimum == Fraction(47, 50)
    assert actual == pytest.approx(float(optimum))
    assert actual > open_loop.best.expected_return == 0.8

    packed = json.loads(json.dumps(policy.to_dict()))
    assert verify_adaptive_policy(environment, settings, packed) == policy


def test_same_state_has_separate_actions_at_different_steps():
    raw = _environment({
        "start": {
            "advance": {"reward": 1, "next": "start"},
            "stop": {"reward": 3, "next": None},
        },
        "unreachable": {
            "advance": {"reward": 10, "next": None},
            "stop": {"reward": 50, "next": None},
        },
    })
    environment = PolicyEnvironment.from_dict(raw)
    report = solve_adaptive_policy(environment, AdaptivePolicySettings(2, 2, 4))
    assert report.action("start", 0) == "advance"
    assert report.action("start", 1) == "stop"
    assert report.summary()["expected_return"] == 4
    assert report.summary()["terminal_probability"] == 1
    assert report.summary()["truncation_probability"] == 0
    assert len(report.decisions) == 2
    assert report.transition_terms == 4
    with pytest.raises(FormatError, match="no reachable decision"):
        report.action("unreachable", 1)
    with pytest.raises(FormatError, match="decision step"):
        report.action("start", 2)


def test_terminal_rewards_horizon_and_shared_successors_are_counted_correctly():
    raw = _environment(
        {
            "start": {
                "a": {
                    "outcomes": [
                        {"weight": 1, "reward": 8, "next": None},
                        {"weight": 1, "reward": 1, "next": "start"},
                        {"weight": 2, "reward": 1, "next": "start"},
                    ]
                },
                "b": {"reward": 2, "next": None},
            }
        },
        horizon=4,
        discount=0.5,
    )
    env = PolicyEnvironment.from_dict(raw)
    settings = AdaptivePolicySettings(2, 2, 8)
    policy = solve_adaptive_policy(env, settings)
    assert policy.horizon == 2
    assert [row.step for row in policy.decisions] == [0, 1]
    assert policy.transition_terms == 8
    assert policy.summary()["expected_return"] == 3.78125
    assert policy.summary()["terminal_probability"] == 0.4375
    assert policy.summary()["truncation_probability"] == 0.5625
    last = policy.decision("start", 1).selected
    assert (
        last.expected_return,
        last.terminal_probability,
        last.truncation_probability,
    ) == (2.75, 0.25, 0.75)

    dying = _environment({"start": {"only": {"reward": 8, "next": None}}}, horizon=1024)
    early = solve_adaptive_policy(
        PolicyEnvironment.from_dict(dying), AdaptivePolicySettings(1024, 1, 1)
    )
    assert early.horizon == 1024
    assert len(early.decisions) == 1
    assert early.summary()["terminal_probability"] == 1


def test_fraction_reference_checks_all_reachable_action_values():
    random = Random(209)
    names = ("start", "m", "z")
    actions = ("a", "b", "c")
    for _ in range(20):
        state_map = {
            state: {
                action: {
                    "outcomes": [
                        {
                            "weight": random.randint(1, 5),
                            "reward": random.randint(-8, 9),
                            "next": random.choice((*names, None)),
                        }
                        for _ in range(2)
                    ]
                }
                for action in actions
            }
            for state in names
        }
        raw = _environment(
            state_map, horizon=3, discount=random.choice((0, 0.25, 0.5, 1))
        )
        env = PolicyEnvironment.from_dict(raw)
        settings = AdaptivePolicySettings(3, 9, 54)
        report = solve_adaptive_policy(env, settings)
        oracle = _reference_options(raw, 3)
        for row in report.decisions:
            reference = oracle(row.state, row.step)
            for candidate in row.actions:
                expected = tuple(float(item) for item in reference[candidate.action])
                observed = (
                    candidate.expected_return,
                    candidate.terminal_probability,
                    candidate.truncation_probability,
                )
                assert observed == pytest.approx(expected, abs=1e-12)
            assert reference[row.selected.action][0] == max(
                item[0] for item in reference.values()
            )
        with localcontext(prec=3):
            assert verify_adaptive_policy(env, settings, report.to_dict()) == report


def test_likelihood_underflow_and_sub_ulp_choices_keep_the_right_action():
    stages = 36
    states = {
        f"s{index}": {
            "advance": {
                "outcomes": [
                    {"reward": 0, "next": f"s{index + 1}", "weight": 1},
                    {"reward": 0, "next": None, "weight": 2**31 - 1},
                ]
            },
            "exit": {"reward": 0, "next": None},
        }
        for index in range(stages)
    }
    states[f"s{stages}"] = {
        "advance": {"reward": 1e308, "next": None},
        "exit": {"reward": 0, "next": None},
    }
    env = PolicyEnvironment.from_dict(
        _environment(states, initial="s0", horizon=stages + 1)
    )
    report = solve_adaptive_policy(env, AdaptivePolicySettings(64, 64, 128))
    assert report.summary()["expected_return"] == math.ldexp(1e308, -31 * stages)
    assert all(item.selected.action == "advance" for item in report.decisions)

    raw = _environment(
        {
            "start": {
                "a": {"reward": 2**53, "next": None},
                "z": {
                    "outcomes": [
                        {"weight": 1, "reward": 2**53, "next": None},
                        {"weight": 1, "reward": 2**53 + 2, "next": None},
                    ]
                },
            }
        },
        horizon=1,
    )
    values = solve_adaptive_policy(
        PolicyEnvironment.from_dict(raw), AdaptivePolicySettings(1, 1, 3)
    )
    a, z = values.decisions[0].actions
    assert a.expected_return == z.expected_return
    assert Decimal(z.comparison_value) - Decimal(a.comparison_value) == 1
    assert values.action("start", 0) == "z"

    raw["states"]["start"]["actions"]["z"]["outcomes"][1]["reward"] = 2**53
    tied = solve_adaptive_policy(
        PolicyEnvironment.from_dict(raw), AdaptivePolicySettings(1, 1, 3)
    )
    assert tied.action("start", 0) == "a"


def test_prospective_budgets_reject_before_numeric_work(monkeypatch):
    environment = PolicyEnvironment.from_dict(_read("service.neural.uncertain.json"))
    settings = AdaptivePolicySettings(2, 3, 7)
    assert solve_adaptive_policy(environment, settings).transition_terms == 7

    def unexpected(*_args):
        pytest.fail("numeric backups should follow the resource preflight")

    monkeypatch.setattr(adaptive, "_expect_action", unexpected)
    with pytest.raises(FormatError, match="more than 2 reachable state steps"):
        solve_adaptive_policy(environment, replace(settings, max_state_steps=2))
    with pytest.raises(FormatError, match="more than 6 transition terms"):
        solve_adaptive_policy(environment, replace(settings, max_transition_terms=6))


def test_seal_and_recomputed_evidence_reject_malformed_or_resealed_choices():
    environment = PolicyEnvironment.from_dict(_read("service.neural.uncertain.json"))
    settings = AdaptivePolicySettings(2, 3, 7)
    report = solve_adaptive_policy(environment, settings)
    raw = json.loads(json.dumps(report.to_dict()))
    assert verify_adaptive_policy(environment, settings, raw) == report
    stale = deepcopy(raw)
    stale["decisions"][0]["selected"] = "defer"
    with pytest.raises(ReplayMismatch, match="policy seal differs"):
        verify_adaptive_policy(environment, settings, stale)
    stale.pop("sha256")
    stale["sha256"] = hashlib.sha256(
        json.dumps(stale, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(ReplayMismatch, match="decisions or values differ"):
        verify_adaptive_policy(environment, settings, stale)
    with pytest.raises(
        ReplayMismatch, match="environment or settings identity differs"
    ):
        verify_adaptive_policy(environment, replace(settings, max_depth=1), raw)
    with pytest.raises(FormatError, match="adaptive policy state steps"):
        AdaptivePolicySettings(
            max_depth=1, max_state_steps=True, max_transition_terms=1
        )


def test_overflow_is_reported_instead_of_writing_infinity():
    raw = _environment({"start": {"a": {"reward": 1e308, "next": "start"}}})
    with pytest.raises(EvaluationError, match="return for action 'a' is not finite"):
        solve_adaptive_policy(
            PolicyEnvironment.from_dict(raw), AdaptivePolicySettings(2, 2, 2)
        )
