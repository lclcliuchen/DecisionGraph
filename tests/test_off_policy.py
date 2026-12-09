"""Check sealed importance estimates against finite rational references."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from decimal import localcontext
from fractions import Fraction
from math import prod
from os import utime
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.off_policy import OffPolicySettings, evaluate_off_policy, verify_off_policy
from decisiongraph.policy import CategoricalPolicy, PolicyEnvironment
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def off_policy_files(tmp_path, capsys):
    behavior = _EXAMPLES / "service.policy.graph.json"
    target = _EXAMPLES / "service.off-policy.target.graph.json"
    environment = _EXAMPLES / "service.neural.uncertain.json"
    settings = _EXAMPLES / "service.off-policy.json"
    trace = tmp_path / "behavior.jsonl"
    report = tmp_path / "evaluation.json"
    assert (
        main([
            "policy-sample",
            str(behavior),
            str(environment),
            str(trace),
            "--count",
            "8",
        ])
        == 0
    )
    options = list(map(str, (behavior, target, environment, trace, settings, report)))
    assert main(["policy-off-policy", *options]) == 0
    capsys.readouterr()
    return trace, report, options


def test_off_policy_cli_reports_same_seal_after_bounded_raw_reformat(
    off_policy_files,
    monkeypatch,
    capsys,
):
    trace, report, options = off_policy_files
    expected = report.read_bytes()
    original = trace.read_bytes()
    old_pin = ("--expected-source-sha256", hashlib.sha256(original).hexdigest())
    rows = original.splitlines()
    budget = max(map(len, rows)) + 16
    monkeypatch.setattr("decisiongraph.policy_trace_source._MAX_TRACE_RECORD_BYTES", budget)
    trace.write_bytes(b"".join(row.ljust(budget) + b"\r\n" for row in rows))
    assert trace.stat().st_size > budget
    for command in ("policy-off-policy", "replay-policy-off-policy"):
        assert main((command, *options, *old_pin)) == 1
        failure = capsys.readouterr()
        assert "source SHA-256 differs from expected digest" in failure.err
        assert not failure.out
        assert report.read_bytes() == expected
    pin = ("--expected-source-sha256", hashlib.sha256(trace.read_bytes()).hexdigest())
    assert main(["policy-off-policy", *options, *pin]) == 0
    assert report.read_bytes() == expected
    assert main(["replay-policy-off-policy", *options, *pin]) == 0
    capsys.readouterr()

    trace.write_bytes(rows[0].ljust(budget + 1) + b"\r\n")
    assert main(["policy-off-policy", *options]) == 1
    assert "policy trace record exceeds" in capsys.readouterr().err
    assert report.read_bytes() == expected

    trace.write_bytes(b"\n".join((rows[0], rows[0])) + b"\n")
    assert main(["policy-off-policy", *options]) == 1
    error = capsys.readouterr().err
    assert f"{trace}:2: duplicate episode ID 'episode-1'" in error
    assert report.read_bytes() == expected


def test_off_policy_cli_rejects_same_size_rewrite_during_behavior_validation(
    off_policy_files,
    monkeypatch,
    capsys,
):
    trace, report, options = off_policy_files
    stable_report = report.read_bytes()
    initial = trace.stat()
    original = trace.read_bytes()
    replacement = original.replace(b'"id":"episode-1"', b'"id":"updated-1"')
    assert original != replacement
    assert len(original) == len(replacement)
    sample = CategoricalPolicy.sample
    changed = False

    def replay(policy, episode_id, *, seed):
        nonlocal changed
        episode = sample(policy, episode_id, seed=seed)
        if not changed:
            trace.write_bytes(replacement)
            utime(trace, ns=(initial.st_atime_ns, initial.st_mtime_ns))
            changed = True
        return episode

    monkeypatch.setattr(CategoricalPolicy, "sample", replay)
    assert main(["policy-off-policy", *options]) == 1
    assert "policy trace source changed during replay" in capsys.readouterr().err
    assert trace.stat().st_size == initial.st_size
    assert trace.stat().st_mtime_ns == initial.st_mtime_ns
    assert report.read_bytes() == stable_report


def _graph(logits):
    return DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": action, "op": "literal", "value": logit}
            for action, logit in logits.items()
        ],
        "outputs": {action: action for action in logits},
    })


def _environment(states, *, horizon=2, discount=0.5):
    return PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "start",
        "horizon": horizon,
        "discount": discount,
        "states": {
            state: {"inputs": {}, "actions": actions}
            for state, actions in states.items()
        },
    })


def _sample(behavior, *, count, first=0):
    return tuple(
        behavior.sample(f"trial-{seed:04d}", seed=seed)
        for seed in range(first, first + count)
    )


def _estimates(report):
    return [
        item.value
        for item in (
            report.estimates.ordinary,
            report.estimates.per_decision,
            report.estimates.weighted,
            report.estimates.weighted_per_decision,
        )
    ]


def _returns_from_samples(episodes, *, ratios, horizon, discount):
    trajectory_weights = []
    trajectories = []
    prefix_weights = [[] for _ in range(horizon)]
    rewards = [[] for _ in range(horizon)]
    for episode in episodes:
        weight = Fraction(1)
        path_return = Fraction()
        for index in range(horizon):
            reward = Fraction()
            if index < len(episode.steps):
                step = episode.steps[index]
                weight *= ratios[step.action]
                reward = Fraction(step.reward) * discount**index
            path_return += reward
            prefix_weights[index].append(weight)
            rewards[index].append(weight * reward)
        trajectory_weights.append(weight)
        trajectories.append(weight * path_return)
    count = len(episodes)
    return (
        sum(trajectories) / count,
        sum(map(sum, rewards)) / count,
        sum(trajectories) / sum(trajectory_weights),
        sum(
            sum(reward) / sum(weights)
            for reward, weights in zip(rewards, prefix_weights, strict=True)
        ),
    )


def _exhaustive_expectations(raw):
    discount = Fraction(str(raw["discount"]))
    target = {"allocate": Fraction(1, 4), "defer": Fraction(3, 4)}
    outcomes = []

    def visit(state, depth, behavior_mass, ratio, rewards, weighted_prefix_reward):
        if state is None or depth == raw["horizon"]:
            outcomes.append((behavior_mass, ratio, rewards, weighted_prefix_reward))
            return
        for name, edge in raw["states"][state]["actions"].items():
            candidates = edge.get("outcomes", [{**edge, "weight": 1}])
            total = sum(candidate["weight"] for candidate in candidates)
            new_ratio = ratio * target[name] / Fraction(1, 2)
            for item in candidates:
                probability = Fraction(1, 2) * Fraction(item["weight"], total)
                reward = discount**depth * item["reward"]
                visit(
                    item["next"],
                    depth + 1,
                    behavior_mass * probability,
                    new_ratio,
                    rewards + reward,
                    weighted_prefix_reward + new_ratio * reward,
                )

    visit(raw["initial"], 0, Fraction(1), Fraction(1), Fraction(), Fraction())
    assert sum(item[0] for item in outcomes) == 1
    assert sum(item[0] * item[1] for item in outcomes) == 1
    expected_trajectory = sum(
        mass * ratio * reward for mass, ratio, reward, _ in outcomes
    )
    expected_per_decision = sum(mass * weighted for mass, _, _, weighted in outcomes)
    return expected_trajectory, expected_per_decision


def test_uncertain_service_matches_fixed_seed_and_exact_expectations():
    raw = _read("service.neural.uncertain.json")
    environment = PolicyEnvironment.from_dict(raw)
    behavior = CategoricalPolicy(
        DecisionGraph.load(_EXAMPLES / "service.policy.graph.json"), environment
    )
    target = CategoricalPolicy(
        DecisionGraph.load(_EXAMPLES / "service.off-policy.target.graph.json"),
        environment,
    )
    settings = OffPolicySettings.from_dict(_read("service.off-policy.json"))
    episodes = _sample(behavior, count=1024, first=30)
    report = evaluate_off_policy(behavior, target, episodes, settings)
    true_ordinary, true_per_decision = _exhaustive_expectations(raw)
    assert true_ordinary == true_per_decision == Fraction(-8, 25)
    assert report.model_expected_return == pytest.approx(float(true_ordinary))
    expected = _returns_from_samples(
        episodes,
        ratios={"allocate": Fraction(1, 2), "defer": Fraction(3, 2)},
        horizon=2,
        discount=Fraction(4, 5),
    )
    assert _estimates(report) == pytest.approx(
        [float(item) for item in expected], abs=1e-12
    )
    assert all(abs(float(item - true_ordinary)) < 0.10 for item in expected)
    raw_weights = [
        prod(Fraction(1 if step.action == "allocate" else 3, 2) for step in item.steps)
        for item in episodes
    ]
    effective_count = sum(raw_weights) ** 2 / sum(weight**2 for weight in raw_weights)
    assert report.trajectory_weights.effective_sample_size == pytest.approx(
        float(effective_count)
    )
    assert report.support.missing_actions == 0

    raw_report = json.loads(json.dumps(report.to_dict()))
    assert (
        verify_off_policy(behavior, target, reversed(episodes), settings, raw_report)
        == report
    )


def test_absorbed_episodes_carry_last_ratio_in_the_weighted_denominator():
    environment = _environment({
        "start": {
            "finish": {"reward": 4, "next": None},
            "wait": {"reward": 2, "next": "later"},
        },
        "later": {
            "finish": {"reward": 6, "next": None},
            "wait": {"reward": 8, "next": "later"},
        },
    })
    behavior = CategoricalPolicy(_graph({"finish": 0, "wait": 0}), environment)
    target = CategoricalPolicy(
        _graph({"finish": 0, "wait": 1.0986122886681098}), environment
    )
    candidates = _sample(behavior, count=16)
    terminated = next(item for item in candidates if len(item.steps) == 1)
    truncated = next(
        item for item in candidates if len(item.steps) == 2 and not item.terminated
    )
    episodes = (terminated, truncated)
    settings = OffPolicySettings(2, 3, 8)
    report = evaluate_off_policy(behavior, target, episodes, settings)
    expected = _returns_from_samples(
        episodes,
        ratios={"finish": Fraction(1, 2), "wait": Fraction(3, 2)},
        horizon=2,
        discount=Fraction(1, 2),
    )
    assert _estimates(report) == pytest.approx([float(item) for item in expected])
    step = report.per_decision[1]
    assert step.observed_at_risk == step.absorbed_episodes == 1
    assert step.live_positive_weights == 1
    assert step.weights.positive == 2
    assert step.weights.max_weight_share == pytest.approx(9 / 11)
    assert step.weights.effective_sample_size == pytest.approx(121 / 85)
    assert (
        report.summary()["terminal_episodes"]
        == report.summary()["truncated_episodes"]
        == 1
    )


def test_missing_policy_support_reports_first_exit_mass_and_withholds_estimates():
    environment = _environment({
        "start": {
            "fast": {"reward": 2, "next": None},
            "slow": {"reward": 0, "next": "rest"},
        },
        "rest": {
            "fast": {"reward": 1, "next": None},
            "slow": {"reward": 7, "next": None},
        },
    })
    behavior = CategoricalPolicy(_graph({"fast": 0, "slow": -1000}), environment)
    target = CategoricalPolicy(_graph({"fast": 0, "slow": 0}), environment)
    report = evaluate_off_policy(
        behavior,
        target,
        _sample(behavior, count=3),
        OffPolicySettings(4, 8, 8, model_reference=True),
    )
    assert report.support.missing_actions == 2
    assert report.support.missing_target_mass == 0.5
    assert [
        (item.step, item.state, item.action) for item in report.support.examples
    ] == [(0, "start", "slow"), (1, "rest", "slow")]
    assert report.support.examples[1].first_missing_log_mass is None
    assert report.trajectory_weights.positive == 3
    assert _estimates(report) == [None] * 4
    assert {item["status"] for item in report.estimates.to_dict().values()} == {
        "missing_policy_support"
    }
    assert report.model_expected_return == 2


def test_zero_final_sample_weight_keeps_ordinary_prefix_information():
    environment = _environment({
        "start": {
            "fast": {"reward": 1, "next": "rest"},
            "slow": {"reward": 4, "next": None},
        },
        "rest": {
            "fast": {"reward": 2, "next": None},
            "slow": {"reward": 7, "next": None},
        },
    })
    behavior = CategoricalPolicy(_graph({"fast": 0, "slow": 0}), environment)
    target = CategoricalPolicy(_graph({"fast": 0, "slow": -1000}), environment)
    one = next(
        item
        for item in _sample(behavior, count=16)
        if tuple(step.action for step in item.steps) == ("fast", "slow")
    )
    report = evaluate_off_policy(behavior, target, [one], OffPolicySettings(2, 4, 8))
    assert report.support.missing_actions == 0
    assert report.trajectory_weights.positive == 0
    assert report.trajectory_weights.effective_sample_size == 0
    assert _estimates(report) == [0, 2, None, None]
    assert report.per_decision[0].weights.positive == 1
    assert report.per_decision[1].weights.positive == 0
    assert report.model_expected_return is None


def test_tiny_importance_weights_retain_normalized_estimates_and_ess():
    length = 512
    environment = _environment(
        {
            "start": {
                "a": {"reward": 1, "next": "start"},
                "b": {"reward": 1, "next": "start"},
            }
        },
        horizon=length,
        discount=1,
    )
    behavior = CategoricalPolicy(_graph({"a": 0, "b": -50}), environment)
    target = CategoricalPolicy(_graph({"a": -10, "b": 0}), environment)
    episodes = _sample(behavior, count=2)
    settings = OffPolicySettings(2, 1024, 1024)
    report = evaluate_off_policy(behavior, target, episodes, settings)
    assert report.support.missing_actions == 0
    assert report.trajectory_weights.effective_sample_size == 2
    assert report.trajectory_weights.max_log_weight < -5000
    assert report.estimates.ordinary.status == "outside_binary64"
    assert report.estimates.ordinary.decimal_value is not None
    assert report.estimates.per_decision.value > 0
    assert (
        report.estimates.weighted.value
        == report.estimates.weighted_per_decision.value
        == length
    )
    with localcontext(prec=4):
        assert (
            verify_off_policy(behavior, target, episodes, settings, report.to_dict())
            == report
        )


def test_large_unweighted_return_reports_decimal_and_keeps_weighted_return():
    environment = _environment(
        {
            "start": {
                "a": {"reward": 1e308, "next": None},
                "b": {"reward": -1, "next": None},
            }
        },
        horizon=1,
    )
    behavior = CategoricalPolicy(_graph({"a": 0, "b": 0}), environment)
    target = CategoricalPolicy(_graph({"a": 0, "b": -1000}), environment)
    episode = next(
        item for item in _sample(behavior, count=16) if item.steps[0].action == "a"
    )
    report = evaluate_off_policy(
        behavior, target, [episode], OffPolicySettings(1, 1, 1)
    )
    assert report.estimates.ordinary.status == "outside_binary64"
    assert report.estimates.per_decision.status == "outside_binary64"
    assert (
        report.estimates.weighted.value
        == report.estimates.weighted_per_decision.value
        == 1e308
    )


def test_limits_replay_tampering_and_duplicates_are_rejected():
    environment = _environment({"start": {"a": {"reward": 1, "next": "start"}}})
    behavior = CategoricalPolicy(_graph({"a": 0}), environment)
    trace, second = _sample(behavior, count=2)
    settings = OffPolicySettings(2, 4, 2)
    valid = evaluate_off_policy(behavior, behavior, [trace, second], settings)
    assert _estimates(valid) == [1.5] * 4

    with pytest.raises(FormatError, match="at least one episode"):
        evaluate_off_policy(behavior, behavior, [], settings)
    with pytest.raises(FormatError, match="unique IDs and seeds"):
        evaluate_off_policy(
            behavior, behavior, [trace, replace(second, id=trace.id)], settings
        )
    with pytest.raises(FormatError, match="unique IDs and seeds"):
        evaluate_off_policy(
            behavior,
            behavior,
            [trace, behavior.sample("same-seed", seed=trace.seed)],
            settings,
        )
    with pytest.raises(FormatError, match="exceeds 1 episodes"):
        evaluate_off_policy(
            behavior, behavior, [trace, second], replace(settings, max_episodes=1)
        )
    with pytest.raises(FormatError, match="exceeds 3 steps"):
        evaluate_off_policy(
            behavior, behavior, [trace, second], replace(settings, max_steps=3)
        )
    with pytest.raises(FormatError, match="support scan exceeds 1 transition terms"):
        evaluate_off_policy(
            behavior, behavior, [trace, second], replace(settings, max_support_terms=1)
        )

    forged = replace(
        trace, steps=(replace(trace.steps[0], probability=True), trace.steps[1])
    )
    with pytest.raises(ReplayMismatchError, match="differs from behavior replay"):
        evaluate_off_policy(behavior, behavior, [forged], settings)
    stale = deepcopy(valid.to_dict())
    stale["summary"]["estimates"]["ordinary"]["value"] = 99
    with pytest.raises(ReplayMismatchError, match="report seal differs"):
        verify_off_policy(behavior, behavior, [trace, second], settings, stale)
    stale.pop("sha256")
    stale["sha256"] = hashlib.sha256(
        json.dumps(stale, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(
        ReplayMismatchError, match="estimates or replay evidence differ"
    ):
        verify_off_policy(behavior, behavior, [trace, second], settings, stale)

    different_env = _environment({"start": {"a": {"reward": 11, "next": None}}})
    different = CategoricalPolicy(_graph({"a": 0}), different_env)
    with pytest.raises(FormatError, match="must use the same environment"):
        evaluate_off_policy(behavior, different, [trace], settings)
