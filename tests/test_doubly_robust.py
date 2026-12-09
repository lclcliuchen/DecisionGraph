"""Check sequential corrections against exact finite trajectory sums."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from decimal import localcontext
from fractions import Fraction
from functools import cache
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.decision import DecisionGraph
from decisiongraph.doubly_robust import (
    DoublyRobustSettings,
    evaluate_doubly_robust,
    verify_doubly_robust,
)
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.off_policy import OffPolicySettings, evaluate_off_policy
from decisiongraph.policy import CategoricalPolicy, PolicyEnvironment
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def test_cli_verifies_report_and_protects_the_behavior_log(tmp_path, capsys):
    behavior = _EXAMPLES / "service.policy.graph.json"
    target = _EXAMPLES / "service.off-policy.target.graph.json"
    environment = _EXAMPLES / "service.neural.uncertain.json"
    model = _EXAMPLES / "service.doubly-robust.model.json"
    settings = _EXAMPLES / "service.doubly-robust.json"
    trace = tmp_path / "behavior.jsonl"
    report = tmp_path / "evaluation.json"
    sample = list(map(str, (behavior, environment, trace)))
    arguments = list(map(str, (behavior, target, environment, model, trace, settings)))

    assert main(["policy-sample", *sample, "--count", "8", "--seed", "50"]) == 0
    capsys.readouterr()
    original_trace = trace.read_bytes()
    assert main(["policy-doubly-robust", *arguments, str(trace)]) == 1
    assert "output would overwrite input" in capsys.readouterr().err
    assert trace.read_bytes() == original_trace

    assert main(["policy-doubly-robust", *arguments, str(report)]) == 0
    summary = json.loads(capsys.readouterr().out)
    recorded = json.loads(report.read_bytes())
    assert summary["report_sha256"] == recorded["sha256"]
    assert main(["replay-policy-doubly-robust", *arguments, str(report)]) == 0
    assert json.loads(capsys.readouterr().out) == summary

    sealed = report.read_bytes()
    old_pin = ("--expected-source-sha256", hashlib.sha256(original_trace).hexdigest())
    revised = original_trace.replace(b"\n", b"\r\n").removesuffix(b"\r\n")
    trace.write_bytes(revised)
    assert main(["policy-doubly-robust", *arguments, str(report), *old_pin]) == 1
    refused = capsys.readouterr()
    assert "source SHA-256 differs from expected digest" in refused.err
    assert not refused.out
    assert report.read_bytes() == sealed
    pin = ("--expected-source-sha256", hashlib.sha256(revised).hexdigest())
    assert main(["replay-policy-doubly-robust", *arguments, str(report), *pin]) == 0
    assert json.loads(capsys.readouterr().out) == summary
    assert report.read_bytes() == sealed

    recorded["sha256"] = "0" * 64
    report.write_text(json.dumps(recorded), encoding="utf-8")
    assert main(["replay-policy-doubly-robust", *arguments, str(report)]) == 1
    assert "report seal differs" in capsys.readouterr().err


def test_doubly_robust_cli_rejects_retargeted_behavior_trace(
    tmp_path, monkeypatch, capsys
):
    behavior = _EXAMPLES / "service.policy.graph.json"
    target = _EXAMPLES / "service.off-policy.target.graph.json"
    environment = _EXAMPLES / "service.neural.uncertain.json"
    model = _EXAMPLES / "service.doubly-robust.model.json"
    settings = _EXAMPLES / "service.doubly-robust.json"
    original = tmp_path / "original.jsonl"
    substitute = tmp_path / "substitute.jsonl"
    trace = tmp_path / "behavior.jsonl"
    pending = tmp_path / "pending.jsonl"
    report = tmp_path / "evaluation.json"
    for record, seed in ((original, "50"), (substitute, "100")):
        sample = list(map(str, (behavior, environment, record)))
        assert main(["policy-sample", *sample, "--count", "8", "--seed", seed]) == 0
    try:
        trace.symlink_to(original)
        pending.symlink_to(substitute)
    except OSError:
        pytest.skip("filesystem does not support trace symlinks")
    arguments = list(
        map(str, (behavior, target, environment, model, trace, settings, report))
    )
    assert main(["policy-doubly-robust", *arguments]) == 0
    capsys.readouterr()
    current = report.read_bytes()
    original_revision = original.stat()
    replay_sample = CategoricalPolicy.sample
    changed = False

    def replay(policy, episode_id, *, seed):
        nonlocal changed
        episode = replay_sample(policy, episode_id, seed=seed)
        if not changed:
            pending.replace(trace)
            changed = True
        return episode

    monkeypatch.setattr(CategoricalPolicy, "sample", replay)
    assert main(["policy-doubly-robust", *arguments]) == 1
    assert "policy trace source changed during replay" in capsys.readouterr().err
    assert original.stat().st_ctime_ns == original_revision.st_ctime_ns
    assert trace.resolve() == substitute.resolve()
    assert report.read_bytes() == current


def _graph(logits):
    return DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": action, "op": "literal", "value": score}
            for action, score in logits.items()
        ],
        "outputs": {action: action for action in logits},
    })


def _environment(states, *, horizon=3, discount=0.5):
    return {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "start",
        "horizon": horizon,
        "discount": discount,
        "states": {
            state: {"inputs": {}, "actions": actions}
            for state, actions in states.items()
        },
    }


def _branches(document, state, action):
    edge = document["states"][state]["actions"][action]
    outcomes = edge.get("outcomes", [{**edge, "weight": 1}])
    total = sum(item["weight"] for item in outcomes)
    return [
        (Fraction(item["weight"], total), Fraction(item["reward"]), item["next"])
        for item in outcomes
    ]


def _model_oracle(document, target):
    gamma = Fraction(str(document["discount"]))

    @cache
    def action_value(step, state, action):
        return sum(
            probability * (reward + gamma * state_value(step + 1, after))
            for probability, reward, after in _branches(document, state, action)
        )

    @cache
    def state_value(step, state):
        if state is None or step == document["horizon"]:
            return Fraction()
        return sum(
            probability * action_value(step, state, action)
            for action, probability in target.items()
        )

    return state_value, action_value


def _trajectory_oracle(document, action_law):
    """Enumerate all actual trajectories, including terminal and truncated leaves."""

    def advance(state, mass, history):
        if state is None or len(history) == document["horizon"]:
            yield mass, history
            return
        for action, probability in action_law.items():
            for chance, reward, successor in _branches(document, state, action):
                yield from advance(
                    successor,
                    mass * probability * chance,
                    (*history, (state, action, reward, successor)),
                )

    return list(advance(document["initial"], Fraction(1), ()))


def _trace_reference(steps, gamma, ratios, model):
    state_value, action_value = model
    weight = Fraction(1)
    total = Fraction()
    contributions = []
    for index, (state, action, reward, successor) in enumerate(steps):
        weight *= ratios[action]
        factor = gamma**index
        total += factor * reward
        difference = (
            reward
            + gamma * state_value(index + 1, successor)
            - action_value(index, state, action)
        )
        contributions.append(factor * weight * difference)
    return weight * total, contributions, weight


def _sample_reference(episodes, document, ratios, model):
    gamma = Fraction(str(document["discount"]))
    return [
        _trace_reference(
            tuple(
                (step.state, step.action, Fraction(step.reward), step.next_state)
                for step in episode.steps
            ),
            gamma,
            ratios,
            model,
        )
        for episode in episodes
    ]


def _partial_models():
    actual = _environment({
        "start": {
            "a": {
                "outcomes": [
                    {"weight": 1, "reward": 4, "next": None},
                    {"weight": 1, "reward": 2, "next": "mid"},
                ]
            },
            "b": {"reward": -1, "next": "mid"},
        },
        "mid": {"a": {"reward": 3, "next": "late"}, "b": {"reward": 1, "next": None}},
        "late": {"a": {"reward": 2, "next": "late"}, "b": {"reward": -2, "next": None}},
    })
    model = _environment({
        "start": {"a": {"reward": 0, "next": "mid"}, "b": {"reward": 2, "next": None}},
        "mid": {"a": {"reward": 0, "next": None}, "b": {"reward": -1, "next": "late"}},
        "late": {"a": {"reward": 0, "next": None}, "b": {"reward": 4, "next": None}},
    })
    return actual, model


def test_exact_and_wrong_models_match_fraction_oracle_on_unequal_partial_traces():
    actual, wrong = _partial_models()
    env = PolicyEnvironment.from_dict(actual)
    behavior = CategoricalPolicy(_graph({"a": 0, "b": 0}), env)
    target = CategoricalPolicy(_graph({"a": -1.0986122886681098, "b": 0}), env)
    probabilities = {"a": Fraction(1, 4), "b": Fraction(3, 4)}
    ratios = {action: 2 * probability for action, probability in probabilities.items()}
    discount = Fraction(1, 2)

    reference_target = sum(
        mass * sum(discount**idx * row[2] for idx, row in enumerate(history))
        for mass, history in _trajectory_oracle(actual, probabilities)
    )
    behavior_outcomes = _trajectory_oracle(
        actual, dict.fromkeys(probabilities, Fraction(1, 2))
    )
    assert sum(mass for mass, _ in behavior_outcomes) == 1
    episodes = tuple(
        behavior.sample(f"held-{seed:03d}", seed=seed) for seed in range(64)
    )
    assert {len(item.steps) for item in episodes} == {1, 2, 3}
    assert any(not item.terminated for item in episodes)

    settings = DoublyRobustSettings(64, 192, 64, 64, model_reference=True)
    for working in (actual, wrong):
        model = _model_oracle(working, probabilities)
        baseline = model[0](0, actual["initial"])
        expected = baseline + sum(
            mass * sum(_trace_reference(path, discount, ratios, model)[1])
            for mass, path in behavior_outcomes
        )
        assert expected == reference_target
        assert (baseline == reference_target) is (working is actual)

        report = evaluate_doubly_robust(
            behavior, target, PolicyEnvironment.from_dict(working), episodes, settings
        )
        samples = _sample_reference(episodes, actual, ratios, model)
        observed_mean = sum(sum(corrections) for _, corrections, _ in samples) / len(
            samples
        )
        assert report.working_model_baseline.value == pytest.approx(float(baseline))
        assert report.observed_residual_correction.value == pytest.approx(
            float(observed_mean)
        )
        assert report.estimate.value == pytest.approx(float(baseline + observed_mean))
        assert report.ordinary.value == pytest.approx(
            float(sum(ordinary for ordinary, _, _ in samples) / len(samples))
        )
        assert report.model_expected_return == pytest.approx(float(reference_target))
        weights = [item[2] for item in samples]
        assert len(set(weights)) > 1
        assert report.trajectory_weights.effective_sample_size == pytest.approx(
            float(sum(weights) ** 2 / sum(weight**2 for weight in weights))
        )
        for index, evidence in enumerate(report.per_decision):
            expected_step = sum(
                corrections[index]
                for _, corrections, _ in samples
                if index < len(corrections)
            ) / len(samples)
            assert evidence.mean_weighted_residual.value == pytest.approx(
                float(expected_step)
            )
        assert report.per_decision[-1].prefix.absorbed_episodes > 0


def test_weighted_service_discloses_model_bias_and_replays_the_observed_correction():
    raw = _read("service.neural.uncertain.json")
    working = _read("service.doubly-robust.model.json")
    env = PolicyEnvironment.from_dict(raw)
    model = PolicyEnvironment.from_dict(working)
    behavior = CategoricalPolicy(
        DecisionGraph.load(_EXAMPLES / "service.policy.graph.json"), env
    )
    target = CategoricalPolicy(
        DecisionGraph.load(_EXAMPLES / "service.off-policy.target.graph.json"), env
    )
    settings = DoublyRobustSettings.from_dict(_read("service.doubly-robust.json"))
    episodes = tuple(
        behavior.sample(f"held-{seed:04d}", seed=seed) for seed in range(30, 542)
    )
    report = evaluate_doubly_robust(behavior, target, model, episodes, settings)
    baseline_is = evaluate_off_policy(
        behavior, target, episodes, OffPolicySettings(512, 1024, 256)
    )
    assert report.ordinary == baseline_is.estimates.ordinary
    assert report.trajectory_weights == baseline_is.trajectory_weights
    assert report.dataset_fingerprint == baseline_is.dataset_fingerprint
    assert report.model_expected_return == pytest.approx(-0.32)
    assert report.working_model_baseline.value == pytest.approx(0.3375)

    targets = {"allocate": Fraction(1, 4), "defer": Fraction(3, 4)}
    samples = _sample_reference(
        episodes,
        raw,
        {action: 2 * probability for action, probability in targets.items()},
        _model_oracle(working, targets),
    )
    expected = sum(sum(path) for _, path, _ in samples) / len(samples)
    assert report.observed_residual_correction.value == pytest.approx(float(expected))
    assert report.estimate.value == pytest.approx(float(Fraction(27, 80) + expected))
    assert [item.weighted_residual.value for item in report.episodes] == pytest.approx([
        float(sum(item[1])) for item in samples
    ])

    wire = json.loads(json.dumps(report.to_dict()))
    with localcontext(prec=3):
        assert (
            verify_doubly_robust(
                behavior, target, model, reversed(episodes), settings, wire
            )
            == report
        )


def test_structural_support_and_zero_observed_prefix_weights_are_distinct():
    actual = _environment(
        {"start": {"a": {"reward": 3, "next": None}, "b": {"reward": 7, "next": None}}},
        horizon=1,
    )
    env = PolicyEnvironment.from_dict(actual)
    changed = deepcopy(actual)
    changed["states"]["start"]["actions"]["b"]["reward"] = 9
    model = PolicyEnvironment.from_dict(changed)
    behavior = CategoricalPolicy(_graph({"a": 0, "b": -1000}), env)
    target = CategoricalPolicy(_graph({"a": 0, "b": 0}), env)
    settings = DoublyRobustSettings(2, 4, 4, 4, model_reference=True)
    unsupported = evaluate_doubly_robust(
        behavior, target, model, [behavior.sample("structural", seed=0)], settings
    )
    assert unsupported.support.missing_actions == 1
    assert unsupported.support.missing_target_mass == 0.5
    assert (
        unsupported.estimate.status
        == unsupported.ordinary.status
        == "missing_policy_support"
    )
    assert unsupported.model_expected_return == 5
    assert unsupported.working_model_baseline.value == 6
    assert unsupported.observed_residual_correction.value == 0

    new_target = CategoricalPolicy(_graph({"a": -1000, "b": 0}), env)
    sample = target.sample("zero-prefix", seed=1)
    assert sample.steps[0].action == "a"
    zero_prefix = evaluate_doubly_robust(target, new_target, model, [sample], settings)
    assert zero_prefix.support.missing_actions == 0
    assert zero_prefix.summary()["model_only"] is True
    assert zero_prefix.estimate.value == zero_prefix.working_model_baseline.value == 9
    assert (
        zero_prefix.ordinary.value
        == zero_prefix.observed_residual_correction.value
        == 0
    )
    assert zero_prefix.trajectory_weights.effective_sample_size == 0


def test_doubly_robust_limits_contracts_and_tamper_checks():
    actual, working = _partial_models()
    env = PolicyEnvironment.from_dict(actual)
    model = PolicyEnvironment.from_dict(working)
    behavior = CategoricalPolicy(_graph({"a": 0, "b": 0}), env)
    target = CategoricalPolicy(_graph({"a": -1.0986122886681098, "b": 0}), env)
    episodes = tuple(behavior.sample(f"held-{seed}", seed=seed) for seed in range(3))
    settings = DoublyRobustSettings(3, 9, 48, 18)
    report = evaluate_doubly_robust(behavior, target, model, episodes, settings)
    assert report.model_terms == 18
    assert report.model_expected_return is None

    with pytest.raises(FormatError, match="working model requires 18 transition terms"):
        evaluate_doubly_robust(
            behavior, target, model, episodes, replace(settings, max_model_terms=17)
        )
    with pytest.raises(FormatError, match="support scan exceeds"):
        evaluate_doubly_robust(
            behavior, target, model, episodes, replace(settings, max_support_terms=1)
        )
    with pytest.raises(FormatError, match="unique IDs and seeds"):
        evaluate_doubly_robust(
            behavior, target, model, (episodes[0], episodes[0]), settings
        )
    with pytest.raises(ReplayMismatchError, match="differs from behavior replay"):
        evaluate_doubly_robust(
            behavior, target, model, (replace(episodes[0], steps=()),), settings
        )

    invalid = deepcopy(working)
    invalid["horizon"] = 1
    with pytest.raises(FormatError, match="working model must match"):
        evaluate_doubly_robust(
            behavior, target, PolicyEnvironment.from_dict(invalid), episodes, settings
        )
    invalid = deepcopy(working)
    invalid["states"]["start"]["inputs"]["extra"] = 1
    with pytest.raises(FormatError, match="state observations"):
        evaluate_doubly_robust(
            behavior, target, PolicyEnvironment.from_dict(invalid), episodes, settings
        )

    edited = json.loads(json.dumps(report.to_dict()))
    edited["episodes"][0]["residual_sha256"] = "0" * 64
    with pytest.raises(ReplayMismatchError, match="report seal differs"):
        verify_doubly_robust(behavior, target, model, episodes, settings, edited)
    edited.pop("sha256")
    edited["sha256"] = hashlib.sha256(
        json.dumps(edited, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(
        ReplayMismatchError, match="estimates or residual evidence differ"
    ):
        verify_doubly_robust(behavior, target, model, episodes, settings, edited)
    with pytest.raises(ReplayMismatchError, match="working model, or settings differ"):
        verify_doubly_robust(
            behavior, target, env, episodes, settings, report.to_dict()
        )
