import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash
from decisiongraph.values import FormatError

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from decisiongraph.neural import (
        NeuralActor,
        NeuralOnPolicyManifest,
        NeuralRolloutDomain,
        on_policy_objective,
        on_policy_plan,
        run_neural_on_policy_training,
        verify_neural_on_policy_training,
    )

pytestmark = pytest.mark.skipif(
    torch is None, reason="optional PyTorch backend is not installed"
)


@pytest.fixture(scope="module", autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def configuration():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples/service.neural-value-baseline.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _enumerated_value(policy, name, horizon):
    if name is None or not horizon:
        return 0.0
    environment = policy.environment
    return math.fsum(
        probability
        * edge.probability
        * (
            edge.reward
            + environment.discount
            * _enumerated_value(policy, edge.next_state, horizon - 1)
        )
        for action, probability in policy.probabilities[name].items()
        if probability
        for edge in environment.states[name].actions[action]
    )


def _independent_gradient(actor, policy, traces):
    environment = policy.environment
    offset = {name: index for index, name in enumerate(environment.states)}
    features = torch.tensor(
        [actor.spec.encode(state.inputs) for state in environment.states.values()],
        dtype=torch.float64,
    )
    logits = actor(features)
    gradient = torch.zeros_like(logits)
    scores = []
    for trace in traces:
        for time, step in enumerate(trace.steps):
            sampled = math.fsum(
                environment.discount**index * row.reward
                for index, row in enumerate(trace.steps[time:])
            )
            baseline = _enumerated_value(policy, step.state, environment.horizon - time)
            coefficient = (
                environment.discount**time * (sampled - baseline) / len(traces)
            )
            scores.append(coefficient * math.log(step.probability))
            for column, action in enumerate(actor.spec.actions):
                score = (step.action == action) - policy.probabilities[step.state][
                    action
                ]
                gradient[offset[step.state], column] += coefficient * score
    return math.fsum(scores), torch.autograd.grad(
        logits, tuple(actor.parameters()), gradient
    )


def test_value_baseline_matches_enumeration_with_early_and_truncated_rollouts(
    configuration,
):
    raw = configuration["training"][0]["domain"]["environment"]
    raw["discount"] = 0.8
    raw["states"]["request"]["actions"]["allocate"] = {
        "outcomes": [
            {"weight": 1, "reward": 1000.5, "next": None},
            {"weight": 1, "reward": 1000, "next": "served"},
        ]
    }
    raw["states"]["served"]["actions"]["allocate"]["next"] = "served"
    manifest = NeuralOnPolicyManifest.from_dict(configuration)
    actor = NeuralActor(manifest.spec.actor, seed=manifest.spec.seed)
    domain = manifest.training["offset-training"]
    policy = domain.bind(actor)
    traces = [policy.sample(f"episode-{seed}", seed=seed) for seed in range(24)]
    assert {len(trace.steps) for trace in traces} == {1, 2}
    assert any(not trace.terminated for trace in traces)
    assert policy.probabilities["served"]["defer"] == 0.0

    value = on_policy_objective(actor, domain, traces, value_baseline=True)
    expected, gradient = _independent_gradient(actor, policy, traces)
    assert value.item() == pytest.approx(expected, abs=1e-12)
    for actual, reference in zip(
        torch.autograd.grad(value, tuple(actor.parameters())), gradient, strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=1e-12)


def test_centered_training_improves_the_shifted_reward_counterexample(
    configuration, tmp_path
):
    configuration["trainer"]["seed"] = 23
    manifest = NeuralOnPolicyManifest.from_dict(configuration)
    default = run_neural_on_policy_training(
        replace(manifest, value_baseline=False), tmp_path / "plain.sqlite3"
    )
    centered = run_neural_on_policy_training(manifest, tmp_path / "centered.sqlite3")
    before, trained_default = [row["expected_return"] for row in default.exact_holdout]
    same_before, trained_centered = [
        row["expected_return"] for row in centered.exact_holdout
    ]
    assert before == same_before
    assert trained_default < before < trained_centered
    assert trained_centered > 1.2
    assert [item.trace.seed for item in default.observations] == [
        item.trace.seed for item in centered.observations
    ]
    assert (
        centered.observations[0].trace.steps[0]
        == default.observations[0].trace.steps[0]
    )


def test_centered_run_resumes_before_holdout_and_binds_objective(
    configuration, tmp_path
):
    manifest = NeuralOnPolicyManifest.from_dict(configuration)
    path = tmp_path / "centered.sqlite3"
    paused = run_neural_on_policy_training(manifest, path, max_new_jobs=7)
    assert not paused.complete
    assert len(paused.updates) == 7
    assert paused.exact_holdout == ()
    assert (
        verify_neural_on_policy_training(manifest, paused.to_dict()).to_dict()
        == paused.to_dict()
    )
    resumed = run_neural_on_policy_training(manifest, path)
    direct = run_neural_on_policy_training(manifest, tmp_path / "fresh.sqlite3")
    assert resumed.complete
    assert resumed.to_dict() == direct.to_dict()
    assert resumed.to_dict()["bindings"]["value_baseline"] is True
    with pytest.raises(ReplayMismatchError, match="manifest identity"):
        verify_neural_on_policy_training(
            replace(manifest, value_baseline=False), resumed.to_dict()
        )


def test_value_baseline_checks_type_and_work_budget_before_running(
    configuration, tmp_path, monkeypatch
):
    manifest = NeuralOnPolicyManifest.from_dict(configuration)
    default = replace(manifest, value_baseline=False)
    assert "value_baseline" not in default.bindings()
    configuration["value_baseline"] = 1
    with pytest.raises(FormatError, match="must be a boolean"):
        NeuralOnPolicyManifest.from_dict(configuration)
    monkeypatch.setattr(on_policy_plan, "_MAX_BASELINE_TERMS", 1)
    checkpoint = tmp_path / "unused.sqlite3"
    with pytest.raises(FormatError, match="value baseline budget"):
        run_neural_on_policy_training(manifest, checkpoint)
    assert not checkpoint.exists()


@pytest.mark.parametrize(
    ("masks", "message"),
    [
        ((("missing", ("allocate",)),), "unknown action mask state"),
        (
            (("served", ("allocate",)), ("served", ("defer",))),
            "duplicate action mask state",
        ),
        ((("served", ()),), "nonempty bounded action list"),
        ((("served", ("unknown",)),), "duplicate or unknown actions"),
    ],
)
def test_direct_neural_domain_rejects_invalid_masks(configuration, masks, message):
    manifest = NeuralOnPolicyManifest.from_dict(configuration)
    domain = manifest.training["offset-training"]
    with pytest.raises(FormatError, match=message):
        NeuralRolloutDomain(domain.environment, masks)


def test_direct_neural_domain_keeps_the_legacy_mask_identity(configuration):
    manifest = NeuralOnPolicyManifest.from_dict(configuration)
    expected = manifest.training["offset-training"]
    masks = (
        ("waiting", ("allocate",)),
        ("request", ("defer", "allocate")),
        ("served", ("allocate",)),
    )
    constructed = NeuralRolloutDomain(expected.environment, masks)
    legacy_identity = document_hash({
        "environment_sha256": expected.environment.fingerprint,
        "masks": dict(masks),
    })
    assert constructed.fingerprint == legacy_identity
    actor = NeuralActor(manifest.spec.actor, seed=manifest.spec.seed)
    binding = constructed.bind(actor)
    assert binding.probabilities == expected.bind(actor).probabilities
    assert binding.fingerprint == document_hash([
        "decisiongraph.masked-neural-policy.v2",
        actor.fingerprint,
        legacy_identity,
    ])
