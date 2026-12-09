import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.policy_batch_checkpoint import PolicyBatchCheckpoint
from decisiongraph.values import FormatError

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from decisiongraph.neural import (
        NeuralActor,
        NeuralOnPolicyManifest,
        PolicyTrainer,
        RolloutReuseSettings,
        clipped_rollout_objective,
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
def manifest_document():
    fixture = (
        Path(__file__).resolve().parents[1]
        / "examples/service.neural-value-baseline.json"
    )
    data = json.loads(fixture.read_text(encoding="utf-8"))
    data["rollout_reuse"] = {"updates": 3, "clip_ratio": 0.2}
    return data


@pytest.fixture
def manifest(manifest_document):
    return NeuralOnPolicyManifest.from_dict(manifest_document)


def _traces(actor, domain):
    policy = domain.bind(actor)
    candidates = [policy.sample(f"episode-{seed}", seed=seed) for seed in range(24)]
    return [
        next(trace for trace in candidates if trace.steps[0].action == choice)
        for choice in actor.spec.actions
    ]


@pytest.mark.parametrize(("bias_shift", "clipped"), [(0.0, 0), (2.0, 2), (-2.0, 0)])
def test_clipped_objective_matches_independent_piecewise_gradient(
    manifest, bias_shift, clipped
):
    domain = manifest.training["offset-training"]
    behavior = NeuralActor(manifest.spec.actor, seed=manifest.spec.seed)
    actor = deepcopy(behavior)
    with torch.no_grad():
        actor.biases[-1][0].add_(bias_shift)
    traces = _traces(behavior, domain)
    actual, metrics = clipped_rollout_objective(
        actor, behavior, domain, traces, clip_ratio=0.2, value_baseline=True
    )
    old = domain.bind(behavior)
    target = domain.bind(actor)
    # Only the first decision has a nonzero advantage. The second has one
    # available action and its payoff is determined by the reached state.
    baseline = 1000.0 + 2 * old.probabilities["request"]["allocate"]
    expected = []
    row_gradient = torch.zeros((1, len(actor.spec.actions)), dtype=torch.float64)
    for trace in traces:
        action = trace.steps[0].action
        weight = (trace.discounted_return - baseline) / len(traces)
        ratio = (
            target.probabilities["request"][action]
            / old.probabilities["request"][action]
        )
        bounded = min(ratio, 1.2) if weight > 0 else max(ratio, 0.8)
        expected.append(weight * bounded)
        if ratio == bounded:
            for column, candidate in enumerate(actor.spec.actions):
                row_gradient[0, column] += (
                    weight
                    * ratio
                    * (
                        (candidate == action)
                        - target.probabilities["request"][candidate]
                    )
                )
    inputs = torch.tensor(
        [actor.spec.encode(domain.environment.states["request"].inputs)],
        dtype=torch.float64,
    )
    reference = torch.autograd.grad(
        actor(inputs), tuple(actor.parameters()), row_gradient
    )
    gradients = torch.autograd.grad(actual, tuple(actor.parameters()))
    assert actual.item() == pytest.approx(math.fsum(expected), abs=1e-12)
    assert metrics.clipped == clipped
    assert metrics.decisions == 4
    for gradient, expected_gradient in zip(gradients, reference, strict=True):
        torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=1e-12)
    assert all(parameter.grad is None for parameter in behavior.parameters())


def test_clipped_objective_rejects_forged_behavior_probability(manifest):
    domain = manifest.training["offset-training"]
    behavior = NeuralActor(manifest.spec.actor, seed=manifest.spec.seed)
    [first, _] = _traces(behavior, domain)
    forged = replace(
        first, steps=(replace(first.steps[0], probability=0.1), *first.steps[1:])
    )
    with pytest.raises(ReplayMismatchError, match="step 1 differs"):
        clipped_rollout_objective(
            deepcopy(behavior), behavior, domain, [forged], clip_ratio=0.2
        )


def test_reuse_updates_one_frozen_batch_and_resumes_exactly(manifest, tmp_path):
    checkpoint = tmp_path / "reused.sqlite3"
    paused = run_neural_on_policy_training(manifest, checkpoint, max_new_jobs=3)
    assert not paused.complete
    assert len(paused.updates) == 9
    assert paused.summary()["reserved_updates"] == 24
    assert (
        verify_neural_on_policy_training(manifest, paused.to_dict()).to_dict()
        == paused.to_dict()
    )
    resumed = run_neural_on_policy_training(manifest, checkpoint)
    direct = run_neural_on_policy_training(manifest, tmp_path / "fresh.sqlite3")
    assert resumed.to_dict() == direct.to_dict()
    assert (
        verify_neural_on_policy_training(manifest, direct.to_dict()).to_dict()
        == direct.to_dict()
    )
    assert direct.complete
    assert direct.actor_checkpoint.completed_steps == 24
    assert sum(item.job.split == "training" for item in direct.observations) == 8
    assert sum(item.clipping.clipped for item in direct.updates) > 0
    for batch_start in range(0, len(direct.updates), 3):
        batch = direct.updates[batch_start : batch_start + 3]
        assert [item.reuse_iteration for item in batch] == [1, 2, 3]
        assert len({item.behavior_fingerprint for item in batch}) == 1
        assert batch[0].clipping.min_log_ratio == batch[0].clipping.max_log_ratio == 0
    single = run_neural_on_policy_training(
        replace(manifest, rollout_reuse=None), tmp_path / "once.sqlite3"
    )
    assert [case.trace.seed for case in direct.observations] == [
        case.trace.seed for case in single.observations
    ]
    assert (
        direct.exact_holdout[1]["expected_return"]
        > single.exact_holdout[1]["expected_return"]
    )


def test_optimizer_reuse_validates_bounds_before_checkpoint_creation(
    manifest, tmp_path, monkeypatch
):
    with pytest.raises(FormatError, match="reuse updates"):
        RolloutReuseSettings(updates=9, clip_ratio=0.2)
    with pytest.raises(FormatError, match="clip ratio"):
        RolloutReuseSettings(updates=2, clip_ratio=1.0)
    monkeypatch.setattr(on_policy_plan, "_MAX_REUSE_DECISIONS", 1)
    checkpoint = tmp_path / "invalid.sqlite3"
    with pytest.raises(FormatError, match="reuse decision budget"):
        run_neural_on_policy_training(manifest, checkpoint)
    assert not checkpoint.exists()


def test_restart_replays_optimizer_passes_after_an_interrupted_batch(
    manifest, tmp_path, monkeypatch
):
    checkpoint = tmp_path / "interrupted.sqlite3"
    apply = PolicyTrainer._train_step

    def interrupt_after_first_pass(self, objective, *, select_weights):
        if self.completed_steps == 1:
            raise RuntimeError("interrupted second optimizer pass")
        return apply(self, objective, select_weights=select_weights)

    with monkeypatch.context() as scoped:
        scoped.setattr(PolicyTrainer, "_train_step", interrupt_after_first_pass)
        with pytest.raises(RuntimeError, match="interrupted second optimizer pass"):
            run_neural_on_policy_training(manifest, checkpoint)
    committed = PolicyBatchCheckpoint(checkpoint, manifest.fingerprint).load()
    assert len(committed) == 1
    resumed = run_neural_on_policy_training(manifest, checkpoint)
    direct = run_neural_on_policy_training(manifest, tmp_path / "fresh.sqlite3")
    assert resumed.observations[0].trace == committed[0]
    assert resumed.to_dict() == direct.to_dict()


def test_cli_reports_clipping_at_partial_and_complete_boundaries(
    manifest_document, tmp_path, capsys
):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_document), encoding="utf-8")
    report = tmp_path / "report.json"
    command = [
        "neural-policy-train",
        str(manifest_path),
        str(tmp_path / "run.sqlite3"),
        str(report),
    ]

    assert main([*command, "--max-new-jobs", "0"]) == 0
    pending = json.loads(capsys.readouterr().out)["rollout_reuse"]
    assert pending["decisions"] == 0
    assert pending["clip_fraction"] is None
    assert pending["min_log_ratio"] is None
    assert main(command) == 0
    summary = json.loads(capsys.readouterr().out)
    assert main(["replay-neural-policy-train", str(manifest_path), str(report)]) == 0
    assert json.loads(capsys.readouterr().out) == summary
    assert summary["rollout_reuse"]["decisions"] == 48
    assert summary["rollout_reuse"]["clipped"] > 0


def test_neural_cli_pairs_holdout_only_after_both_actors_are_observed(
    manifest_document, tmp_path, capsys
):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_document), encoding="utf-8")
    report = tmp_path / "report.json"
    command = [
        "neural-policy-train",
        str(manifest_path),
        str(tmp_path / "run.sqlite3"),
        str(report),
        "--paired-holdout",
    ]
    assert main([*command, "--max-new-jobs", "9"]) == 0
    [partial] = json.loads(capsys.readouterr().out)["paired_holdout"]
    assert partial["paired_episodes"] == 0
    assert partial["baseline_unpaired"] == 1
    assert partial["trained_unpaired"] == 0
    assert partial["exact_return_change"] is None

    assert main(command) == 0
    summary = json.loads(capsys.readouterr().out)
    [paired] = summary["paired_holdout"]
    [baseline, trained] = summary["exact_holdout"]
    assert paired["paired_episodes"] == paired["expected_pairs"] == 1
    assert paired["exact_return_change"] == pytest.approx(
        trained["expected_return"] - baseline["expected_return"]
    )
    assert paired["standard_error"] is None
    assert (
        main([
            "replay-neural-policy-train",
            str(manifest_path),
            str(report),
            "--paired-holdout",
        ])
        == 0
    )
    assert json.loads(capsys.readouterr().out) == summary
