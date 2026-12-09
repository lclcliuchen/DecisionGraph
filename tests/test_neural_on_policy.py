import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph import EvaluationError, FormatError, ReplayMismatchError
from decisiongraph.cli import main
from decisiongraph.policy import PolicyDistribution
from decisiongraph.policy_batch_checkpoint import PolicyBatchCheckpoint

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from decisiongraph.neural import (
        NeuralActor,
        NeuralCheckpoint,
        NeuralOnPolicyManifest,
        NeuralRolloutDomain,
        PolicyTrainer,
        on_policy_objective,
        run_neural_on_policy_training,
        verify_neural_on_policy_training,
    )
    from decisiongraph.neural.on_policy_math import reward_to_go


@pytest.fixture
def raw_manifest():
    path = (
        Path(__file__).resolve().parents[1] / "examples/service.neural-on-policy.json"
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.update(epochs=2, repetitions=2)
    return raw


def independent_score(actor, domain, traces):
    environment = domain.environment
    index = {name: offset for offset, name in enumerate(environment.states)}
    features = torch.tensor(
        [actor.spec.encode(state.inputs) for state in environment.states.values()],
        dtype=torch.float64,
    )
    logits = actor(features)
    cotangents = torch.zeros_like(logits)
    policy = domain.bind(actor)
    values = []
    for trace in traces:
        for time, step in enumerate(trace.steps):
            credit = math.fsum(
                environment.discount**j * future.reward
                for j, future in enumerate(trace.steps[time:])
            )
            weight = environment.discount**time * credit / len(traces)
            values.append(weight * math.log(step.probability))
            for column, action in enumerate(actor.spec.actions):
                derivative = (
                    float(action == step.action)
                    - policy.probabilities[step.state][action]
                )
                cotangents[index[step.state], column] += weight * derivative
    gradient = torch.autograd.grad(logits, tuple(actor.parameters()), cotangents)
    return math.fsum(values), gradient


@pytest.mark.skipif(torch is None, reason="optional PyTorch backend is not installed")
class TestNeuralOnPolicy:
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def one_torch_thread(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        yield
        torch.set_num_threads(previous)

    @pytest.mark.parametrize(
        ("discount", "truncated"), [(0.0, False), (0.8, False), (1.0, True)]
    )
    def test_masked_score_function_and_discounted_credit(
        self, raw_manifest, discount, truncated
    ):
        raw_manifest["trainer"]["actor"]["actions"] = ["hold", "defer", "allocate"]
        raw_domain = raw_manifest["training"][0]["domain"]
        environment = raw_domain["environment"]
        environment["discount"] = discount
        if truncated:
            for state in ("served", "waiting"):
                for outcome in environment["states"][state]["actions"].values():
                    outcome["next"] = state
        manifest = NeuralOnPolicyManifest.from_dict(raw_manifest)
        actor = NeuralActor(manifest.spec.actor, seed=manifest.spec.seed)
        domain = manifest.training["service"]
        policy = domain.bind(actor)
        traces = [policy.sample(f"episode-{seed}", seed=seed) for seed in range(12)]
        assert {len(trace.steps) for trace in traces} == {2}
        assert all(trace.terminated != truncated for trace in traces)
        assert policy.fingerprint != actor.fingerprint
        assert policy.probabilities["request"]["hold"] == 0
        assert policy.probabilities["waiting"]["allocate"] == 1
        assert {trace.steps[0].action for trace in traces} == {"allocate", "defer"}
        for trace in traces:
            returns = tuple(
                math.fsum(
                    discount**index * item.reward
                    for index, item in enumerate(trace.steps[start:])
                )
                for start in range(len(trace.steps))
            )
            assert reward_to_go(trace, discount) == pytest.approx(returns)
        value = on_policy_objective(actor, domain, traces)
        expected_value, expected_gradient = independent_score(actor, domain, traces)
        assert value.item() == pytest.approx(expected_value, abs=1e-14)
        gradient = torch.autograd.grad(value, tuple(actor.parameters()))
        for actual, expected in zip(gradient, expected_gradient, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-14)

    def test_actor_and_mask_bindings_reject_foreign_and_duplicate_rollouts(
        self, raw_manifest
    ):
        manifest = NeuralOnPolicyManifest.from_dict(raw_manifest)
        domain = manifest.training["service"]
        actor = NeuralActor(manifest.spec.actor, seed=manifest.spec.seed)
        trace = domain.bind(actor).sample("trace", seed=7)
        ordinary = NeuralRolloutDomain(domain.environment)
        assert ordinary.bind(actor) == actor.bind(domain.environment)
        with pytest.raises(ReplayMismatchError, match="different graph fingerprint"):
            on_policy_objective(actor, ordinary, [trace])
        with pytest.raises(FormatError, match="unique episode IDs and seeds"):
            on_policy_objective(
                actor, domain, [trace, replace(trace, id="duplicate-seed")]
            )
        with pytest.raises(FormatError, match="nonempty episode batch"):
            on_policy_objective(actor, domain, [])
        damaged = replace(
            trace, steps=(replace(trace.steps[0], reward=7.0), *trace.steps[1:])
        )
        with pytest.raises(ReplayMismatchError, match="step 1 differs"):
            on_policy_objective(actor, domain, [damaged])

    def test_resume_crosses_updates_without_training_on_holdout(
        self, raw_manifest, tmp_path
    ):
        alternate = deepcopy(raw_manifest["training"][0])
        alternate["id"] = "other-service"
        alternate["domain"]["environment"]["discount"] = 0.35
        raw_manifest["training"].append(alternate)
        manifest = NeuralOnPolicyManifest.from_dict(raw_manifest)
        path = tmp_path / "resumed.sqlite3"
        partial = run_neural_on_policy_training(manifest, path, max_new_jobs=3)
        assert not partial.complete
        assert len(partial.updates) == 1
        assert partial.summary()["holdout"] == []
        assert (
            verify_neural_on_policy_training(manifest, partial.to_dict()).to_dict()
            == partial.to_dict()
        )
        resumed = run_neural_on_policy_training(
            manifest, path, workers=2, max_in_flight=2
        )
        direct = run_neural_on_policy_training(manifest, tmp_path / "direct.sqlite3")
        assert resumed.complete
        assert resumed.to_dict() == direct.to_dict()
        assert len(resumed.updates) == resumed.actor_checkpoint.completed_steps == 4
        assert (
            resumed.summary()["committed_episodes"] == manifest.reserved_episodes == 12
        )
        assert len(resumed.exact_holdout) == 2
        assert (
            verify_neural_on_policy_training(manifest, resumed.to_dict()).to_dict()
            == resumed.to_dict()
        )
        training = {
            item.trace.seed
            for item in resumed.observations
            if item.job.split == "training"
        }
        baseline, trained = (
            [item.trace for item in resumed.observations if item.job.policy == name]
            for name in ("baseline", "trained")
        )
        assert [item.seed for item in baseline] == [item.seed for item in trained]
        assert training.isdisjoint(item.seed for item in trained)
        assert baseline[0].graph_fingerprint != trained[0].graph_fingerprint
        bad = deepcopy(resumed.to_dict())
        bad["updates"][0]["sampled_surrogate"] = 10
        with pytest.raises(ReplayMismatchError, match="deterministic replay"):
            verify_neural_on_policy_training(manifest, bad)

    def test_checkpoint_recovers_after_failure_at_update_boundary(
        self, raw_manifest, tmp_path, monkeypatch
    ):
        manifest = NeuralOnPolicyManifest.from_dict(raw_manifest)
        path = tmp_path / "interrupted.sqlite3"

        def fail(*_args, **_kwargs):
            raise EvaluationError("injected optimizer failure")

        with monkeypatch.context() as patch:
            patch.setattr(PolicyTrainer, "_update", fail)
            with pytest.raises(EvaluationError, match="injected optimizer failure"):
                run_neural_on_policy_training(manifest, path)
        committed = PolicyBatchCheckpoint(path, manifest.fingerprint).load()
        assert len(committed) == manifest.repetitions
        resumed = run_neural_on_policy_training(manifest, path)
        direct = run_neural_on_policy_training(manifest, tmp_path / "fresh.sqlite3")
        assert resumed.to_dict() == direct.to_dict()

    def test_live_invalid_rollout_is_rejected_before_append(
        self, raw_manifest, tmp_path, monkeypatch
    ):
        manifest = NeuralOnPolicyManifest.from_dict(raw_manifest)
        path = tmp_path / "bad.sqlite3"
        original = PolicyDistribution.sample
        issued_bad = False

        def sample(policy, episode_id, *, seed):
            nonlocal issued_bad
            episode = original(policy, episode_id, seed=seed)
            if issued_bad:
                return episode
            issued_bad = True
            return replace(episode, discounted_return=episode.discounted_return + 2)

        with monkeypatch.context() as patch:
            patch.setattr(PolicyDistribution, "sample", sample)
            with pytest.raises(ReplayMismatchError, match="discounted return"):
                run_neural_on_policy_training(manifest, path, max_new_jobs=1)
        assert PolicyBatchCheckpoint(path, manifest.fingerprint).load() == ()
        assert (
            run_neural_on_policy_training(manifest, path, max_new_jobs=1).summary()[
                "committed_episodes"
            ]
            == 1
        )

    @pytest.mark.parametrize("actions", [[], ["defer", "defer"], ["missing"]])
    def test_invalid_availability_and_rollout_budget(self, raw_manifest, actions):
        exhausted = deepcopy(raw_manifest)
        exhausted["max_total_steps"] = 1
        with pytest.raises(FormatError, match="fixed rollout budget"):
            NeuralOnPolicyManifest.from_dict(exhausted)
        raw_manifest["training"][0]["domain"]["available_actions"]["request"] = actions
        with pytest.raises(FormatError, match="action mask"):
            NeuralOnPolicyManifest.from_dict(raw_manifest)

    def test_cli_round_trip_keeps_ordinary_actor_checkpoint(
        self, raw_manifest, tmp_path, capsys
    ):
        manifest = tmp_path / "manifest.json"
        checkpoint, report, actor = (
            tmp_path / name for name in ("batch.sqlite3", "report.json", "actor.json")
        )
        manifest.write_text(json.dumps(raw_manifest), encoding="utf-8")
        assert (
            main([
                "neural-policy-train",
                str(manifest),
                str(checkpoint),
                str(report),
                "--actor",
                str(actor),
            ])
            == 0
        )
        forward = json.loads(capsys.readouterr().out)
        assert forward["updates"] == 2
        assert NeuralCheckpoint.load(actor).completed_steps == 2
        assert main(["replay-neural-policy-train", str(manifest), str(report)]) == 0
        assert json.loads(capsys.readouterr().out) == forward
