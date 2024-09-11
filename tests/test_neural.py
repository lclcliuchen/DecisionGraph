import hashlib
import io
import json
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path

import pytest

from ldp import (
    EvaluationError,
    FormatError,
    PolicyEnvironment,
    PolicyEpisode,
    ReplayMismatch,
)
from ldp.cli import main
from ldp.formats import encode

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from ldp.neural import (
        ActorSpec,
        EnvironmentBatch,
        NeuralActor,
        NeuralCheckpoint,
        PolicyTrainer,
        TrainerSpec,
        evaluate_actor,
    )

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CONFIG = EXAMPLES / "service.neural.trainer.json"
SERVICE = EXAMPLES / "service.policy.environment.json"
UNCERTAIN = EXAMPLES / "service.neural.uncertain.json"


def choice(inputs, positive, reward=1):
    return PolicyEnvironment.from_dict({
        "schema": "ldp.policy-environment.v2",
        "initial": "choice",
        "horizon": 1,
        "discount": 0,
        "states": {
            "choice": {
                "inputs": inputs,
                "actions": {
                    name: {"reward": reward if name == positive else 0, "next": None}
                    for name in ("zero", "one")
                },
            },
        },
    })


def resign(document):
    payload = {key: value for key, value in document.items() if key != "sha256"}
    document["sha256"] = hashlib.sha256(encode(payload).encode("ascii")).hexdigest()


@pytest.mark.skipif(torch is None, reason="optional PyTorch backend is not installed")
class TestNeuralPolicy:
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def single_torch_thread(cls):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        yield
        torch.set_num_threads(previous_threads)

    @pytest.fixture(autouse=True)
    def setup(self):
        self.configuration = json.loads(CONFIG.read_text())
        self.spec = TrainerSpec.from_dict(self.configuration)
        self.raw_environments = [
            json.loads(path.read_text()) for path in (SERVICE, UNCERTAIN)
        ]
        self.environments = [
            PolicyEnvironment.from_dict(item) for item in self.raw_environments
        ]

    def test_batched_values_and_gradients_match_independent_path_enumeration(self):
        documents = deepcopy(self.raw_environments)
        documents[0]["horizon"] = 1
        environments = [PolicyEnvironment.from_dict(item) for item in documents]
        actor = NeuralActor(self.spec.actor, seed=self.spec.seed)
        batch = EnvironmentBatch.compile(actor.spec, environments)

        def logits(load):
            row = [load / 2]
            for index, (weights, biases) in enumerate(
                zip(actor.weights, actor.biases, strict=True)
            ):
                row = [
                    sum(
                        value * weight
                        for value, weight in zip(row, weights[j], strict=True)
                    )
                    + bias
                    for j, bias in enumerate(biases)
                ]
                if index < len(actor.weights) - 1:
                    row = [value.tanh() for value in row]
            return torch.stack(row).softmax(0)

        def enumerate_paths(document, state, remaining, entropy_weight):
            if state is None or not remaining:
                return 0.0
            specification = document["states"][state]
            probabilities = logits(specification["inputs"]["load"])
            contributions = []
            for index, name in enumerate(("allocate", "defer")):
                action = specification["actions"][name]
                outcomes = (
                    action["outcomes"]
                    if "outcomes" in action
                    else [{**action, "weight": 1}]
                )
                total = sum(outcome["weight"] for outcome in outcomes)
                for outcome in outcomes:
                    reward = outcome["reward"] + document["discount"] * enumerate_paths(
                        document,
                        outcome["next"],
                        remaining - 1,
                        entropy_weight,
                    )
                    contributions.append(
                        probabilities[index] * outcome["weight"] / total * reward
                    )
            entropy = -(probabilities * probabilities.log()).sum()
            return sum(contributions) + entropy_weight * entropy

        parameters = tuple(actor.parameters())
        for entropy_weight in (0, 0.15):
            returns = batch.returns(actor, entropy_weight=entropy_weight)
            reference = torch.stack([
                enumerate_paths(
                    document, document["initial"], document["horizon"], entropy_weight
                )
                for document in documents
            ])
            torch.testing.assert_close(returns, reference, atol=1e-14, rtol=1e-13)
            actual = torch.autograd.grad(returns.sum(), parameters)
            expected = torch.autograd.grad(reference.sum(), parameters)
            for actual_gradient, reference_gradient in zip(
                actual, expected, strict=True
            ):
                torch.testing.assert_close(
                    actual_gradient, reference_gradient, atol=1e-14, rtol=1e-13
                )
        assert actor(batch.features).shape == (6, 2)

    def test_neural_optimizer_matches_pytorch_adam_and_uses_private_initialization_rng(
        self,
    ):
        state = torch.random.get_rng_state().clone()
        trainer = PolicyTrainer(self.spec, self.environments)
        reference = NeuralActor(self.spec.actor, seed=self.spec.seed)
        assert torch.equal(state, torch.random.get_rng_state())
        batch = EnvironmentBatch.compile(reference.spec, self.environments)
        optimizer = torch.optim.Adam(
            reference.parameters(),
            lr=self.spec.learning_rate,
            maximize=True,
            foreach=False,
        )
        expected = batch.returns(reference).mean()
        expected.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), self.spec.gradient_clip)
        optimizer.step()
        assert round(abs(trainer.step() - expected.item()), 7) == 0
        for applied, baseline in zip(
            trainer.actor.parameters(), reference.parameters(), strict=True
        ):
            torch.testing.assert_close(applied, baseline, atol=1e-13, rtol=1e-12)

    def test_nonlinear_policy_learns_xor_and_resumes_mid_epoch_exactly(self):
        document = {
            **self.configuration,
            "actor": {
                "schema": "ldp.neural-actor.v2",
                "features": [
                    {"name": name, "type": "boolean"} for name in ("left", "right")
                ],
                "actions": ["one", "zero"],
                "hidden": [8, 8],
            },
            "seed": 17,
            "batch_size": 2,
            "entropy_weight": 0.15,
        }
        spec = TrainerSpec.from_dict(document)
        environments = [
            choice({"left": left, "right": right}, "one" if left != right else "zero")
            for left in (False, True)
            for right in (False, True)
        ]
        uninterrupted = PolicyTrainer(spec, environments)
        before = uninterrupted.evaluate()
        complete = uninterrupted.fit(160)
        first = PolicyTrainer(spec, environments)
        first.fit(23)
        snapshot = first.checkpoint()
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "actor.json"
            snapshot.save(checkpoint)
            first.fit(1)
            loaded = NeuralCheckpoint.load(checkpoint)
            assert loaded.to_dict() == snapshot.to_dict()
            assert loaded.completed_steps == 23
            resumed = PolicyTrainer(
                spec, list(reversed(environments)), checkpoint=loaded
            )
            remaining = resumed.fit(137)
            assert remaining == complete[23:]
            assert (
                resumed.checkpoint().to_dict() == uninterrupted.checkpoint().to_dict()
            )
            result = evaluate_actor(resumed.checkpoint().actor(), environments)
            assert result.mean_return > 0.98
            assert before.mean_return < 0.53
            assert all(value > 0.96 for value in result.returns)

    def test_checkpoint_rejects_tampering_shapes_and_different_training_data(self):
        trainer = PolicyTrainer(self.spec, self.environments)
        trainer.step()
        checkpoint = trainer.checkpoint()
        document = checkpoint.to_dict()
        bad_hash = {**document, "completed_steps": 2}
        with pytest.raises(FormatError, match="SHA-256"):
            NeuralCheckpoint.from_dict(bad_hash)
        wrong_shape = deepcopy(document)
        data = wrong_shape["weights"]["weights.0"]
        data["shape"] = [data["shape"][0], True]
        resign(wrong_shape)
        with pytest.raises(FormatError, match=r"weight.*shape"):
            NeuralCheckpoint.from_dict(wrong_shape)
        bad_moment = deepcopy(document)
        bad_moment["adam_second"]["weights.0"]["values"][0] = -1.0
        resign(bad_moment)
        with pytest.raises(FormatError, match="nonnegative"):
            NeuralCheckpoint.from_dict(bad_moment)
        with pytest.raises(FormatError, match="training environments differ"):
            PolicyTrainer(self.spec, self.environments[:1], checkpoint=checkpoint)
        other = TrainerSpec.from_dict({**self.configuration, "learning_rate": 0.01})
        with pytest.raises(FormatError, match="trainer configuration differs"):
            PolicyTrainer(other, self.environments, checkpoint=checkpoint)

    def test_neural_snapshot_reuses_policy_episode_replay(self):
        trainer = PolicyTrainer(self.spec, self.environments)
        actor = trainer.actor
        distribution = actor.bind(self.environments[1])
        episode = distribution.sample("weighted", seed=1)
        record = PolicyEpisode.from_dict(json.loads(encode(episode.to_dict())))
        reloaded = NeuralCheckpoint.from_dict(trainer.checkpoint().to_dict())
        reloaded.actor().bind(self.environments[1]).verify(record)
        trainer.step()
        with pytest.raises(ReplayMismatch, match="graph fingerprint"):
            actor.bind(self.environments[1]).verify(record)
        # A bound distribution retains the original probabilities and identity.
        distribution.verify(record)
        with pytest.raises(ReplayMismatch, match="environment fingerprint"):
            reloaded.actor().bind(self.environments[0]).verify(record)

    def test_finite_features_logits_and_clipping_at_large_scales(self):
        spec = ActorSpec.from_dict({
            "schema": "ldp.neural-actor.v2",
            "features": [
                {"name": "value", "type": "number", "center": -1e308, "scale": 1e308},
                {"name": "open", "type": "boolean"},
                {"name": "mode", "type": "label", "values": ["cold", "warm"]},
            ],
            "actions": ["zero", "one"],
            "hidden": [4],
        })
        assert spec.encode({"value": 1e308, "open": True, "mode": "warm"}) == (
            2,
            1,
            0,
            1,
        )
        with pytest.raises(FormatError, match="unknown label"):
            spec.encode({"value": 1, "open": True, "mode": "hot"})
        environment = choice(
            {"value": 1, "open": True, "mode": "warm"}, "one", reward=1e300
        )
        batch = EnvironmentBatch.compile(spec, [environment])
        logits = torch.tensor(
            [[-1.7e308, 1.7e308]], dtype=torch.float64, requires_grad=True
        )
        returns = batch.returns_from_logits(logits)
        assert returns.item() == 1e300
        returns.sum().backward()
        assert torch.isfinite(logits.grad).all().item()
        trainer = PolicyTrainer(
            TrainerSpec.from_dict({**self.configuration, "actor": spec.to_dict()}),
            [environment],
        )
        assert 0 < trainer.step() < 1e300
        checkpoint = trainer.checkpoint().to_dict()
        updated_seconds = [
            value
            for record in checkpoint["adam_second"].values()
            for value in record["values"]
        ]
        assert max(updated_seconds) > 0
        assert sum(updated_seconds) <= 0.001000000000001
        risky = TrainerSpec.from_dict({
            **self.configuration,
            "actor": spec.to_dict(),
            "gradient_clip": 1e308,
        })
        attempted = PolicyTrainer(risky, [environment])
        original = attempted.checkpoint().to_dict()
        with pytest.raises(EvaluationError, match=r"Adam update.*not finite"):
            attempted.step()
        assert attempted.checkpoint().to_dict() == original

    def test_cli_train_resume_evaluate_sample_replay_and_protect_input(self):
        def invoke(*arguments):
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                result = main(list(map(str, arguments)))
            return (
                result,
                json.loads(stdout.getvalue()) if result == 0 else None,
                stderr.getvalue(),
            )

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "actor.json"
            trace = Path(temporary) / "episodes.jsonl"
            status, first, error = invoke(
                "neural-train",
                CONFIG,
                checkpoint,
                SERVICE,
                UNCERTAIN,
                "--steps",
                20,
                "--checkpoint-every",
                8,
            )
            assert (status, error) == (0, "")
            assert first["completed_steps"] == 20
            status, second, error = invoke(
                "neural-train",
                CONFIG,
                checkpoint,
                UNCERTAIN,
                SERVICE,
                "--steps",
                60,
                "--resume",
                checkpoint,
            )
            assert (status, error) == (0, "")
            assert second["baseline"] == first["final"]
            assert second["final"]["mean_return"] > 1.16
            assert second["completed_steps"] == 80
            status, deployed, error = invoke(
                "neural-evaluate", checkpoint, SERVICE, UNCERTAIN
            )
            assert (status, error) == (0, "")
            assert deployed["mean_return"] == second["final"]["mean_return"]
            assert invoke(
                "neural-sample", checkpoint, UNCERTAIN, trace, "--count", 12
            ) == (0, {"written": 12}, "")
            assert invoke("replay-neural", checkpoint, UNCERTAIN, trace) == (
                0,
                {"verified": 12},
                "",
            )
            status, _, error = invoke(
                "neural-sample", checkpoint, UNCERTAIN, checkpoint
            )
            assert status == 1
            assert "overwrite input" in error
            assert NeuralCheckpoint.load(checkpoint).completed_steps == 80
