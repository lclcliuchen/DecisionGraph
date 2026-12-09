import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import decisiongraph
from decisiongraph import EvaluationError, FormatError, PolicyEnvironment, ReplayMismatchError
from decisiongraph.formats import document_hash, encode

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from decisiongraph.neural import (
        ImitationCheckpoint,
        ImitationDataset,
        ImitationSelectionCheckpoint,
        ImitationSelectionSettings,
        ImitationTrainer,
        TrainerSpec,
        ValidatedImitationTrainer,
        masked_weighted_mse,
    )


def settings(seed=13):
    return TrainerSpec.from_dict({
        "schema": "decisiongraph.neural-trainer.v2",
        "seed": seed,
        "learning_rate": 0.025,
        "batch_size": 2,
        "gradient_clip": 1,
        "actor": {
            "schema": "decisiongraph.neural-actor.v2",
            "actions": ["defer", "allocate", "migrate"],
            "features": [{"name": "load", "type": "number", "scale": 2}],
            "hidden": [5, 4],
        },
    })


def make_dataset(rows):
    environment = PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": rows[0][0],
        "horizon": 1,
        "discount": 1,
        "states": {
            name: {
                "inputs": {"load": value},
                "actions": {
                    action: {"reward": 0, "next": None}
                    for action in ("allocate", "defer", "migrate")
                },
            }
            for name, value, _target, _weight in rows
        },
    })
    return environment, ImitationDataset.from_dict({
        "schema": "decisiongraph.neural-demonstrations.v2",
        "cases": [
            {
                "id": name,
                "state": name,
                "environment_sha256": environment.fingerprint,
                "target": target,
                "weight": weight,
            }
            for name, _load, target, weight in rows
        ],
    })


def training_data():
    return make_dataset((
        ("low_a", -3, {"defer": 0.9, "allocate": 0.1}, 1.0),
        ("low_b", -1, {"defer": 0.75, "allocate": 0.05, "migrate": 0.2}, 2.0),
        ("high_a", 1, {"allocate": 0.8, "migrate": 0.2}, 0.5),
        ("high_b", 3, {"allocate": 0.9, "defer": 0.05, "migrate": 0.05}, 3.0),
        ("only", 8, {"migrate": 1.0}, 2.0),
        ("ignored", 9, {"allocate": 0.0, "defer": 1.0}, 0.0),
    ))


def heldout_data():
    return make_dataset((
        ("cold", -2, {"defer": 0.85, "allocate": 0.10, "migrate": 0.05}, 1.0),
        ("warm", 2, {"allocate": 0.9, "defer": 0.04, "migrate": 0.06}, 1.0),
    ))


def selection_runner(options, checkpoint=None, validation=None):
    training_environment, training = training_data()
    validation_environment, default_validation = heldout_data()
    return ValidatedImitationTrainer(
        settings(),
        training,
        [training_environment],
        validation or default_validation,
        [validation_environment],
        options,
        checkpoint=checkpoint,
    )


def reseal(record):
    record["sha256"] = document_hash({
        key: value for key, value in record.items() if key != "sha256"
    })
    return record


def direct_scalar_loss(actor, env, dataset, ids):
    numerator, denominator = [], []
    indexes = {name: index for index, name in enumerate(actor.spec.actions)}
    for case in dataset.cases:
        if case.id not in ids:
            continue
        inputs = actor.spec.encode(env.states[case.state].inputs)
        with torch.no_grad():
            logits = actor(torch.tensor([inputs], dtype=torch.float64))[0].tolist()
        active = [logits[indexes[name]] for name, _ in case.target]
        partials = [math.exp(logit - max(active)) for logit in active]
        mass = math.fsum(partials)
        for value, (_, reference) in zip(partials, case.target, strict=True):
            numerator.append(case.weight * (value / mass - reference) ** 2)
            denominator.append(case.weight)
    return math.fsum(numerator) / math.fsum(denominator)


@pytest.mark.skipif(torch is None, reason="optional PyTorch backend is not installed")
class TestMaskedImitation:
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def one_torch_thread(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        yield
        torch.set_num_threads(previous)

    def test_loss_matches_mse_and_chain_rule_for_vector_and_matrix(self):
        for shape in ((6,), (2, 3)):
            prediction = (
                torch.arange(6, dtype=torch.float64).reshape(shape).requires_grad_()
            )
            target = (
                torch
                .linspace(-1, 1, 6, dtype=torch.float64)
                .reshape(shape)
                .requires_grad_()
            )
            expected = (prediction - target).square().mean()
            actual = masked_weighted_mse(prediction, target)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-14)
            grad = torch.autograd.grad(
                actual * 2.5, (prediction, target), allow_unused=True
            )
            torch.testing.assert_close(grad[0], 5.0 * (prediction - target) / 6)
            assert grad[0].shape == prediction.shape
            assert grad[1] is None

    def test_masked_nonfinite_padding_and_confidence_gradients(self):
        invalid = float("nan")
        prediction = torch.tensor(
            [[1, 3, invalid], [2, invalid, 0], [invalid] * 3],
            dtype=torch.float64,
            requires_grad=True,
        )
        target = torch.tensor(
            [[0, 1, invalid], [4, invalid, 1], [invalid] * 3],
            dtype=torch.float64,
            requires_grad=True,
        )
        weights = torch.tensor([0.5, 2.0, 0.0], dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, False, True], [True] * 3])
        value = masked_weighted_mse(prediction, target, mask=mask, weights=weights)
        assert value.item() == pytest.approx(2.5)
        gradients = torch.autograd.grad(
            value, (prediction, target, weights), allow_unused=True
        )
        torch.testing.assert_close(
            gradients[0],
            torch.tensor(
                [[0.2, 0.4, 0.0], [-1.6, 0.0, -0.8], [0.0] * 3],
                dtype=torch.float64,
            ),
        )
        assert gradients[1:] == (None, None)
        with pytest.raises(FormatError, match="positive weight"):
            masked_weighted_mse(prediction, target, mask=mask, weights=weights * 0)
        with pytest.raises(EvaluationError, match="observed loss values"):
            masked_weighted_mse(prediction, target, weights=weights)

    def test_loss_shape_and_large_weight_normalization(self):
        prediction = torch.tensor([[1, 2], [5, 8]], dtype=torch.float64)
        target = torch.zeros_like(prediction)
        weights = torch.tensor([1e308, 1e308], dtype=torch.float64)
        torch.testing.assert_close(
            masked_weighted_mse(prediction, target, weights=weights),
            prediction.square().mean(),
        )
        weights[1] = 1e-200
        mask = torch.tensor([[False, False], [True, True]])
        torch.testing.assert_close(
            masked_weighted_mse(prediction, target, weights=weights, mask=mask),
            prediction[1].square().mean(),
        )
        with pytest.raises(FormatError, match="same nonempty"):
            masked_weighted_mse(prediction, target[:1])
        with pytest.raises(FormatError, match="dense CPU float64"):
            masked_weighted_mse(prediction.float(), target)
        with pytest.raises(FormatError, match="loss mask"):
            masked_weighted_mse(prediction, target, mask=weights)
        with pytest.raises(FormatError, match="finite and nonnegative"):
            masked_weighted_mse(prediction, target, weights=-weights)

    def test_gradient_report_matches_independent_finite_difference(self):
        environment, data = training_data()
        trainer = ImitationTrainer(settings(), [environment], data)
        report = trainer.gradient_report()
        trainer.verify_gradient_report(json.loads(encode(report)))
        actor = trainer.actor
        assert report["dataset_sha256"] == data.fingerprint
        assert report["actor_sha256"] == actor.fingerprint
        assert len(report["case_ids"]) == 2
        assert not {"only", "ignored"}.intersection(report["case_ids"])
        assert report["loss"] == pytest.approx(
            direct_scalar_loss(actor, environment, data, report["case_ids"])
        )
        parameter = actor.biases[-1]
        name = f"biases.{len(actor.biases) - 1}"
        epsilon = 1e-5
        for index, expected in enumerate(report["gradients"][name]["values"]):
            with torch.no_grad():
                original = parameter[index].item()
                parameter[index] = original + epsilon
                high = direct_scalar_loss(actor, environment, data, report["case_ids"])
                parameter[index] = original - epsilon
                low = direct_scalar_loss(actor, environment, data, report["case_ids"])
                parameter[index] = original
            assert expected == pytest.approx((high - low) / (2 * epsilon), abs=2e-10)
        trainer.verify_gradient_report(report)
        altered = json.loads(encode(report))
        altered["gradients"][name]["values"][0] += 0.1
        altered["sha256"] = document_hash({
            key: value for key, value in altered.items() if key != "sha256"
        })
        with pytest.raises(ReplayMismatchError, match="current training step"):
            trainer.verify_gradient_report(altered)
        assert trainer.step() == report["loss"]
        with pytest.raises(ReplayMismatchError, match="current training step"):
            trainer.verify_gradient_report(report)

    def test_first_update_matches_an_independent_torch_adam_step(self):
        environment, data = training_data()
        spec = settings()
        trainer = ImitationTrainer(spec, [environment], data)
        reference_actor = trainer.checkpoint().actor()
        optimizer = torch.optim.Adam(
            reference_actor.parameters(), lr=spec.learning_rate
        )
        selected = set(trainer.gradient_report()["case_ids"])
        losses, denominator = [], 0.0
        for case in data.cases:
            if case.id not in selected:
                continue
            inputs = spec.actor.encode(environment.states[case.state].inputs)
            support = [spec.actor.actions.index(action) for action, _ in case.target]
            teacher = torch.tensor(
                [value for _, value in case.target], dtype=torch.float64
            )
            logits = reference_actor(torch.tensor([inputs], dtype=torch.float64))[
                0, support
            ]
            predicted = torch.softmax(logits, dim=0)
            losses.append(case.weight * (predicted - teacher).square().sum())
            denominator += case.weight * len(support)
        loss = torch.stack(losses).sum() / denominator
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reference_actor.parameters(), spec.gradient_clip)
        optimizer.step()
        assert trainer.step() == pytest.approx(loss.item(), abs=1e-14)
        for actual, reference in zip(
            trainer.actor.parameters(), reference_actor.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, reference, rtol=0, atol=1e-14)

    def test_checkpoint_resume_and_heldout_are_split_by_encoded_inputs(self, tmp_path):
        environment, data = training_data()
        holdout_environment, heldout = heldout_data()
        initial = ImitationTrainer(settings(), [environment], data)
        reference = ImitationTrainer(settings(), [environment], data)
        before = reference.evaluate_holdout(heldout, [holdout_environment])
        losses = reference.fit(24)
        initial.fit(7)
        path = tmp_path / "imitation.json"
        initial.checkpoint().save(path)
        reverse = data.to_dict()
        reverse["cases"].reverse()
        restored = ImitationTrainer(
            settings(),
            [environment],
            ImitationDataset.from_dict(reverse),
            checkpoint=ImitationCheckpoint.load(path),
        )
        assert restored.fit(17) == losses[7:]
        assert restored.checkpoint().to_dict() == reference.checkpoint().to_dict()
        assert restored.gradient_report() == reference.gradient_report()
        later = restored.evaluate_holdout(heldout, [holdout_environment])
        assert later == reference.evaluate_holdout(heldout, [holdout_environment])
        assert later.mean_squared_error < before.mean_squared_error
        assert later.top_action_agreement == 1
        assert (
            ImitationCheckpoint.load(path).actor().fingerprint
            == initial.actor.fingerprint
        )
        duplicate_env, duplicate = make_dataset((("alias", -3, {"defer": 1.0}, 1.0),))
        with pytest.raises(FormatError, match="share encoded actor inputs"):
            reference.evaluate_holdout(duplicate, [duplicate_env])

    def test_dataset_and_checkpoint_reject_wrong_identity_and_zero_information(self):
        environment, data = training_data()
        trainer = ImitationTrainer(settings(), [environment], data)
        alternate = ImitationTrainer(settings(seed=14), [environment], data)
        assert alternate.actor.fingerprint != trainer.actor.fingerprint
        altered = data.to_dict()
        altered["cases"][0]["weight"] = 42.0
        with pytest.raises(FormatError, match="dataset fingerprint differs"):
            ImitationTrainer(
                settings(),
                [environment],
                ImitationDataset.from_dict(altered),
                checkpoint=trainer.checkpoint(),
            )
        with pytest.raises(FormatError, match="configuration differs"):
            ImitationTrainer(
                settings(seed=14), [environment], data, checkpoint=trainer.checkpoint()
            )
        payload = trainer.checkpoint().to_dict()
        payload["dataset_sha256"] = "0" * 64
        with pytest.raises(FormatError, match="SHA-256 differs"):
            ImitationCheckpoint.from_dict(payload)
        unusable = data.to_dict()
        for case in unusable["cases"]:
            case["weight"] = 0.0
        with pytest.raises(FormatError, match="choice among multiple actions"):
            ImitationTrainer(
                settings(), [environment], ImitationDataset.from_dict(unusable)
            )
        altered["cases"][0]["target"] = {"defer": 0.4}
        with pytest.raises(FormatError, match="sum to one"):
            ImitationDataset.from_dict(altered)

    def test_ties_and_zero_confidence_follow_actor_action_order(self):
        environment, data = make_dataset((
            ("tie", -3, {"defer": 0.5, "allocate": 0.5}, 1.0),
            ("supported", 3, {"allocate": 0.9, "migrate": 0.1}, 3.0),
            ("different", 0, {"defer": 0.05, "migrate": 0.95}, 2.0),
            ("ignored", 2, {"allocate": 1.0, "defer": 0.0}, 0.0),
        ))
        trainer = ImitationTrainer(settings(), [environment], data)
        with torch.no_grad():
            for parameter in trainer.actor.parameters():
                parameter.zero_()
        evaluated = trainer.evaluate()
        assert evaluated.top_action_agreement == pytest.approx(2 / 3)
        assert evaluated.mean_squared_error == pytest.approx(0.1475)

    @pytest.mark.parametrize("weight_values", [(1.0, 3.5), (0.0, 2.0), (1e308, 1e308)])
    def test_masked_loss_propagates_a_scaled_cotangent(self, weight_values):
        initial = [[0.5, 0.2, 9.0], [0.6, 8.0, -0.4]]
        labels = [[0.25, 0.75, 6.0], [0.2, 9.0, 0.8]]
        mask = [[True, True, False], [True, False, True]]
        prediction = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
        scale = -3.25
        loss = masked_weighted_mse(
            prediction,
            torch.tensor(labels, dtype=torch.float64),
            mask=torch.tensor(mask),
            weights=torch.tensor(weight_values, dtype=torch.float64),
        )
        scaled_weights = [weight / max(weight_values) for weight in weight_values]
        denominator = 2 * math.fsum(scaled_weights)
        expected = [
            [
                2 * scale * weight / denominator * (value - target) if allowed else 0.0
                for value, target, allowed in zip(row, targets, observed, strict=True)
            ]
            for row, targets, observed, weight in zip(
                initial, labels, mask, scaled_weights, strict=True
            )
        ]
        (grad,) = torch.autograd.grad(scale * loss, prediction)
        torch.testing.assert_close(
            grad, torch.tensor(expected, dtype=torch.float64), rtol=0, atol=1e-14
        )

    def test_validation_resume_preserves_current_optimizer_and_final_cadence(
        self, tmp_path
    ):
        options = ImitationSelectionSettings(max_steps=14, eval_every=3, patience=24)
        full = selection_runner(options)
        losses = full.fit()
        partial = selection_runner(options)
        assert partial.fit(5) == losses[:5]
        path = tmp_path / "selection.json"
        partial.checkpoint().save(path)
        stored = ImitationSelectionCheckpoint.load(path)
        resumed = selection_runner(options, checkpoint=stored)
        resumed.verify_checkpoint(stored)
        assert resumed.fit() == losses[5:]
        assert resumed.checkpoint().to_dict() == full.checkpoint().to_dict()
        assert resumed.stop_reason == "step_limit"
        assert [point.completed_steps for point in resumed.validation_history] == [
            0,
            3,
            6,
            9,
            12,
            14,
        ]
        best = min(
            resumed.validation_history,
            key=lambda point: (point.mean_squared_error, point.completed_steps),
        )
        assert (
            resumed.selected_checkpoint.neural_checkpoint.completed_steps
            == best.completed_steps
        )

    def test_validation_patience_keeps_the_earliest_selected_actor(self):
        options = ImitationSelectionSettings(
            max_steps=10, eval_every=2, patience=2, min_delta=1.0
        )
        runner = selection_runner(options)
        assert len(runner.fit()) == 4
        assert runner.completed_steps == 4
        assert runner.stop_reason == "patience"
        assert runner.fit() == ()
        result = runner.checkpoint()
        assert result.selected.neural_checkpoint.completed_steps == 0
        assert result.current.actor().fingerprint != result.selected.actor().fingerprint
        runner.verify_checkpoint(result)

    def test_selected_holdout_requires_a_third_split_without_changing_selection(self):
        runner = selection_runner(
            ImitationSelectionSettings(max_steps=8, eval_every=2, patience=4)
        )
        runner.fit()
        before = runner.checkpoint().to_dict()
        environment, third = make_dataset((
            ("fresh", -2.5, {"defer": 0.9, "allocate": 0.1}, 2.0),
        ))
        result = runner.evaluate_selected(third, [environment])
        assert (
            result.actor_fingerprint == runner.selected_checkpoint.actor().fingerprint
        )
        assert result.dataset_fingerprint == third.fingerprint
        assert runner.checkpoint().to_dict() == before
        alias_environment, alias = make_dataset((
            ("alias", -2, {"allocate": 0.7, "defer": 0.3}, 1.0),
        ))
        with pytest.raises(FormatError, match="holdout and validation"):
            runner.evaluate_selected(alias, [alias_environment])

    @pytest.mark.parametrize("forgery", ["intermediate_error", "optimizer_moment"])
    def test_full_replay_rejects_resigned_checkpoint_forgery(self, forgery):
        options = ImitationSelectionSettings(
            max_steps=14, eval_every=3, patience=6, min_delta=1.0
        )
        runner = selection_runner(options)
        runner.fit(5)
        payload = runner.checkpoint().to_dict()
        if forgery == "intermediate_error":
            payload["history"][1]["mean_squared_error"] += 0.02
        else:
            current = payload["current"]
            adam = current["checkpoint"]
            adam["adam_first"]["biases.0"]["values"][0] += 0.01
            reseal(adam)
            reseal(current)
        falsified = ImitationSelectionCheckpoint.from_dict(reseal(payload))
        restored = selection_runner(options, checkpoint=falsified)
        with pytest.raises(ReplayMismatchError, match="deterministic replay"):
            restored.verify_checkpoint(falsified)

    def test_restore_checks_anchor_validation_digest_and_history(self):
        options = ImitationSelectionSettings(
            max_steps=14, eval_every=3, patience=6, min_delta=1.0
        )
        runner = selection_runner(options)
        runner.fit(5)
        checkpoint = runner.checkpoint()
        payload = checkpoint.to_dict()
        payload["history"][0]["mean_squared_error"] += 0.1
        wrong_anchor = ImitationSelectionCheckpoint.from_dict(reseal(payload))
        with pytest.raises(ReplayMismatchError, match="selected checkpoint"):
            selection_runner(options, checkpoint=wrong_anchor)
        payload = checkpoint.to_dict()
        payload["history"][1]["completed_steps"] = 4
        with pytest.raises(FormatError, match="evaluation schedule"):
            ImitationSelectionCheckpoint.from_dict(reseal(payload))
        _, validation = heldout_data()
        altered = validation.to_dict()
        altered["cases"][0]["weight"] = 2.0
        with pytest.raises(FormatError, match="validation fingerprint differs"):
            selection_runner(
                options,
                checkpoint=checkpoint,
                validation=ImitationDataset.from_dict(altered),
            )

    def test_failed_validation_rolls_back_the_optimizer_and_cursor(self, monkeypatch):
        options = ImitationSelectionSettings(max_steps=6, eval_every=2, patience=4)
        runner = selection_runner(options)
        runner.fit(1)
        previous = runner.checkpoint().to_dict()

        def fail(_actor, _step):
            raise EvaluationError("injected validation failure")

        with monkeypatch.context() as patch:
            patch.setattr(runner, "_score", fail)
            with pytest.raises(EvaluationError, match="validation failure"):
                runner.fit(1)
        assert runner.checkpoint().to_dict() == previous
        runner.fit()
        uninterrupted = selection_runner(options)
        uninterrupted.fit()
        assert runner.checkpoint().to_dict() == uninterrupted.checkpoint().to_dict()


def test_cpu_only_base_package_does_not_import_torch():
    script = """
import importlib.abc
import sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ModuleNotFoundError('optional backend', name=fullname)

sys.path.insert(0, sys.argv[1])
sys.meta_path.insert(0, NoTorch())
import decisiongraph
import decisiongraph.cli
assert 'torch' not in sys.modules
"""
    # Use the current interpreter and the fixed import probe above.
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(Path(decisiongraph.__file__).resolve().parents[1])],
        check=True,
        timeout=15,
    )
