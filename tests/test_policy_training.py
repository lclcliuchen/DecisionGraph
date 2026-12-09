import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from decisiongraph import (
    CategoricalPolicy,
    EvaluationError,
    FormatError,
    PolicyTrainingManifest,
    ReplayMismatch,
    run_policy_training,
    verify_policy_training,
)
from decisiongraph.cli import main
from decisiongraph.formats import encode
from decisiongraph.policy_batch_checkpoint import PolicyBatchCheckpoint
from decisiongraph.policy_training_math import clip_gradient

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/service.policy-training.json"


@pytest.fixture
def raw():
    return json.loads(EXAMPLE.read_text())


def _bandit(*, log_domain=False):
    nodes = [
        {"id": "theta", "op": "literal", "value": 1e-8 if log_domain else 0},
        {"id": "zero", "op": "literal", "value": 0},
    ]
    if log_domain:
        nodes.append({"id": "score", "op": "log", "args": ["theta"]})
    graph = {
        "schema": "decisiongraph.graph.v2",
        "nodes": nodes,
        "outputs": {"choose": "score" if log_domain else "theta", "wait": "zero"},
    }
    left, right = (-1, 1) if log_domain else (2, 0)
    environment = {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "start",
        "horizon": 1,
        "discount": 1,
        "states": {
            "start": {
                "inputs": {},
                "actions": {
                    "choose": {"reward": left, "next": None},
                    "wait": {"reward": right, "next": None},
                },
            }
        },
    }
    holdout = deepcopy(environment)
    holdout["states"]["start"]["actions"]["choose"]["reward"] += 2
    return {
        "schema": "decisiongraph.policy-training.v2",
        "graph": graph,
        "parameters": ["theta"],
        "training": [{"id": "training", "environment": environment}],
        "holdout": [{"id": "holdout", "environment": holdout}],
        "seed": 4,
        "epochs": 1,
        "repetitions": 4,
        "max_total_steps": 12,
        "learning_rate": 1e6 if log_domain else 0.5,
        "max_gradient_norm": 0.2,
        "value_baseline": True,
    }


@pytest.mark.parametrize("value_baseline", [False, True])
def test_bandit_matches_closed_form_clipped_score_gradient(tmp_path, value_baseline):
    plan = PolicyTrainingManifest.from_dict({
        **_bandit(),
        "value_baseline": value_baseline,
    })
    report = run_policy_training(plan, tmp_path / "bandit.sqlite")
    (update,) = report.updates
    # With V=1 both actions contribute 1/2. Without V, choose contributes 1.
    chosen = sum(
        item.trace.steps[0].action == "choose"
        for item in report.observations
        if item.job.split == "training"
    )
    expected = 0.5 if value_baseline else chosen / 4
    assert expected > 0.2
    assert update.gradient == {"theta": expected}
    assert update.gradient_norm == expected
    assert update.applied_gradient == {"theta": 0.2}
    assert update.parameters == {"theta": 0.1}
    assert update.step_size == 0.5
    assert update.status == "updated"
    assert verify_policy_training(plan, report.to_dict()) == report
    assert report.summary()["trained_epochs"] == 1


def test_invalid_domain_update_keeps_original_and_stationary_gradient_is_explicit(
    tmp_path,
):
    invalid = PolicyTrainingManifest.from_dict(_bandit(log_domain=True))
    attempted = run_policy_training(invalid, tmp_path / "invalid.sqlite").updates[0]
    assert attempted.gradient["theta"] < 0
    assert attempted.status == "invalid_step"
    assert attempted.step_size is None
    assert attempted.before == attempted.after == invalid.graph.fingerprint

    unchanged = _bandit()
    unchanged["training"][0]["environment"]["states"]["start"]["actions"]["choose"][
        "reward"
    ] = 0
    prior = PolicyTrainingManifest.from_dict(unchanged)
    result = run_policy_training(prior, tmp_path / "stationary.sqlite").updates[0]
    assert result.status == "stationary"
    assert result.parameters == {"theta": 0}
    assert result.gradient_norm == 0
    assert result.before == result.after


def test_domain_backtracking_replays_a_smaller_valid_update(tmp_path):
    manifest = PolicyTrainingManifest.from_dict({
        **_bandit(log_domain=True),
        "learning_rate": 0.75,
    })
    report = run_policy_training(manifest, tmp_path / "backtrack.sqlite")
    (update,) = report.updates
    assert 1e-8 + 0.75 * update.applied_gradient["theta"] < 0
    assert update.status == "updated"
    assert update.step_size == 0.375
    assert 0 < update.parameters["theta"] < 1e-8
    assert verify_policy_training(manifest, report.to_dict()) == report


def test_unrepresentable_gradient_norm_is_an_explicit_numerical_failure():
    with pytest.raises(EvaluationError, match="gradient norm is not finite"):
        clip_gradient({"left": sys.float_info.max, "right": sys.float_info.max}, 1)


def test_partial_epoch_retains_graph_and_resumed_report_matches_fresh(raw, tmp_path):
    manifest = PolicyTrainingManifest.from_dict(raw)
    path = tmp_path / "resume.sqlite"
    partial = run_policy_training(
        manifest, path, workers=2, max_in_flight=3, max_new_jobs=5
    )
    assert not partial.updates
    assert partial.graph_fingerprint == manifest.graph.fingerprint
    assert len(partial.observations) == 5
    assert verify_policy_training(manifest, partial.to_dict()) == partial

    epoch = run_policy_training(manifest, path, max_new_jobs=3)
    assert len(epoch.updates) == 1
    assert all(item.job.split == "training" for item in epoch.observations)
    assert epoch.graph_fingerprint != manifest.graph.fingerprint
    report = run_policy_training(manifest, path, workers=2, max_in_flight=4)
    serial = run_policy_training(manifest, tmp_path / "serial.sqlite")
    assert encode(report.to_dict()) == encode(serial.to_dict())
    assert verify_policy_training(manifest, report.to_dict()) == report
    assert report.complete
    assert len(report.updates) == 3
    assert len(report.observations) == 32
    assert [
        event.committed for event in report.events if event.event == "epoch_completed"
    ] == [8, 16, 24]
    assert (
        next(
            event for event in report.events if event.event == "policy_frozen"
        ).committed
        == 24
    )
    for update in report.updates:
        used = [
            item
            for item in report.observations
            if item.job.split == "training" and item.job.batch == update.epoch
        ]
        assert {item.trace.graph_fingerprint for item in used} == {update.before}
    train = {
        item.job.seed for item in report.observations if item.job.split == "training"
    }
    heldout = {
        item.job.policy: []
        for item in report.observations
        if item.job.split == "holdout"
    }
    for item in report.observations:
        if item.job.split == "holdout":
            heldout[item.job.policy].append(item.job.seed)
    assert heldout["baseline"] == heldout["trained"]
    assert train.isdisjoint(heldout["trained"])


def test_keyboard_interrupt_after_update_rebuilds_same_on_policy_graph(
    raw, tmp_path, monkeypatch
):
    manifest = PolicyTrainingManifest.from_dict(raw)
    path = tmp_path / "interrupted.sqlite"
    sample = CategoricalPolicy.sample

    def interrupted(self, episode_id, *, seed):
        if episode_id.endswith("-11"):
            raise KeyboardInterrupt
        return sample(self, episode_id, seed=seed)

    with monkeypatch.context() as patch:
        patch.setattr(CategoricalPolicy, "sample", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run_policy_training(manifest, path, workers=2, max_in_flight=4)
    saved = PolicyBatchCheckpoint(path, manifest.fingerprint).load()
    assert len(saved) == 11
    partial = run_policy_training(manifest, path, max_new_jobs=0)
    (update,) = partial.updates
    assert {trace.graph_fingerprint for trace in saved[8:]} == {update.after}
    resumed = run_policy_training(manifest, path, workers=2)
    serial = run_policy_training(manifest, tmp_path / "fresh.sqlite")
    assert resumed.to_dict() == serial.to_dict()


def test_training_does_not_execute_holdout_before_final_epoch_freezes(
    raw, tmp_path, monkeypatch
):
    manifest = PolicyTrainingManifest.from_dict(raw)
    path = tmp_path / "frozen.sqlite"
    holdout_fingerprints = {env.fingerprint for env in manifest.holdout.values()}
    sample = CategoricalPolicy.sample

    def no_holdout(self, episode_id, *, seed):
        assert self.environment.fingerprint not in holdout_fingerprints
        return sample(self, episode_id, seed=seed)

    with monkeypatch.context() as patch:
        patch.setattr(CategoricalPolicy, "sample", no_holdout)
        report = run_policy_training(
            manifest,
            path,
            workers=2,
            max_new_jobs=manifest.epochs * manifest.epoch_size,
        )
    assert len(report.updates) == manifest.epochs
    assert not report.complete
    assert report.summary()["holdout"] == []
    assert report.events[-2].event == "policy_frozen"
    assert run_policy_training(manifest, path).complete


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"epochs": 0}, "epochs"),
        ({"max_total_steps": 63}, "reserves 64 steps"),
        ({"value_baseline": True, "learning_rate": -1}, "must be positive"),
        ({"value_baseline": "true"}, "must be a boolean"),
        ({"parameters": ["gain", "gain"]}, "must be unique"),
        ({"parameters": ["load"]}, "numeric graph literal"),
    ],
)
def test_manifest_rejects_unbounded_or_nontrainable_settings(raw, change, message):
    with pytest.raises(FormatError, match=message):
        PolicyTrainingManifest.from_dict({**raw, **change})


def test_replay_rejects_forged_update_and_changed_training_inputs(raw, tmp_path):
    manifest = PolicyTrainingManifest.from_dict(raw)
    path = tmp_path / "provenance.sqlite"
    report = run_policy_training(manifest, path).to_dict()
    report["updates"][0]["gradient"]["gain"] = 7
    with pytest.raises(ReplayMismatch, match="differs from deterministic replay"):
        verify_policy_training(manifest, report)
    other = PolicyTrainingManifest.from_dict({**raw, "seed": 21})
    with pytest.raises(ReplayMismatch, match="different manifest"):
        run_policy_training(other, path)


def test_training_cli_partial_resume_and_holdout_replay(tmp_path, capsys):
    state = tmp_path / "train.sqlite"
    report = tmp_path / "report.json"
    arguments = (str(EXAMPLE), str(state), str(report))
    assert main(("policy-train", *arguments, "--max-new-jobs", "5")) == 0
    before = json.loads(capsys.readouterr().out)
    assert before["trained_epochs"] == 0
    assert before["holdout"] == []
    assert main(("policy-train", *arguments, "--workers", "2", "--paired-holdout")) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["trained_epochs"] == 3
    assert math.isclose(done["holdout"][-1]["mean_discounted_return"], 0.8)
    [paired] = done["paired_holdout"]
    assert paired["paired_episodes"] == paired["expected_pairs"] == 4
    assert paired["exact_return_change"] is None
    assert (
        "paired_holdout"
        not in json.loads(report.read_text(encoding="utf-8"))["summary"]
    )
    assert (
        main(("replay-policy-train", str(EXAMPLE), str(report), "--paired-holdout"))
        == 0
    )
    assert json.loads(capsys.readouterr().out) == done
