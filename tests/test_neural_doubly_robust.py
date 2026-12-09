from copy import deepcopy
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path

import pytest

from decisiongraph.doubly_robust import DoublyRobustSettings
from decisiongraph.formats import decode
from decisiongraph.neural_off_policy import main
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.records import write_document, write_traces

_MANIFEST = (
    Path(__file__).resolve().parents[1] / "examples/service.neural-on-policy.json"
)


@pytest.fixture
def robust_sources(tmp_path):
    torch = pytest.importorskip("torch")
    from decisiongraph.neural import NeuralRolloutDomain, PolicyTrainer, TrainerSpec

    fixture = decode(_MANIFEST.read_bytes())
    raw_domain = fixture["holdout"][0]["domain"]
    domain = NeuralRolloutDomain.from_dict(raw_domain)
    trainer = PolicyTrainer(
        TrainerSpec.from_dict(fixture["trainer"]), (domain.environment,)
    )
    with torch.no_grad():
        for parameter in trainer.actor.parameters():
            parameter.zero_()
    behavior = domain.bind(trainer.actor)
    initial, revised = tmp_path / "initial.json", tmp_path / "revised.json"
    trainer.checkpoint().save(initial)
    trainer.fit(1)
    target = domain.bind(trainer.actor)
    trainer.checkpoint().save(revised)

    raw_model = deepcopy(raw_domain["environment"])
    adjusted = raw_model["states"]["intake"]["actions"]["allocate"]["outcomes"]
    adjusted[0].update(weight=2, reward=1.25)
    adjusted[1].update(weight=5, reward=-0.7, next=None)
    actual = tuple(behavior.sample(f"case-{seed}", seed=seed) for seed in range(12))
    domain_path, trace, settings, report, model = (
        tmp_path / name
        for name in (
            "domain.json",
            "trace.jsonl",
            "settings.json",
            "report.json",
            "model.json",
        )
    )
    write_document(domain_path, raw_domain)
    write_document(model, raw_model)
    write_traces(trace, actual)
    write_document(
        settings, DoublyRobustSettings(32, 64, 128, 128, model_reference=True).to_dict()
    )
    paths = (initial, revised, domain_path, trace, settings, report)
    args = (*map(str, paths), "--behavior-domain", "--working-model", str(model))
    return target, actual, paths, model, args


def _reference(policy, environment):
    discount = Fraction(environment.discount)

    @cache
    def value(state, remaining):
        if state is None or not remaining:
            return Fraction()
        return sum(
            Fraction(probability) * action_value(state, action, remaining)
            for action, probability in policy.probabilities[state].items()
        )

    @cache
    def action_value(state, action, remaining):
        return sum(
            Fraction(edge.probability)
            * (Fraction(edge.reward) + discount * value(edge.next_state, remaining - 1))
            for edge in environment.states[state].actions[action]
        )

    return value, action_value


def _observed_residual(trace, target, model_value, action_value):
    environment = target.environment
    discount = Fraction(environment.discount)
    weight = Fraction(1)
    contributions = []
    for index, step in enumerate(trace.steps):
        weight *= Fraction(target.probabilities[step.state][step.action]) / Fraction(
            step.probability
        )
        remaining = environment.horizon - index
        contributions.append(
            discount**index
            * weight
            * (
                Fraction(step.reward)
                + discount * model_value(step.next_state, remaining - 1)
                - action_value(step.state, step.action, remaining)
            )
        )
    return sum(contributions)


def test_neural_dr_matches_independent_weighted_model_residuals(robust_sources, capsys):
    target, traces, paths, model_path, args = robust_sources
    assert main(("estimate", *args)) == 0
    report = decode(capsys.readouterr().out.encode())
    working = PolicyEnvironment.from_dict(decode(model_path.read_bytes()))
    model_value, action_value = _reference(target, working)
    reference, _ = _reference(target, target.environment)
    initial, horizon = target.environment.initial, target.environment.horizon
    baseline = model_value(initial, horizon)
    ordinary_reference = reference(initial, horizon)
    residuals = {
        trace.seed: _observed_residual(trace, target, model_value, action_value)
        for trace in traces
    }
    correction = sum(residuals.values()) / len(residuals)
    assert correction != 0
    assert baseline != ordinary_reference
    assert report["working_model_sha256"] == working.fingerprint
    assert report["working_model_baseline"]["value"] == pytest.approx(float(baseline))
    assert report["observed_residual_correction"]["value"] == pytest.approx(
        float(correction)
    )
    assert report["doubly_robust"]["value"] == pytest.approx(
        float(baseline + correction)
    )
    assert report["model_expected_return"] == pytest.approx(float(ordinary_reference))
    assert report["target_graph_sha256"] == target.fingerprint
    saved = decode(paths[-1].read_bytes())
    assert saved["schema"] == "decisiongraph.doubly-robust-report.v2"
    for episode in saved["episodes"]:
        value = float(residuals[episode["seed"]])
        assert episode["weighted_residual"]["value"] == pytest.approx(value)
    assert main(("verify", *args)) == 0
    assert decode(capsys.readouterr().out.encode()) == report


def test_neural_dr_refuses_model_changes_and_observation_drift(robust_sources, capsys):
    _, _, paths, model, args = robust_sources
    assert main(("estimate", *args)) == 0
    capsys.readouterr()
    previous = paths[-1].read_bytes()
    revised = decode(model.read_bytes())
    revised["states"]["intake"]["actions"]["defer"]["reward"] = 0.2
    write_document(model, revised)
    assert main(("verify", *args)) == 1
    assert "working model" in capsys.readouterr().err
    assert paths[-1].read_bytes() == previous

    revised["states"]["intake"]["inputs"]["load"] = 8
    write_document(model, revised)
    paths[3].write_text("invalid trace\n", encoding="ascii")
    assert main(("estimate", *args)) == 1
    assert "working model must preserve the environment's state observations" in (
        capsys.readouterr().err
    )
    assert paths[-1].read_bytes() == previous


def test_neural_dr_requires_raw_digest_before_reusing_a_report(robust_sources, capsys):
    _, _, paths, _, args = robust_sources
    trace, report = paths[3], paths[-1]
    canonical = trace.read_bytes()
    previous_pin = ("--expected-source-sha256", sha256(canonical).hexdigest())
    assert main(("estimate", *args, *previous_pin)) == 0
    expected = capsys.readouterr().out
    sealed = report.read_bytes()
    rewritten = b"  " + canonical.removesuffix(b"\n")
    trace.write_bytes(rewritten)
    assert main(("verify", *args, *previous_pin)) == 1
    refused = capsys.readouterr()
    assert "source SHA-256 differs from expected digest" in refused.err
    assert not refused.out
    assert report.read_bytes() == sealed

    assert (
        main((
            "verify",
            *args,
            "--expected-source-sha256",
            sha256(rewritten).hexdigest(),
        ))
        == 0
    )
    assert capsys.readouterr().out == expected
    assert report.read_bytes() == sealed


def test_neural_dr_refuses_changed_mask_replay_and_reports_support_gap(
    robust_sources, tmp_path, capsys
):
    _, _, paths, _, args = robust_sources
    assert main(("estimate", *args)) == 0
    capsys.readouterr()
    original = paths[-1].read_bytes()
    domain = decode(paths[2].read_bytes())
    domain["available_actions"]["intake"].append("hold")
    target_domain = tmp_path / "target.domain.json"
    write_document(target_domain, domain)
    revised = (*args, "--target-domain", str(target_domain))
    assert main(("verify", *revised)) == 1
    assert "policies, environment, working model, or settings differ" in (
        capsys.readouterr().err
    )
    assert paths[-1].read_bytes() == original

    assert main(("estimate", *revised)) == 0
    unsupported = decode(capsys.readouterr().out.encode())
    assert unsupported["support"]["missing_actions"] == 1
    assert unsupported["support"]["missing_target_mass"] > 0
    assert unsupported["doubly_robust"] == {
        "status": "missing_policy_support",
        "value": None,
    }
    assert unsupported["working_model_baseline"]["status"] == "valid"
    assert unsupported["model_expected_return"] is not None
