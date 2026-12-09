import math
from fractions import Fraction
from hashlib import sha256
from os import utime
from pathlib import Path

import pytest

from decisiongraph.doubly_robust import DoublyRobustSettings
from decisiongraph.formats import decode, document_hash
from decisiongraph.neural_off_policy import main
from decisiongraph.off_policy import OffPolicySettings
from decisiongraph.policy import PolicyDistribution
from decisiongraph.records import write_document, write_traces

_MANIFEST = (
    Path(__file__).resolve().parents[1] / "examples/service.neural-on-policy.json"
)


@pytest.fixture
def audited_actors(tmp_path):
    torch = pytest.importorskip("torch")
    from decisiongraph.neural import NeuralRolloutDomain, PolicyTrainer, TrainerSpec

    example = decode(_MANIFEST.read_bytes())
    domain_document = example["holdout"][0]["domain"]
    early = domain_document["environment"]["states"]["intake"]["actions"]["allocate"][
        "outcomes"
    ][1]
    early["next"] = None
    domain = NeuralRolloutDomain.from_dict(domain_document)
    trainer = PolicyTrainer(
        TrainerSpec.from_dict(example["trainer"]), (domain.environment,)
    )
    with torch.no_grad():
        for parameter in trainer.actor.parameters():
            parameter.zero_()
    behavior = domain.bind(trainer.actor)
    baseline = tmp_path / "behavior.actor.json"
    trainer.checkpoint().save(baseline)
    with torch.no_grad():
        trainer.actor.biases[-1][trainer.actor.spec.actions.index("defer")] = -700
        trainer.actor.biases[-1][trainer.actor.spec.actions.index("hold")] = -1500
    target = domain.bind(trainer.actor)
    updated = tmp_path / "target.actor.json"
    trainer.checkpoint().save(updated)
    traces = tuple(behavior.sample(f"example-{seed}", seed=seed) for seed in range(16))
    domain_path, trace_path, settings, report = (
        tmp_path / name
        for name in ("domain.json", "behavior.jsonl", "settings.json", "report.json")
    )
    write_document(domain_path, domain_document)
    write_traces(trace_path, traces)
    write_document(
        settings, OffPolicySettings(32, 64, 128, model_reference=True).to_dict()
    )
    return (
        domain,
        behavior,
        target,
        traces,
        (baseline, updated, domain_path, trace_path, settings, report),
    )


def _weights_and_estimates(episodes, target):
    environment = target.environment
    discount = Fraction(environment.discount)
    prefix_weights = [Fraction() for _ in range(environment.horizon)]
    prefix_rewards = prefix_weights.copy()
    finals, returns = [], []
    for episode in episodes:
        weight, discounted = Fraction(1), Fraction()
        for index in range(environment.horizon):
            reward = Fraction()
            if index < len(episode.steps):
                step = episode.steps[index]
                probability = target.probabilities[step.state][step.action]
                weight *= Fraction(probability) / Fraction(step.probability)
                reward = discount**index * Fraction(step.reward)
            discounted += reward
            prefix_weights[index] += weight
            prefix_rewards[index] += weight * reward
        finals.append(weight)
        returns.append(weight * discounted)
    return finals, {
        "ordinary": sum(returns) / len(episodes),
        "per_decision": sum(prefix_rewards) / len(episodes),
        "weighted": sum(returns) / sum(finals),
        "weighted_per_decision": sum(
            reward / weight
            for reward, weight in zip(prefix_rewards, prefix_weights, strict=True)
        ),
    }


def _enumerate_returns(policy, state, remaining):
    if state is None or not remaining:
        yield Fraction(1), Fraction()
        return
    environment = policy.environment
    for action, probability in policy.probabilities[state].items():
        for edge in environment.states[state].actions[action]:
            for mass, value in _enumerate_returns(
                policy, edge.next_state, remaining - 1
            ):
                yield (
                    Fraction(probability) * Fraction(edge.probability) * mass,
                    Fraction(edge.reward) + Fraction(environment.discount) * value,
                )


def test_neural_importance_commands_pin_the_raw_behavior_source(audited_actors, capsys):
    _, _, _, _, paths = audited_actors
    args = (*map(str, paths), "--behavior-domain")
    trace, report = paths[3], paths[-1]
    assert main(("estimate", *args)) == 0
    reference = capsys.readouterr().out
    original = trace.read_bytes()
    artifact = report.read_bytes()
    old_pin = ("--expected-source-sha256", sha256(original).hexdigest())
    assert main(("verify", *args, *old_pin)) == 0
    assert capsys.readouterr().out == reference

    rewritten = original.replace(b"\n", b"\r\n")
    trace.write_bytes(rewritten)
    for mode in ("estimate", "verify"):
        assert main((mode, *args, *old_pin)) == 1
        failed = capsys.readouterr()
        assert "source SHA-256 differs from expected digest" in failed.err
        assert not failed.out
        assert report.read_bytes() == artifact

    assert (
        main((
            "estimate",
            *args,
            "--expected-source-sha256",
            sha256(rewritten).hexdigest(),
        ))
        == 0
    )
    assert capsys.readouterr().out == reference
    assert report.read_bytes() == artifact


def test_neural_off_policy_weights_match_exact_rational_reference(
    audited_actors, capsys
):
    domain, behavior, target, traces, paths = audited_actors
    args = (*map(str, paths), "--behavior-domain")
    assert main(("estimate", *args)) == 0
    summary = decode(capsys.readouterr().out.encode())
    assert summary["behavior_graph_sha256"] == behavior.fingerprint
    assert summary["target_graph_sha256"] == target.fingerprint
    assert summary["behavior_domain_sha256"] == domain.fingerprint
    assert summary["target_domain_sha256"] == domain.fingerprint
    assert summary["episode_count"] == len(traces)
    assert summary["support"]["missing_actions"] == 0
    assert any(len(row.steps) == 1 for row in traces)
    finals, expected = _weights_and_estimates(traces, target)
    assert any(not weight for weight in finals)
    assert any(0 < weight < Fraction("1e-300") for weight in finals)
    assert summary["trajectory_weights"]["zero"] == finals.count(Fraction())
    effective = sum(finals) ** 2 / sum(weight**2 for weight in finals)
    assert summary["trajectory_weights"]["effective_sample_size"] == pytest.approx(
        float(effective), rel=2e-14
    )
    for name, value in expected.items():
        assert summary["estimates"][name]["status"] == "valid"
        assert summary["estimates"][name]["value"] == pytest.approx(
            float(value), rel=2e-14
        )
    independent = sum(
        mass * value
        for mass, value in _enumerate_returns(
            target, target.environment.initial, target.environment.horizon
        )
    )
    assert summary["model_expected_return"] == pytest.approx(float(independent))
    evidence = decode(paths[-1].read_bytes())
    logs = {episode["seed"]: episode["log_weight"] for episode in evidence["episodes"]}
    for trace, weight in zip(traces, finals, strict=True):
        if weight:
            assert logs[trace.seed] == pytest.approx(math.log(float(weight)), rel=2e-14)
        else:
            assert logs[trace.seed] is None
    assert main(("verify", *args)) == 0
    assert decode(capsys.readouterr().out.encode()) == summary


def test_target_mask_support_gap_and_revised_environment(
    audited_actors, tmp_path, capsys
):
    domain, _, _, _, paths = audited_actors
    target_document = decode(paths[2].read_bytes())
    target_document["available_actions"]["intake"].append("hold")
    target_path = tmp_path / "target.domain.json"
    write_document(target_path, target_document)
    alternate = (paths[0], paths[0], *paths[2:])
    args = (
        *map(str, alternate),
        "--behavior-domain",
        "--target-domain",
        str(target_path),
    )
    assert main(("estimate", *args)) == 0
    summary = decode(capsys.readouterr().out.encode())
    assert summary["behavior_domain_sha256"] == domain.fingerprint
    assert summary["target_domain_sha256"] != domain.fingerprint
    assert summary["support"]["missing_actions"] == 1
    assert summary["support"]["missing_target_mass"] == pytest.approx(1 / 3)
    evidence = decode(paths[-1].read_bytes())
    assert [(row["state"], row["action"]) for row in evidence["support_gaps"]] == [
        ("intake", "hold")
    ]
    assert all(
        row == {"status": "missing_policy_support", "value": None}
        for row in summary["estimates"].values()
    )
    assert main(("verify", *args)) == 0
    assert decode(capsys.readouterr().out.encode()) == summary

    previous = paths[-1].read_bytes()
    target_document["environment"]["discount"] = 0.25
    write_document(target_path, target_document)
    assert main(("estimate", *args)) == 1
    assert "must use the same environment" in capsys.readouterr().err
    assert paths[-1].read_bytes() == previous


def test_neural_off_policy_rejects_wrong_behavior_and_forged_report(
    audited_actors, capsys
):
    _, _, _, _, paths = audited_actors
    args = (*map(str, paths), "--behavior-domain")
    assert main(("estimate", *args)) == 0
    capsys.readouterr()
    saved = paths[-1].read_bytes()
    wrong = (paths[1], *paths[1:])
    assert main(("estimate", *map(str, wrong), "--behavior-domain")) == 1
    assert "differs from behavior replay" in capsys.readouterr().err
    assert paths[-1].read_bytes() == saved

    document = decode(saved)
    document["summary"]["episode_count"] += 1
    write_document(paths[-1], document)
    assert main(("verify", *args)) == 1
    assert "report seal differs" in capsys.readouterr().err
    document["sha256"] = document_hash({
        key: value for key, value in document.items() if key != "sha256"
    })
    write_document(paths[-1], document)
    assert main(("verify", *args)) == 1
    assert "replay evidence differ" in capsys.readouterr().err


def test_neural_off_policy_read_cap_and_input_alias(
    audited_actors, monkeypatch, capsys
):
    _, _, _, _, paths = audited_actors
    baseline = paths[3].read_bytes()
    alias = (*paths[:-1], paths[3])
    assert main(("estimate", *map(str, alias), "--behavior-domain")) == 1
    assert paths[3].read_bytes() == baseline
    assert capsys.readouterr().err

    monkeypatch.setattr("decisiongraph.neural_off_policy._MAX_TRACE_BYTES", 32)
    assert main(("estimate", *map(str, paths), "--behavior-domain")) == 1
    assert "behavior traces exceed 32 bytes" in capsys.readouterr().err
    assert not paths[-1].exists()


def _change_during_first_replay(monkeypatch, change):
    original = PolicyDistribution.sample

    def sample(policy, episode_id, *, seed):
        result = original(policy, episode_id, seed=seed)
        if episode_id == "example-0":
            change()
        return result

    monkeypatch.setattr(PolicyDistribution, "sample", sample)


def test_neural_estimate_preserves_report_when_open_trace_is_rewritten(
    audited_actors, monkeypatch, capsys
):
    _, _, _, _, paths = audited_actors
    args = (*map(str, paths), "--behavior-domain")
    assert main(("estimate", *args)) == 0
    capsys.readouterr()
    report = paths[-1].read_bytes()
    source = paths[3]
    before = source.stat()
    rewritten = source.read_bytes().replace(b'"id":"example-0"', b'"id":"updated-0"', 1)

    def change():
        with source.open("r+b") as opened:
            opened.write(rewritten)
        utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))

    _change_during_first_replay(monkeypatch, change)
    assert main(("estimate", *args)) == 1
    assert "policy trace source changed during replay" in capsys.readouterr().err
    assert paths[-1].read_bytes() == report
    assert source.stat().st_size == before.st_size
    assert source.stat().st_mtime_ns == before.st_mtime_ns
    assert b'"id":"updated-0"' in source.read_bytes()


def test_neural_doubly_robust_rejects_retargeted_path_with_valid_open_file(
    audited_actors, tmp_path, monkeypatch, capsys
):
    _, _, _, _, paths = audited_actors
    model = tmp_path / "working-model.json"
    write_document(model, decode(paths[2].read_bytes())["environment"])
    write_document(
        paths[4], DoublyRobustSettings(32, 64, 128, 128, model_reference=True).to_dict()
    )
    source = paths[3]
    original, alternate, replacement = (
        tmp_path / name
        for name in ("original.jsonl", "alternate.jsonl", "alternate-link")
    )
    source.rename(original)
    data = original.read_bytes()
    alternate.write_bytes(data.replace(b'"id":"example-0"', b'"id":"updated-0"', 1))
    try:
        source.symlink_to(original.name)
        replacement.symlink_to(alternate.name)
    except (NotImplementedError, OSError):
        pytest.skip("the local filesystem does not allow symbolic links")
    args = (*map(str, paths), "--behavior-domain", "--working-model", str(model))
    assert main(("estimate", *args)) == 0
    capsys.readouterr()
    report = paths[-1].read_bytes()
    before = original.stat()

    def change():
        replacement.replace(source)

    _change_during_first_replay(monkeypatch, change)
    assert main(("estimate", *args)) == 1
    assert "policy trace source changed during replay" in capsys.readouterr().err
    assert paths[-1].read_bytes() == report
    assert original.read_bytes() == data
    assert original.stat().st_ctime_ns == before.st_ctime_ns
    assert source.stat().st_ino != before.st_ino
