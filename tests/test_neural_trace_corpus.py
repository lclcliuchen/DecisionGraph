import hashlib
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

import decisiongraph
from decisiongraph.cli import main as decisiongraph_main
from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import decode, encode
from decisiongraph.policy import CategoricalPolicy, PolicyEnvironment
from decisiongraph.policy_records import PolicyEpisode
from decisiongraph.policy_trace_corpus import PolicyTraceCorpus, main
from decisiongraph.records import read_records, write_document, write_traces

_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLES = _ROOT / "examples"
_SETTINGS = _EXAMPLES / "service.neural.trainer.json"
_ENVIRONMENT = _EXAMPLES / "service.neural.uncertain.json"
_GRAPH = _EXAMPLES / "service.policy.graph.json"
_ON_POLICY = _EXAMPLES / "service.neural-on-policy.json"


@pytest.fixture
def neural_sample(tmp_path, capsys):
    pytest.importorskip("torch")
    checkpoint, trace = tmp_path / "actor.json", tmp_path / "actor.trace.jsonl"
    assert (
        decisiongraph_main((
            "neural-train",
            str(_SETTINGS),
            str(checkpoint),
            str(_ENVIRONMENT),
            "--steps",
            "1",
        ))
        == 0
    )
    assert (
        decisiongraph_main((
            "neural-sample",
            str(checkpoint),
            str(_ENVIRONMENT),
            str(trace),
            "--seed",
            "23",
            "--count",
            "3",
        ))
        == 0
    )
    capsys.readouterr()
    return checkpoint, trace


def test_neural_trace_reuse_matches_real_cli_and_frozen_actor(
    neural_sample, tmp_path, capsys
):
    import torch

    from decisiongraph.neural import NeuralCheckpoint

    checkpoint, trace = neural_sample
    inputs = (str(checkpoint), str(_ENVIRONMENT), str(trace), "--neural")
    assert main(("inspect", *inputs)) == 0
    audit = decode(capsys.readouterr().out.encode())
    assert audit["verified_episodes"] == 3
    assert (
        audit["source_trace_sha256"] == hashlib.sha256(trace.read_bytes()).hexdigest()
    )
    environment = PolicyEnvironment.from_dict(decode(_ENVIRONMENT.read_bytes()))
    actor = NeuralCheckpoint.load(checkpoint).actor()
    assert all(weight.dtype == torch.float64 for weight in actor.parameters())
    frozen = actor.bind(environment)
    assert audit["graph_sha256"] == frozen.fingerprint
    episode = next(read_records(trace, PolicyEpisode.from_dict))[1]

    assert main(("explain", *inputs, "--episode", episode.id, "--step", "1")) == 0
    explanation_bytes = capsys.readouterr().out
    materialized = PolicyTraceCorpus._from_distribution(frozen, trace).explain(
        episode.id, step=1
    )
    assert explanation_bytes == encode(materialized) + "\n"
    explanation = decode(explanation_bytes.encode())
    row = explanation["steps"][0]
    assert row["observed"] == episode.steps[0].to_dict()
    assert {
        action["action"]: action["policy_probability"] for action in row["actions"]
    } == dict(frozen.probabilities[episode.steps[0].state])

    output = tmp_path / "selected.jsonl"
    assert main(("select", *inputs, str(output), "--max-seed", "24")) == 0
    selected = decode(capsys.readouterr().out.encode())
    assert selected["written"] == 2
    assert (
        selected["selected_trace_sha256"]
        == hashlib.sha256(output.read_bytes()).hexdigest()
    )
    assert (
        decisiongraph_main(("replay-neural", str(checkpoint), str(_ENVIRONMENT), str(output)))
        == 0
    )
    assert decode(capsys.readouterr().out.encode()) == {"verified": 2}


def test_replay_neural_uses_exact_raw_trace_pin(neural_sample, capsys):
    checkpoint, trace = neural_sample
    args = ("replay-neural", *map(str, (checkpoint, _ENVIRONMENT, trace)))
    original = trace.read_bytes()
    source_sha256 = hashlib.sha256(original).hexdigest()
    assert decisiongraph_main(args) == 0
    receipt = capsys.readouterr().out
    assert decisiongraph_main((*args, "--expected-source-sha256", source_sha256)) == 0
    assert capsys.readouterr().out == receipt

    updated = original.replace(b"\n", b"\r\n").removesuffix(b"\r\n")
    trace.write_bytes(updated)
    assert decisiongraph_main((*args, "--expected-source-sha256", source_sha256)) == 1
    rejection = capsys.readouterr()
    assert "source SHA-256 differs from expected digest" in rejection.err
    assert not rejection.out
    assert (
        decisiongraph_main((
            *args,
            "--expected-source-sha256",
            hashlib.sha256(updated).hexdigest(),
        ))
        == 0
    )
    assert capsys.readouterr().out == receipt


def test_wrong_frozen_checkpoint_rejected_before_export(
    neural_sample, tmp_path, capsys
):
    checkpoint, trace = neural_sample
    updated = tmp_path / "updates.json"
    assert (
        decisiongraph_main((
            "neural-train",
            str(_SETTINGS),
            str(updated),
            str(_ENVIRONMENT),
            "--steps",
            "1",
            "--resume",
            str(checkpoint),
        ))
        == 0
    )
    capsys.readouterr()
    output = tmp_path / "existing.jsonl"
    output.write_bytes(b"previous output\n")
    assert (
        main((
            "select",
            str(updated),
            str(_ENVIRONMENT),
            str(trace),
            str(output),
            "--neural",
        ))
        == 1
    )
    assert "different graph fingerprint" in capsys.readouterr().err
    assert output.read_bytes() == b"previous output\n"


def test_on_policy_trained_holdout_neural_domain_audit(tmp_path, capsys):
    pytest.importorskip("torch")
    from decisiongraph.neural import NeuralCheckpoint, NeuralRolloutDomain

    settings = decode(_ON_POLICY.read_bytes())
    settings.update(epochs=1, repetitions=2)
    manifest, report = tmp_path / "manifest.json", tmp_path / "report.json"
    checkpoint = tmp_path / "actor.json"
    write_document(manifest, settings)
    assert (
        decisiongraph_main((
            "neural-policy-train",
            str(manifest),
            str(tmp_path / "progress.sqlite3"),
            str(report),
            "--actor",
            str(checkpoint),
        ))
        == 0
    )
    assert decisiongraph_main(("replay-neural-policy-train", str(manifest), str(report))) == 0
    capsys.readouterr()
    source = settings["holdout"][0]
    capture = decode(report.read_bytes())["observations"]
    episodes = tuple(
        PolicyEpisode.from_dict(row["trace"])
        for row in capture
        if (row["split"], row["policy"], row["environment"])
        == ("holdout", "trained", source["id"])
    )
    assert len(episodes) == 2
    domain_path, trace = tmp_path / "domain.json", tmp_path / "holdout.jsonl"
    write_document(domain_path, source["domain"])
    write_traces(trace, episodes)
    inputs = (str(checkpoint), str(domain_path), str(trace), "--neural-domain")
    assert main(("inspect", *inputs)) == 0
    audit = decode(capsys.readouterr().out.encode())
    domain = NeuralRolloutDomain.from_dict(source["domain"])
    policy = domain.bind(NeuralCheckpoint.load(checkpoint).actor())
    assert audit["verified_episodes"] == len(episodes)
    assert audit["graph_sha256"] == policy.fingerprint
    assert audit["environment_sha256"] == domain.environment.fingerprint
    assert audit["domain_sha256"] == domain.fingerprint

    selected = tmp_path / "selected.jsonl"
    assert main(("select", *inputs, str(selected))) == 0
    selection = decode(capsys.readouterr().out.encode())
    assert selection == {**audit, "written": len(episodes)}
    assert selected.read_bytes() == trace.read_bytes()
    for _, episode in read_records(selected, PolicyEpisode.from_dict):
        policy.verify(episode)


@pytest.fixture
def masked_zero_action(tmp_path):
    torch = pytest.importorskip("torch")
    from decisiongraph.neural import NeuralOnPolicyManifest, PolicyTrainer

    raw = decode(_ON_POLICY.read_bytes())
    domain_document = raw["holdout"][0]["domain"]
    domain_document["environment"]["states"]["intake"]["actions"]["hold"]["reward"] = (
        100
    )
    manifest = NeuralOnPolicyManifest.from_dict(raw)
    domain = manifest.holdout["shifted-service"]
    trainer = PolicyTrainer(manifest.spec, (domain.environment,))
    with torch.no_grad():
        for param in trainer.actor.parameters():
            param.zero_()
        trainer.actor.biases[-1][trainer.actor.spec.actions.index("defer")] = -1000
    policy = domain.bind(trainer.actor)
    episode = policy.sample("masked-case", seed=5)
    checkpoint = tmp_path / "biased.actor.json"
    domain_path, trace = tmp_path / "domain.json", tmp_path / "masked.jsonl"
    trainer.checkpoint().save(checkpoint)
    write_document(domain_path, domain_document)
    write_traces(trace, (episode,))
    return domain, policy, episode, (checkpoint, domain_path, trace)


def _path_rewards(policy, state, remaining, forced_action=None):
    if state is None or remaining == 0:
        yield 1.0, 0.0
        return
    environment = policy.environment
    actions = (
        policy.probabilities[state].items()
        if forced_action is None
        else ((forced_action, 1.0),)
    )
    for action, probability in actions:
        for outcome in environment.states[state].actions[action]:
            for tail, reward in _path_rewards(
                policy, outcome.next_state, remaining - 1
            ):
                yield (
                    probability * outcome.probability * tail,
                    outcome.reward + environment.discount * reward,
                )


def _expectation(policy, state, remaining, forced_action=None):
    return math.fsum(
        mass * reward
        for mass, reward in _path_rewards(policy, state, remaining, forced_action)
    )


def test_masked_explanation_includes_legal_zero_probability_alternatives(
    masked_zero_action, capsys
):
    domain, policy, episode, paths = masked_zero_action
    inputs = (*map(str, paths), "--neural-domain", "--episode", episode.id)
    assert main(("explain", *inputs)) == 0
    report_bytes = capsys.readouterr().out
    materialized = PolicyTraceCorpus._from_distribution(
        policy, paths[2], masks=domain.masks, domain_sha256=domain.fingerprint
    ).explain(episode.id)
    assert report_bytes == encode(materialized) + "\n"
    report = decode(report_bytes.encode())
    assert report["domain_sha256"] == domain.fingerprint
    assert report["graph_sha256"] == policy.fingerprint
    intro = report["steps"][0]
    assert intro["best_actions"] == ["defer"]
    assert intro["actions"][1]["policy_probability"] == 0.0
    assert _expectation(policy, "intake", 2, "hold") > 100
    masks = dict(domain.masks)
    for step, row in zip(episode.steps, report["steps"], strict=True):
        assert row["observed"] == step.to_dict()
        remaining = row["remaining_steps"]
        assert row["expected_policy_return"] == pytest.approx(
            _expectation(policy, step.state, remaining)
        )
        assert tuple(item["action"] for item in row["actions"]) == masks[step.state]
        for item in row["actions"]:
            assert item["expected_return"] == pytest.approx(
                _expectation(policy, step.state, remaining, item["action"])
            )
    gap = _expectation(policy, "intake", 2, "defer") - _expectation(
        policy, "intake", 2, episode.steps[0].action
    )
    assert intro["chosen_action_gap"] == pytest.approx(gap)
    assert main(("explain", *inputs, "--step", "2")) == 0
    late = decode(capsys.readouterr().out.encode())
    assert late["steps"] == report["steps"][1:]


def test_neural_compare_preflights_both_actor_bindings_before_opening_traces(
    masked_zero_action, neural_sample, tmp_path, capsys
):
    _, _, _, (baseline, domain, _) = masked_zero_action
    candidate, _ = neural_sample
    missing = tmp_path / "unopened.jsonl"
    args = (
        "compare",
        *map(str, (baseline, domain, missing, candidate, missing)),
        "--neural-domain",
    )
    assert main(args) == 1
    refused = capsys.readouterr()
    assert "actor actions must match the environment action names" in refused.err
    assert not refused.out


def test_changed_availability_rejected_even_when_probabilities_match(
    masked_zero_action, tmp_path, capsys
):
    from decisiongraph.neural import NeuralCheckpoint, NeuralRolloutDomain

    domain, policy, _, paths = masked_zero_action
    checkpoint, domain_path, trace = paths
    changed = decode(domain_path.read_bytes())
    changed["available_actions"]["congested"].append("defer")
    substituted = NeuralRolloutDomain.from_dict(changed)
    assert substituted.environment.fingerprint == domain.environment.fingerprint
    assert substituted.fingerprint != domain.fingerprint
    same_probabilities = substituted.bind(NeuralCheckpoint.load(checkpoint).actor())
    assert same_probabilities.probabilities == policy.probabilities
    assert same_probabilities.fingerprint != policy.fingerprint
    write_document(domain_path, changed)
    existing = tmp_path / "verified.jsonl"
    existing.write_bytes(b"previous verified output\n")
    assert main(("select", *map(str, paths), str(existing), "--neural-domain")) == 1
    assert "different graph fingerprint" in capsys.readouterr().err
    assert existing.read_bytes() == b"previous verified output\n"
    ordinary_environment = tmp_path / "environment.json"
    write_document(ordinary_environment, changed["environment"])
    assert (
        main((
            "inspect",
            *map(str, (checkpoint, ordinary_environment, trace)),
            "--neural",
        ))
        == 1
    )
    assert "different graph fingerprint" in capsys.readouterr().err


def test_graph_trace_audit_and_help_work_without_torch(tmp_path):
    policy = CategoricalPolicy(
        DecisionGraph.from_dict(decode(_GRAPH.read_bytes())),
        PolicyEnvironment.from_dict(decode(_ENVIRONMENT.read_bytes())),
    )
    trace = tmp_path / "scalar.jsonl"
    write_traces(trace, (policy.sample("scalar-only", seed=3),))
    isolated = tmp_path / "package-only"
    shutil.copytree(
        Path(decisiongraph.__file__).resolve().parent,
        isolated / "decisiongraph",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    launcher = dedent("""
        from importlib.util import find_spec
        import sys
        from decisiongraph.policy_trace_corpus import main

        assert find_spec("torch") is None
        raise SystemExit(main(sys.argv[1:]))
        """)
    command = [
        sys.executable,
        "-S",
        "-P",
        "-c",
        launcher,
        "inspect",
    ]
    inputs = (str(_GRAPH), str(_ENVIRONMENT), str(trace))
    env = {**os.environ, "PYTHONPATH": str(isolated)}
    # The argument vector contains only the interpreter and local test inputs.
    help_text = subprocess.run(  # noqa: S603
        [*command, "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert b"--neural-domain" in help_text.stdout
    scalar = subprocess.run(  # noqa: S603
        [*command, *inputs],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert decode(scalar.stdout)["verified_episodes"] == 1
    explained = subprocess.run(  # noqa: S603
        [*command[:-1], "explain", *inputs, "--episode", "scalar-only"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert decode(explained.stdout)["id"] == "scalar-only"
    missing = subprocess.run(  # noqa: S603
        [*command, *inputs, "--neural"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert missing.returncode == 1
    assert b"neural policies require PyTorch" in missing.stderr

    missing_domain = subprocess.run(  # noqa: S603
        [*command, *inputs, "--neural-domain"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert missing_domain.returncode == 1
    assert b"neural policies require PyTorch" in missing_domain.stderr
