import hashlib
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from ldp.cli import main as ldp_main
from ldp.decision import DecisionGraph
from ldp.formats import decode
from ldp.policy import CategoricalPolicy, PolicyEnvironment
from ldp.policy_records import PolicyEpisode
from ldp.policy_trace_corpus import main
from ldp.records import read_records, write_traces

_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLES = _ROOT / "examples"
_SETTINGS = _EXAMPLES / "service.neural.trainer.json"
_ENVIRONMENT = _EXAMPLES / "service.neural.uncertain.json"
_GRAPH = _EXAMPLES / "service.policy.graph.json"


@pytest.fixture
def neural_sample(tmp_path, capsys):
    pytest.importorskip("torch")
    checkpoint, trace = tmp_path / "actor.json", tmp_path / "actor.trace.jsonl"
    assert (
        ldp_main((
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
        ldp_main((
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

    from ldp.neural import NeuralCheckpoint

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
    explanation = decode(capsys.readouterr().out.encode())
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
        ldp_main(("replay-neural", str(checkpoint), str(_ENVIRONMENT), str(output)))
        == 0
    )
    assert decode(capsys.readouterr().out.encode()) == {"verified": 2}


def test_wrong_frozen_checkpoint_rejected_before_export(
    neural_sample, tmp_path, capsys
):
    checkpoint, trace = neural_sample
    updated = tmp_path / "updates.json"
    assert (
        ldp_main((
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


def test_graph_trace_audit_and_help_work_without_torch(tmp_path):
    policy = CategoricalPolicy(
        DecisionGraph.from_dict(decode(_GRAPH.read_bytes())),
        PolicyEnvironment.from_dict(decode(_ENVIRONMENT.read_bytes())),
    )
    trace = tmp_path / "scalar.jsonl"
    write_traces(trace, (policy.sample("scalar-only", seed=3),))
    launcher = dedent("""
        from importlib.util import find_spec
        import sys
        from ldp.policy_trace_corpus import main

        assert find_spec("torch") is None
        raise SystemExit(main(sys.argv[1:]))
        """)
    command = [
        sys.executable,
        "-S",
        "-c",
        launcher,
        "inspect",
        str(_GRAPH),
        str(_ENVIRONMENT),
        str(trace),
    ]
    env = {**os.environ, "PYTHONPATH": str(_ROOT / "python")}
    # The argument vector contains only the interpreter and local test inputs.
    scalar = subprocess.run(  # noqa: S603
        command, cwd=tmp_path, env=env, capture_output=True, timeout=10, check=True
    )
    assert decode(scalar.stdout)["verified_episodes"] == 1
    missing = subprocess.run(  # noqa: S603
        [*command, "--neural"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert missing.returncode == 1
    assert b"neural policies require PyTorch" in missing.stderr
