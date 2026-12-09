import math
from pathlib import Path

import pytest

from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import decode, encode
from decisiongraph.policy import CategoricalPolicy, PolicyEnvironment
from decisiongraph.policy_trace_corpus import PolicyTraceCorpus, main
from decisiongraph.values import FormatError

_MANIFEST = Path(__file__).resolve().parents[1] / "examples/service.policy-batch.json"


def _documents():
    manifest = decode(_MANIFEST.read_bytes())
    return manifest["policies"][0]["graph"], manifest["training"][1]["environment"]


def _paths(policy, state, remaining, forced_action=None):
    """Enumerate trajectory probabilities and discounted rewards independently."""
    if state is None or remaining == 0:
        yield 1.0, 0.0
        return
    environment = policy.environment
    choices = (
        policy.probabilities[state] if forced_action is None else {forced_action: 1.0}
    )
    for action, probability in choices.items():
        for edge in environment.states[state].actions[action]:
            for tail_probability, future in _paths(
                policy, edge.next_state, remaining - 1
            ):
                yield (
                    probability * edge.probability * tail_probability,
                    edge.reward + environment.discount * future,
                )


def _expectation(policy, state, remaining, forced_action=None):
    return math.fsum(
        probability * reward
        for probability, reward in _paths(policy, state, remaining, forced_action)
    )


def _sample(raw_graph, raw_environment):
    graph = DecisionGraph.from_dict(raw_graph)
    environment = PolicyEnvironment.from_dict(raw_environment)
    policy = CategoricalPolicy(graph, environment)
    trajectory = policy.sample("inspection-target", seed=1)
    payload = (encode(trajectory.to_dict()) + "\n").encode("ascii")
    return (
        policy,
        trajectory,
        PolicyTraceCorpus.from_payload(graph, environment, payload),
        payload,
    )


def test_explanation_matches_bounded_trajectory_enumeration():
    policy, episode, corpus, _ = _sample(*_documents())
    explanation = corpus.explain(episode.id)
    assert explanation["observed_discounted_return"] == episode.discounted_return
    assert explanation["horizon"] == 2
    assert explanation["source_trace_sha256"] == corpus.source_trace_sha256
    for step, row in zip(episode.steps, explanation["steps"], strict=True):
        remaining = row["remaining_steps"]
        assert row["observed"] == step.to_dict()
        assert row["expected_policy_return"] == pytest.approx(
            _expectation(policy, step.state, remaining)
        )
        expected = {}
        for action in row["actions"]:
            label = action["action"]
            expected[label] = _expectation(policy, step.state, remaining, label)
            assert action["expected_return"] == pytest.approx(expected[label])
        assert row["chosen_action_expected_return"] == pytest.approx(
            expected[step.action]
        )
        best = max(expected.values())
        assert row["chosen_action_gap"] == pytest.approx(best - expected[step.action])
        assert row["best_actions"] == sorted(
            label for label, value in expected.items() if value == best
        )
        conditional = step.reward + policy.environment.discount * _expectation(
            policy, step.next_state, remaining - 1
        )
        assert row["realized_branch_expected_return"] == pytest.approx(conditional)
        assert row["realized_branch_delta"] == pytest.approx(
            conditional - expected[step.action]
        )
    assert explanation["steps"][0]["realized_branch_delta"] != 0


def test_horizon_step_excludes_value_after_truncation():
    graph, environment = _documents()
    environment["horizon"] = 1
    _, episode, corpus, _ = _sample(graph, environment)
    assert episode.steps[0].next_state is not None
    explanation = corpus.explain(episode.id, step=1)
    assert explanation["termination"] == "horizon"
    row = explanation["steps"][0]
    assert row["remaining_steps"] == 1
    assert row["realized_branch_expected_return"] == episode.steps[0].reward
    with pytest.raises(
        FormatError, match="explanation step must be an integer between 1 and 1"
    ):
        corpus.explain(episode.id, step=2)


def test_unrepresentable_impossible_action_does_not_become_a_false_best():
    graph, environment = _documents()
    entries = graph["nodes"]
    next(node for node in entries if node["id"] == "gain")["value"] = 0
    next(node for node in entries if node["id"] == "bias")["value"] = -1000
    environment["states"] = {
        "request": {
            "inputs": {"load": 1},
            "actions": {
                "allocate": {"reward": 1.7e308, "next": "served"},
                "defer": {"reward": 0, "next": None},
            },
        },
        "served": {
            "inputs": {"load": 0},
            "actions": {
                "allocate": {"reward": 0, "next": None},
                "defer": {"reward": 1.7e308, "next": None},
            },
        },
    }
    _, episode, corpus, _ = _sample(graph, environment)
    row = corpus.explain(episode.id)["steps"][0]
    assert row["actions"][0] == {
        "action": "allocate",
        "policy_probability": 0.0,
        "expected_return": None,
    }
    assert row["chosen_action_expected_return"] == 0
    assert row["best_actions"] is None
    assert row["chosen_action_gap"] is None


def test_explanation_cli_selects_requested_step_and_original_source(tmp_path, capsys):
    graph, environment = _documents()
    _, episode, corpus, payload = _sample(graph, environment)
    input_paths = []
    for name, content in (
        ("graph.json", encode(graph).encode()),
        ("environment.json", encode(environment).encode()),
        ("policy.jsonl", payload),
    ):
        path = tmp_path / name
        path.write_bytes(content)
        input_paths.append(str(path))
    command = ("explain", *input_paths, "--episode", episode.id, "--step", "2")
    assert main(command) == 0
    assert decode(capsys.readouterr().out.encode()) == corpus.explain(
        episode.id, step=2
    )
    assert main(("explain", *input_paths, "--episode", "absent")) == 1
    assert "has no episode" in capsys.readouterr().err
