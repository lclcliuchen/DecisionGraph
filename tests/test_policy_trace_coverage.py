import math
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import decode, encode
from decisiongraph.policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_trace_corpus import PolicyTraceCorpus, main
from decisiongraph.records import write_document, write_traces
from decisiongraph.values import FormatError

_MANIFEST = (
    Path(__file__).resolve().parents[1] / "examples/service.neural-on-policy.json"
)


def _environment():
    terminal = {
        action: {"reward": 0.0, "next": None}
        for action in ("allocate", "defer", "hold")
    }
    return {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "intake",
        "horizon": 3,
        "discount": 0.7,
        "states": {
            "intake": {
                "inputs": {"load": 1},
                "actions": {
                    "allocate": {
                        "outcomes": [
                            {"weight": 3, "reward": 0.1, "next": "intake"},
                            {"weight": 1, "reward": 0.2, "next": None},
                        ],
                    },
                    "defer": {"reward": 0.5, "next": "detour"},
                    "hold": {"reward": 0.4, "next": "unseen"},
                },
            },
            "detour": {"inputs": {"load": 0}, "actions": terminal},
            "unseen": {"inputs": {"load": 0}, "actions": terminal},
        },
    }


@pytest.fixture
def scalar_source(tmp_path):
    logits = {"allocate": 0.0, "defer": -32.0, "hold": -1000.0}
    graph_document = {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "load", "op": "input", "name": "load", "type": "number"},
            *(
                {"id": action, "op": "literal", "value": logit}
                for action, logit in logits.items()
            ),
        ],
        "outputs": {action: action for action in logits},
    }
    graph = DecisionGraph.from_dict(graph_document)
    environment_document = _environment()
    environment = PolicyEnvironment.from_dict(environment_document)
    policy = CategoricalPolicy(graph, environment)
    first = policy.sample("terminal", seed=0)
    second = policy.sample("cutoff", seed=3)
    traces = (first, second, replace(first, id="repeated"))
    paths = tuple(
        tmp_path / name for name in ("graph.json", "environment.json", "source.jsonl")
    )
    write_document(paths[0], graph_document)
    write_document(paths[1], environment_document)
    write_traces(paths[2], traces)
    corpus = PolicyTraceCorpus.from_payload(graph, environment, paths[2].read_bytes())
    return corpus, traces, paths


def test_coverage_counts_each_seed_once_by_default(scalar_source):
    corpus, traces, _ = scalar_source
    assert traces[0].terminated
    assert not traces[1].terminated
    assert traces[1].steps[-1].next_state == "intake"
    audit = corpus.coverage()
    assert audit["verified_episodes"] == 3
    assert audit["distinct_seeds"] == audit["included_episodes"] == 2
    assert audit["excluded_repeated_episodes"] == 1
    assert audit["terminal"]["recorded_count"] == 1
    assert audit["horizon_cutoff"]["recorded_count"] == 1
    assert audit["steps"]["recorded_count"] == 4
    assert audit["steps"]["recorded_per_episode"] == 2.0
    rows = {row["state"]: row for row in audit["states"]}
    initial = {row["action"]: row for row in rows["intake"]["actions"]}
    assert initial["hold"]["status"] == "zero_probability"
    assert initial["defer"]["status"] == "unobserved"
    assert 0 < initial["defer"]["expected_per_episode"] < 1e-12
    assert rows["detour"]["reachable"]
    assert not rows["unseen"]["reachable"]
    assert initial["allocate"]["status"] == "observed"
    assert initial["allocate"]["outcomes"][0]["recorded_count"] == 3
    assert initial["allocate"]["outcomes"][1]["recorded_count"] == 1

    repetitions = corpus.coverage(include_repeated_seeds=True)
    assert repetitions["included_episodes"] == 3
    assert repetitions["excluded_repeated_episodes"] == 0
    assert repetitions["terminal"]["recorded_count"] == 2
    assert repetitions["steps"]["recorded_count"] == 5
    assert (
        repetitions["steps"]["expected_per_episode"]
        == audit["steps"]["expected_per_episode"]
    )
    with pytest.raises(FormatError, match="include_repeated_seeds must be a boolean"):
        corpus.coverage(include_repeated_seeds=1)


def _paths(policy, state, remaining):
    """Exhaustively enumerate complete paths on the small test domain."""
    for action, p_action in policy.probabilities[state].items():
        if p_action == 0:
            continue
        for ordinal, edge in enumerate(
            policy.environment.states[state].actions[action]
        ):
            step = ((state, action, ordinal),)
            weight = p_action * edge.probability
            if edge.next_state is None:
                yield step, weight, "terminal"
            elif remaining == 1:
                yield step, weight, "horizon_cutoff"
            else:
                for tail, probability, limit in _paths(
                    policy, edge.next_state, remaining - 1
                ):
                    yield step + tail, weight * probability, limit


def _expected_counts(policy):
    visits = defaultdict(list)
    endings = defaultdict(list)
    for path, mass, limit in _paths(
        policy, policy.environment.initial, policy.environment.horizon
    ):
        endings[limit].append(mass)
        for step in path:
            visits[step].append(mass)
    return (
        {step: math.fsum(weights) for step, weights in visits.items()},
        {limit: math.fsum(weights) for limit, weights in endings.items()},
    )


def _masked_source(tmp_path):
    torch = pytest.importorskip("torch")
    from decisiongraph.neural import NeuralRolloutDomain, PolicyTrainer, TrainerSpec

    settings = decode(_MANIFEST.read_bytes())["trainer"]
    domain_document = {
        "environment": _environment(),
        "available_actions": {"intake": ["allocate", "defer"], "unseen": ["allocate"]},
    }
    domain = NeuralRolloutDomain.from_dict(domain_document)
    trainer = PolicyTrainer(TrainerSpec.from_dict(settings), (domain.environment,))
    with torch.no_grad():
        for param in trainer.actor.parameters():
            param.zero_()
        trainer.actor.biases[-1][trainer.actor.spec.actions.index("defer")] = -32
    policy = domain.bind(trainer.actor)
    traces = (policy.sample("terminal", seed=0), policy.sample("cutoff", seed=3))
    checkpoint, domain_path, trace_path = (
        tmp_path / name for name in ("actor.json", "domain.json", "masked.jsonl")
    )
    trainer.checkpoint().save(checkpoint)
    write_document(domain_path, domain_document)
    write_traces(trace_path, traces)
    return domain, policy, traces, (checkpoint, domain_path, trace_path)


def _assert_expected_outcomes(row, counts, recorded):
    for action in row["actions"]:
        for outcome in action["outcomes"]:
            key = (row["state"], action["action"], outcome["outcome"])
            assert outcome["expected_per_episode"] == pytest.approx(
                counts.get(key, 0.0), rel=2e-14, abs=0
            )
            assert outcome["recorded_count"] == recorded[key]


def test_masked_expected_coverage_matches_exhaustive_paths(tmp_path, capsys):
    domain, policy, traces, paths = _masked_source(tmp_path)
    assert main(("coverage", *map(str, paths), "--neural-domain")) == 0
    output = capsys.readouterr().out
    materialized = PolicyTraceCorpus._from_distribution(
        policy, paths[2], masks=domain.masks, domain_sha256=domain.fingerprint
    ).coverage()
    assert output == encode(materialized) + "\n"
    report = decode(output.encode())
    assert report["domain_sha256"] == domain.fingerprint
    assert report["graph_sha256"] == policy.fingerprint
    counts, endings = _expected_counts(policy)
    recorded = Counter(
        (step.state, step.action, step.outcome)
        for trace in traces
        for step in trace.steps
    )
    for state in report["states"]:
        _assert_expected_outcomes(state, counts, recorded)
    for limit, expected in endings.items():
        assert report[limit]["expected_per_episode"] == pytest.approx(expected)
    assert report["steps"]["expected_per_episode"] == pytest.approx(
        math.fsum(counts.values())
    )
    initial = next(row for row in report["states"] if row["state"] == "intake")
    by_action = {row["action"]: row for row in initial["actions"]}
    assert by_action["hold"]["status"] == "unavailable"
    assert by_action["hold"]["expected_per_episode"] == 0.0
    assert by_action["defer"]["status"] == "unobserved"
    assert by_action["defer"]["expected_per_episode"] > 0


def test_positive_probability_path_survives_visit_mass_underflow(scalar_source):
    _, _, (graph_path, environment_path, _) = scalar_source
    graph_document = decode(graph_path.read_bytes())
    defer = next(node for node in graph_document["nodes"] if node["id"] == "defer")
    defer["value"] = -400
    environment_document = decode(environment_path.read_bytes())
    environment_document["states"]["detour"]["actions"]["defer"]["next"] = "unseen"
    graph = DecisionGraph.from_dict(graph_document)
    environment = PolicyEnvironment.from_dict(environment_document)
    policy = CategoricalPolicy(graph, environment)
    probability = policy.probabilities["intake"]["defer"]
    assert probability > 0
    assert probability * probability == 0.0
    trace = policy.sample("only-sample", seed=3)
    corpus = PolicyTraceCorpus.from_payload(
        graph, environment, (encode(trace.to_dict()) + "\n").encode("ascii")
    )
    unseen = corpus.coverage(state="unseen")["states"][0]
    assert unseen["reachable"]
    assert unseen["expected_per_episode"] == 0.0
    assert unseen["actions"][0]["status"] == "unobserved"


def test_coverage_limits_rows_and_replays_entire_source(
    scalar_source, monkeypatch, capsys
):
    corpus, traces, paths = scalar_source
    monkeypatch.setattr("decisiongraph.policy_trace_coverage._MAX_COVERAGE_ROWS", 9)
    args = ("coverage", *map(str, paths))
    assert main(args) == 1
    assert "exceeds 9 action and outcome rows" in capsys.readouterr().err
    assert main((*args, "--state", "unavailable")) == 1
    assert "unknown policy trace state" in capsys.readouterr().err
    assert main((*args, "--state", "detour", "--include-repeated-seeds")) == 0
    assert decode(capsys.readouterr().out.encode()) == corpus.coverage(
        state="detour", include_repeated_seeds=True
    )
    damaged = traces[2].to_dict()
    damaged["steps"][0]["reward"] = -3
    full = (*[trace.to_dict() for trace in traces[:2]], damaged)
    paths[2].write_text("".join(encode(row) + "\n" for row in full), encoding="ascii")
    assert main((*args, "--state", "detour")) == 1
    assert "line 3" in capsys.readouterr().err


def test_streamed_coverage_binds_raw_source_and_refuses_late_replacement(
    scalar_source, monkeypatch, capsys
):
    corpus, traces, paths = scalar_source
    source = paths[2]
    raw = source.read_bytes()
    pin = ("--expected-source-sha256", sha256(raw).hexdigest())
    args = ("coverage", *map(str, paths), "--state", "intake", *pin)
    assert main(args) == 0
    assert capsys.readouterr().out == encode(corpus.coverage(state="intake")) + "\n"

    source.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert main(args) == 1
    refused = capsys.readouterr()
    assert "source SHA-256 differs" in refused.err
    assert not refused.out
    source.write_bytes(raw)

    original = PolicyDistribution.verify

    def verify(policy, episode):
        original(policy, episode)
        if episode.id == traces[-1].id:
            other = source.with_suffix(".replacement")
            other.write_bytes(raw)
            other.replace(source)

    monkeypatch.setattr(PolicyDistribution, "verify", verify)
    assert main(args) == 1
    mutated = capsys.readouterr()
    assert "policy trace source changed during replay" in mutated.err
    assert not mutated.out
