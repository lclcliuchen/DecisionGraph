import hashlib
import math
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main as decisiongraph_main
from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import decode, encode
from decisiongraph.policy import CategoricalPolicy, PolicyEnvironment
from decisiongraph.policy_records import PolicyEpisode
from decisiongraph.policy_trace_compare import compare_policy_traces
from decisiongraph.policy_trace_corpus import PolicyTraceCorpus, main
from decisiongraph.records import read_records, write_document, write_traces

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_GRAPH = _EXAMPLES / "service.policy.graph.json"
_ENVIRONMENT = _EXAMPLES / "service.policy.environment.json"
_ON_POLICY = _EXAMPLES / "service.neural-on-policy.json"


def _rows(path):
    return tuple(row for _, row in read_records(path, PolicyEpisode.from_dict))


@pytest.fixture
def scalar_pair(tmp_path, capsys):
    candidate = tmp_path / "candidate.json"
    graph = decode(_GRAPH.read_bytes())
    next(node for node in graph["nodes"] if node["id"] == "bias")["value"] = 2
    write_document(candidate, graph)
    baseline_trace = tmp_path / "baseline.jsonl"
    candidate_trace = tmp_path / "candidate.jsonl"
    for policy, start, trace in (
        (_GRAPH, 2, baseline_trace),
        (candidate, 3, candidate_trace),
    ):
        assert (
            decisiongraph_main((
                "policy-sample",
                str(policy),
                str(_ENVIRONMENT),
                str(trace),
                "--seed",
                str(start),
                "--count",
                "4",
            ))
            == 0
        )
        rows = _rows(trace)
        write_traces(trace, (*rows, replace(rows[1], id=f"{trace.stem}-copy")))
    capsys.readouterr()
    return _GRAPH, _ENVIRONMENT, baseline_trace, candidate, candidate_trace


def test_pairing_counts_only_verified_distinct_shared_seeds(scalar_pair, capsys):
    args = ("compare", *map(str, scalar_pair))
    assert main(args) == 0
    output = capsys.readouterr().out
    environment = PolicyEnvironment.from_dict(decode(scalar_pair[1].read_bytes()))
    materialized = [
        PolicyTraceCorpus.from_file(DecisionGraph.load(graph), environment, trace)
        for graph, trace in (
            (scalar_pair[0], scalar_pair[2]),
            (scalar_pair[3], scalar_pair[4]),
        )
    ]
    assert output == encode(compare_policy_traces(*materialized)) + "\n"
    report = decode(output.encode())
    left = _rows(scalar_pair[2])
    right = _rows(scalar_pair[4])
    left_by_seed = {row.seed: row for row in left[:4]}
    right_by_seed = {row.seed: row for row in right[:4]}
    wanted = [3, 4, 5]
    assert [row["seed"] for row in report["pairs"]] == wanted
    assert report["paired_episodes"] == len(wanted)
    assert report["baseline_only"] == [{"seed": 2, "id": left[0].id}]
    assert report["candidate_only"] == [{"seed": 6, "id": right[3].id}]
    assert report["baseline"]["repeated_seeds"] == [
        {"seed": 3, "included_id": left[1].id, "excluded_ids": [left[-1].id]}
    ]
    assert report["candidate"]["repeated_seeds"] == [
        {"seed": 4, "included_id": right[1].id, "excluded_ids": [right[-1].id]}
    ]
    for label, path in (("baseline", scalar_pair[2]), ("candidate", scalar_pair[4])):
        assert (
            report[label]["source_trace_sha256"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
        assert report[label]["verified_episodes"] == 5

    changes = [
        right_by_seed[seed].discounted_return - left_by_seed[seed].discounted_return
        for seed in wanted
    ]
    average = math.fsum(changes) / len(wanted)
    standard_error = math.sqrt(
        math.fsum((value - average) ** 2 for value in changes)
        / (len(wanted) * (len(wanted) - 1))
    )
    assert report["mean_return_change"] == pytest.approx(average)
    assert report["standard_error"] == pytest.approx(standard_error)
    assert [row["return_change"] for row in report["pairs"]] == changes
    seed_five = report["pairs"][2]["first_divergence"]
    assert seed_five["step"] == 1
    assert seed_five["reason"] == "action"
    assert seed_five["baseline"]["action"] == "defer"
    assert seed_five["candidate"]["action"] == "allocate"


def test_disjoint_seeds_return_unmatched_rows_and_null_statistics(scalar_pair, capsys):
    candidate_path = scalar_pair[4]
    rows = _rows(candidate_path)
    write_traces(candidate_path, (rows[3],))
    assert main(("compare", *map(str, scalar_pair))) == 0
    result = decode(capsys.readouterr().out.encode())
    assert result["pairs"] == []
    assert result["mean_return_change"] is None
    assert result["standard_error"] is None
    assert [row["seed"] for row in result["baseline_only"]] == [2, 3, 4, 5]
    assert [row["seed"] for row in result["candidate_only"]] == [6]


@pytest.mark.parametrize("source_index", [2, 4])
def test_duplicate_with_corrupt_payload_is_replayed_before_pairing(
    scalar_pair, capsys, source_index
):
    source = scalar_pair[source_index]
    rows = [row.to_dict() for row in _rows(source)]
    rows[-1]["steps"][0]["reward"] = 99
    source.write_text("".join(encode(row) + "\n" for row in rows), encoding="ascii")
    assert main(("compare", *map(str, scalar_pair))) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "policy trace line 5" in captured.err


def _single_pair_source(environment_document, bias):
    graph_document = decode(_GRAPH.read_bytes())
    next(node for node in graph_document["nodes"] if node["id"] == "bias")["value"] = (
        bias
    )
    graph = DecisionGraph.from_dict(graph_document)
    environment = PolicyEnvironment.from_dict(environment_document)
    trace = CategoricalPolicy(graph, environment).sample("sample", seed=5)
    return PolicyTraceCorpus.from_payload(
        graph, environment, (encode(trace.to_dict()) + "\n").encode("ascii")
    )


def test_numeric_overflow_keeps_both_returns_and_qualified_counts():
    environment = decode(_ENVIRONMENT.read_bytes())
    environment["horizon"] = 1
    actions = environment["states"]["request"]["actions"]
    actions["allocate"]["reward"] = 1.7e308
    actions["defer"]["reward"] = -1.7e308
    baseline = _single_pair_source(environment, -1000)
    candidate = _single_pair_source(environment, 1000)
    result = compare_policy_traces(baseline, candidate)
    assert result["pairs"][0]["baseline_return"] == -1.7e308
    assert result["pairs"][0]["candidate_return"] == 1.7e308
    assert result["pairs"][0]["return_change"] is None
    assert result["mean_return_change"] is None
    assert result["standard_error"] is None
    assert result["improved"] == result["unrepresentable_return_changes"] == 1
    environment["discount"] = 0.25
    different = _single_pair_source(environment, 1000)
    with pytest.raises(ReplayMismatchError, match="different environment fingerprints"):
        compare_policy_traces(baseline, different)


def _masked_pair(tmp_path):
    pytest.importorskip("torch")
    from decisiongraph.neural import NeuralOnPolicyManifest, PolicyTrainer

    settings = decode(_ON_POLICY.read_bytes())
    settings.update(epochs=1, repetitions=2)
    plan = NeuralOnPolicyManifest.from_dict(settings)
    baseline, candidate = tmp_path / "initial.json", tmp_path / "trained.json"
    environments = tuple(domain.environment for domain in plan.training.values())
    PolicyTrainer(plan.spec, environments).checkpoint().save(baseline)
    manifest, report = tmp_path / "manifest.json", tmp_path / "fit.json"
    write_document(manifest, settings)
    assert (
        decisiongraph_main((
            "neural-policy-train",
            str(manifest),
            str(tmp_path / "fit.sqlite3"),
            str(report),
            "--actor",
            str(candidate),
        ))
        == 0
    )
    holdout = settings["holdout"][0]
    domain = tmp_path / "domain.json"
    write_document(domain, holdout["domain"])
    rows = decode(report.read_bytes())["observations"]
    paths = []
    for label in ("baseline", "trained"):
        path = tmp_path / f"{label}.jsonl"
        write_traces(
            path,
            (
                PolicyEpisode.from_dict(row["trace"])
                for row in rows
                if (row["split"], row["policy"], row["environment"])
                == ("holdout", label, holdout["id"])
            ),
        )
        paths.append(path)
    return baseline, domain, paths[0], candidate, paths[1]


def test_masked_holdout_pairing_replays_both_frozen_actors(tmp_path, capsys):
    paths = _masked_pair(tmp_path)
    capsys.readouterr()
    args = ("compare", *map(str, paths), "--neural-domain")
    assert main(args) == 0
    report = decode(capsys.readouterr().out.encode())
    left, right = _rows(paths[2]), _rows(paths[4])
    assert report["paired_episodes"] == len(left) == len(right) == 2
    assert report["baseline"]["graph_sha256"] == left[0].graph_fingerprint
    assert report["candidate"]["graph_sha256"] == right[0].graph_fingerprint
    assert report["baseline"]["graph_sha256"] != report["candidate"]["graph_sha256"]
    assert report["baseline"]["domain_sha256"] == report["candidate"]["domain_sha256"]
    assert [item["seed"] for item in report["pairs"]] == sorted(
        row.seed for row in left
    )
    assert report["candidate_only"] == report["baseline_only"] == []

    wrong_actor = (*paths[:3], paths[0], paths[4])
    assert main(("compare", *map(str, wrong_actor), "--neural-domain")) == 1
    assert "different graph fingerprint" in capsys.readouterr().err
