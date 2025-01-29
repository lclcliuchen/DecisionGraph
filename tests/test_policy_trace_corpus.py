from collections.abc import Iterable
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from ldp import policy_trace_corpus
from ldp.decision import DecisionGraph
from ldp.experiment import ReplayMismatch
from ldp.formats import decode, encode
from ldp.policy import CategoricalPolicy, PolicyEnvironment
from ldp.policy_corpus import PolicyCorpusFilter
from ldp.policy_records import PolicyEpisode
from ldp.policy_trace_corpus import PolicyTraceCorpus, main
from ldp.records import read_records
from ldp.values import FormatError

_MANIFEST = Path(__file__).resolve().parents[1] / "examples/service.policy-batch.json"


def _recorded(episodes: Iterable[PolicyEpisode]) -> bytes:
    return "".join(encode(episode.to_dict()) + "\n" for episode in episodes).encode(
        "ascii"
    )


@pytest.fixture
def sample():
    manifest = decode(_MANIFEST.read_bytes())
    raw_graph = manifest["policies"][0]["graph"]
    raw_environment = manifest["holdout"][0]["environment"]
    graph = DecisionGraph.from_dict(raw_graph)
    environment = PolicyEnvironment.from_dict(raw_environment)
    policy = CategoricalPolicy(graph, environment)
    episodes = tuple(
        policy.sample(f"trial-{ordinal}", seed=seed)
        for ordinal, seed in enumerate((2, 7, 2, 3, 7))
    )
    return raw_graph, raw_environment, graph, environment, episodes


def test_duplicated_seeds_are_reported_and_first_episode_selected(sample, tmp_path):
    _, _, graph, environment, episodes = sample
    data = _recorded(episodes)
    corpus = PolicyTraceCorpus.from_payload(graph, environment, data)
    audit = corpus.audit(PolicyCorpusFilter())
    assert audit["verified_episodes"] == audit["selected_episodes"] == 5
    assert audit["distinct_seeds"] == 3
    assert audit["repeated_seeds"] == [
        {"seed": 2, "episodes": 2},
        {"seed": 7, "episodes": 2},
    ]
    assert (
        audit["source_trace_sha256"]
        == audit["selected_trace_sha256"]
        == sha256(data).hexdigest()
    )

    output = tmp_path / "unique.jsonl"
    selected = corpus.export(PolicyCorpusFilter(), output, unique_seeds=True)
    expected = (episodes[0], episodes[1], episodes[3])
    assert selected["written"] == selected["selected_episodes"] == 3
    assert output.read_bytes() == _recorded(expected)
    assert selected["selected_trace_sha256"] == sha256(output.read_bytes()).hexdigest()
    policy = CategoricalPolicy(graph, environment)
    for _, episode in read_records(output, PolicyEpisode.from_dict):
        policy.verify(episode)


def test_trace_filter_uses_verified_decision_fields(sample, tmp_path):
    _, _, graph, environment, episodes = sample
    corpus = PolicyTraceCorpus.from_payload(graph, environment, _recorded(episodes))
    selection = PolicyCorpusFilter(
        max_return=0, state="waiting", action="defer", termination="terminal"
    )
    output = tmp_path / "failed.jsonl"
    result = corpus.export(selection, output)
    assert result["selected_episodes"] == 2
    assert output.read_bytes() == _recorded((episodes[0], episodes[2]))
    assert result["metrics"]["discounted_return"]["mean"] == -0.6
    assert corpus.audit(selection, unique_seeds=True)["selected_episodes"] == 1
    with pytest.raises(FormatError, match="unknown policy trace state"):
        corpus.audit(PolicyCorpusFilter(state="typo"))
    with pytest.raises(FormatError, match="require a policy batch report"):
        corpus.audit(PolicyCorpusFilter(split="holdout"))


def test_substituted_graph_and_environment_are_rejected(sample):
    raw_graph, raw_environment, graph, environment, episodes = sample
    data = _recorded(episodes)
    other_graph = deepcopy(raw_graph)
    next(item for item in other_graph["nodes"] if item["id"] == "bias")["value"] = 2
    with pytest.raises(ReplayMismatch, match=r"line 1.*different graph fingerprint"):
        PolicyTraceCorpus.from_payload(
            DecisionGraph.from_dict(other_graph), environment, data
        )

    other_environment = deepcopy(raw_environment)
    other_environment["discount"] = 0.5
    with pytest.raises(
        ReplayMismatch, match=r"line 1.*different environment fingerprint"
    ):
        PolicyTraceCorpus.from_payload(
            graph, PolicyEnvironment.from_dict(other_environment), data
        )


def test_malformed_duplicate_and_oversized_jsonl_are_rejected(sample, monkeypatch):
    _, _, graph, environment, episodes = sample
    with pytest.raises(FormatError, match=r"line 2.*duplicate episode ID"):
        PolicyTraceCorpus.from_payload(
            graph, environment, _recorded((episodes[0], episodes[0]))
        )
    with pytest.raises(FormatError, match="line 1"):
        PolicyTraceCorpus.from_payload(graph, environment, b'{"seed": 1, "seed": 2}\n')
    with pytest.raises(FormatError, match="contains no episodes"):
        PolicyTraceCorpus.from_payload(graph, environment, b"")
    monkeypatch.setattr(policy_trace_corpus, "_MAX_TRACE_EPISODES", 2)
    with pytest.raises(FormatError, match="exceeds 2 episodes"):
        PolicyTraceCorpus.from_payload(graph, environment, _recorded(episodes))
    monkeypatch.setattr(policy_trace_corpus, "_MAX_TRACE_BYTES", 1)
    with pytest.raises(FormatError, match="exceeds 1 bytes"):
        PolicyTraceCorpus.from_payload(graph, environment, _recorded(episodes))


def test_cli_checks_excluded_source_and_preserves_files(sample, tmp_path, capsys):
    raw_graph, raw_environment, _, _, episodes = sample
    graph, environment, source, output = (
        tmp_path / name
        for name in ("graph.json", "environment.json", "source.jsonl", "selected.jsonl")
    )
    graph.write_text(encode(raw_graph), encoding="utf-8")
    environment.write_text(encode(raw_environment), encoding="utf-8")
    source.write_bytes(_recorded(episodes))
    inputs = (str(graph), str(environment), str(source))
    assert main(("inspect", *inputs, "--unique-seeds")) == 0
    audit = decode(capsys.readouterr().out.encode())
    assert main(("select", *inputs, str(output), "--unique-seeds")) == 0
    result = decode(capsys.readouterr().out.encode())
    assert audit["selected_trace_sha256"] == result["selected_trace_sha256"]
    assert result["selected_trace_sha256"] == sha256(output.read_bytes()).hexdigest()
    assert main(("select", *inputs, str(source))) == 1
    assert "overwrite input" in capsys.readouterr().err

    broken = episodes[-1].to_dict()
    broken["discounted_return"] = 1234
    source.write_bytes(_recorded(episodes[:-1]) + (encode(broken) + "\n").encode())
    before = output.read_bytes()
    assert (
        main(("select", *inputs, str(output), "--min-seed", "2", "--max-seed", "2"))
        == 1
    )
    assert "line 5" in capsys.readouterr().err
    assert output.read_bytes() == before
