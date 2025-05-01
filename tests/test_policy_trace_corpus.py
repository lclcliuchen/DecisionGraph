from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from os import utime
from pathlib import Path

import pytest

from ldp import policy_trace_corpus
from ldp.decision import DecisionGraph
from ldp.experiment import ReplayMismatch
from ldp.formats import decode, encode
from ldp.policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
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


def test_streaming_file_keeps_source_bytes_and_canonical_export_distinct(
    sample, tmp_path, monkeypatch
):
    _, _, graph, environment, episodes = sample
    canonical = _recorded(episodes)
    raw = b"  " + canonical.replace(b"\n", b"\r\n").rstrip(b"\r\n")
    source = tmp_path / "formatted.jsonl"
    source.write_bytes(raw)
    monkeypatch.setattr(policy_trace_corpus, "_MAX_TRACE_BYTES", len(raw))
    streamed = PolicyTraceCorpus.from_file(graph, environment, source)
    batch = PolicyTraceCorpus.from_payload(graph, environment, raw)
    assert streamed == batch
    assert streamed.source_trace_sha256 == sha256(raw).hexdigest()
    output = tmp_path / "canonical.jsonl"
    receipt = streamed.export(PolicyCorpusFilter(), output)
    assert receipt["selected_trace_sha256"] == sha256(canonical).hexdigest()
    assert output.read_bytes() == canonical


def test_streaming_file_rechecks_utf8_identity_and_limits(
    sample, tmp_path, monkeypatch
):
    _, _, graph, environment, episodes = sample
    source = tmp_path / "bounded.jsonl"
    source.write_bytes(_recorded(episodes[:1]) + b'{"input":"\xff"}\n')
    with pytest.raises(FormatError, match=r"line 2.*invalid JSON"):
        PolicyTraceCorpus.from_file(graph, environment, source)
    source.write_bytes(_recorded((episodes[0], episodes[0])))
    with pytest.raises(FormatError, match=r"line 2.*duplicate episode ID"):
        PolicyTraceCorpus.from_file(graph, environment, source)
    data = _recorded(episodes)
    source.write_bytes(data)
    monkeypatch.setattr(policy_trace_corpus, "_MAX_TRACE_EPISODES", 2)
    with pytest.raises(FormatError, match="exceeds 2 episodes"):
        PolicyTraceCorpus.from_file(graph, environment, source)
    monkeypatch.setattr(policy_trace_corpus, "_MAX_TRACE_BYTES", len(data) - 1)
    with pytest.raises(FormatError, match=rf"exceeds {len(data) - 1:,} bytes"):
        PolicyTraceCorpus.from_file(graph, environment, source)


@pytest.mark.parametrize("mutation", ["append", "rewrite"])
def test_cli_rejects_source_revision_changes_before_publishing(
    sample, tmp_path, monkeypatch, capsys, mutation
):
    raw_graph, raw_environment, _, _, episodes = sample
    graph, environment, source, output = (
        tmp_path / name
        for name in ("graph.json", "environment.json", "source.jsonl", "selected.jsonl")
    )
    graph.write_text(encode(raw_graph), encoding="utf-8")
    environment.write_text(encode(raw_environment), encoding="utf-8")
    data = _recorded(episodes)
    source.write_bytes(data)
    before = source.stat()
    output.write_bytes(b"prior verified selection\n")
    original = PolicyDistribution.verify
    changed = (
        data + _recorded((replace(episodes[0], id="valid-appended-episode"),))
        if mutation == "append"
        else _recorded((replace(episodes[0], id="other-0"), *episodes[1:]))
    )

    def verify(policy, episode):
        original(policy, episode)
        if episode.id == episodes[0].id:
            if mutation == "rewrite":
                with source.open("r+b") as handle:
                    handle.write(changed)
                utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
            else:
                with source.open("ab") as handle:
                    handle.write(changed[len(data) :])

    monkeypatch.setattr(PolicyDistribution, "verify", verify)
    assert main(("select", *map(str, (graph, environment, source, output)))) == 1
    assert "source changed during replay" in capsys.readouterr().err
    assert output.read_bytes() == b"prior verified selection\n"
    assert source.read_bytes() == changed
    if mutation == "rewrite":
        assert source.stat().st_size == before.st_size
        assert source.stat().st_mtime_ns == before.st_mtime_ns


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
