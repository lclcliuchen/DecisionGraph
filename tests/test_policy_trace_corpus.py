from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from os import utime
from pathlib import Path

import pytest

from decisiongraph import policy_trace_corpus
from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import decode, encode
from decisiongraph.policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_corpus import PolicyCorpusFilter
from decisiongraph.policy_records import PolicyEpisode
from decisiongraph.policy_trace_corpus import PolicyTraceCorpus, main
from decisiongraph.records import read_records, write_document
from decisiongraph.values import FormatError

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
    expected = sha256(raw).hexdigest()
    streamed = PolicyTraceCorpus.from_file(
        graph, environment, source, expected_source_sha256=expected
    )
    batch = PolicyTraceCorpus.from_payload(
        graph, environment, raw, expected_source_sha256=expected
    )
    assert streamed == batch
    assert streamed.source_trace_sha256 == sha256(raw).hexdigest()
    output = tmp_path / "canonical.jsonl"
    receipt = streamed.export(PolicyCorpusFilter(), output)
    assert receipt["selected_trace_sha256"] == sha256(canonical).hexdigest()
    assert output.read_bytes() == canonical
    with pytest.raises(ReplayMismatch, match="source SHA-256 differs"):
        PolicyTraceCorpus.from_payload(
            graph,
            environment,
            raw,
            expected_source_sha256=sha256(canonical).hexdigest(),
        )
    with pytest.raises(FormatError, match="must be a lowercase SHA-256 digest"):
        PolicyTraceCorpus.from_file(
            graph,
            environment,
            tmp_path / "missing.jsonl",
            expected_source_sha256="A" * 64,
        )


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


def test_streamed_scalar_explanation_matches_corpus_and_checks_the_last_episode(
    sample, tmp_path, capsys
):
    raw_graph, raw_environment, graph, environment, episodes = sample
    graph_path, environment_path, source = (
        tmp_path / name for name in ("graph.json", "environment.json", "source.jsonl")
    )
    write_document(graph_path, raw_graph)
    write_document(environment_path, raw_environment)
    raw = _recorded(episodes).replace(b"\n", b"\r\n")
    source.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    expected = PolicyTraceCorpus.from_file(
        graph, environment, source, expected_source_sha256=digest
    ).explain(episodes[0].id, step=1)
    args = (
        "explain",
        *map(str, (graph_path, environment_path, source)),
        "--episode",
        episodes[0].id,
        "--step",
        "1",
        "--expected-source-sha256",
        digest,
    )
    assert main(args) == 0
    assert capsys.readouterr().out == encode(expected) + "\n"

    source.write_bytes(
        _recorded((*episodes[:-1], replace(episodes[-1], discounted_return=99)))
    )
    assert main(args) == 1
    rejected = capsys.readouterr()
    assert episodes[-1].id in rejected.err
    assert "different discounted return" in rejected.err
    assert not rejected.out


def test_streamed_inspection_keeps_first_matching_seed_order_and_checks_late_exclusions(
    sample, tmp_path, capsys
):
    raw_graph, raw_environment, graph, environment, episodes = sample
    graph_path, environment_path, source = (
        tmp_path / name for name in ("policy.json", "environment.json", "trace.jsonl")
    )
    write_document(graph_path, raw_graph)
    write_document(environment_path, raw_environment)
    ordered = (episodes[3], episodes[1], episodes[0], episodes[2], episodes[4])
    raw = _recorded(ordered).replace(b"\n", b"\r\n")
    source.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    selected = (episodes[3], episodes[0])
    report = PolicyTraceCorpus.from_file(graph, environment, source).audit(
        PolicyCorpusFilter(max_seed=3), unique_seeds=True
    )
    args = (
        "inspect",
        *map(str, (graph_path, environment_path, source)),
        "--max-seed",
        "3",
        "--unique-seeds",
        "--expected-source-sha256",
        digest,
    )
    assert main(args) == 0
    assert capsys.readouterr().out == encode(report) + "\n"
    assert report["verified_episodes"] == 5
    assert report["selected_episodes"] == 2
    assert report["selected_trace_sha256"] == sha256(_recorded(selected)).hexdigest()

    damaged = replace(ordered[-1], discounted_return=99.0)
    source.write_bytes(_recorded((*ordered[:-1], damaged)))
    assert main(args) == 1
    rejected = capsys.readouterr()
    assert "policy trace line 5" in rejected.err
    assert "different discounted return" in rejected.err
    assert not rejected.out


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


def test_cli_checks_excluded_source_and_preserves_files(
    sample, tmp_path, monkeypatch, capsys
):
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
    before = output.read_bytes()
    assert main(("select", *inputs, str(output), "--min-seed", "999")) == 1
    assert "selection contains no episodes" in capsys.readouterr().err
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".decisiongraph-trace-*"))

    broken = episodes[-1].to_dict()
    broken["discounted_return"] = 1234
    source.write_bytes(_recorded(episodes[:-1]) + (encode(broken) + "\n").encode())
    original = PolicyDistribution.verify
    staged = []

    def verify(policy, episode):
        if episode.id == episodes[-1].id:
            staged.extend(tmp_path.glob(".decisiongraph-trace-*"))
            assert output.read_bytes() == before
        original(policy, episode)

    monkeypatch.setattr(PolicyDistribution, "verify", verify)
    assert (
        main(("select", *inputs, str(output), "--min-seed", "2", "--max-seed", "2"))
        == 1
    )
    assert "line 5" in capsys.readouterr().err
    assert output.read_bytes() == before
    assert len(staged) == 1
    assert not staged[0].exists()


def test_cli_source_digest_pin_preserves_selection_after_valid_crlf_rewrite(
    sample,
    tmp_path,
    monkeypatch,
    capsys,
):
    raw_graph, raw_environment, _, _, episodes = sample
    graph, environment, source, output = (
        tmp_path / name
        for name in ("graph.json", "environment.json", "source.jsonl", "selected.jsonl")
    )
    graph.write_text(encode(raw_graph), encoding="utf-8")
    environment.write_text(encode(raw_environment), encoding="utf-8")
    recorded = _recorded(episodes)
    source.write_bytes(recorded)
    inputs = tuple(map(str, (graph, environment, source)))
    assert main(("inspect", *inputs)) == 0
    audit = decode(capsys.readouterr().out.encode())
    pinned = ("--expected-source-sha256", audit["source_trace_sha256"])
    assert main(("select", *inputs, str(output), *pinned)) == 0
    assert decode(capsys.readouterr().out.encode())["written"] == 5
    output.write_bytes(b"previous published selection\n")

    formatted = recorded.replace(b"\n", b"\r\n").removesuffix(b"\r\n")
    source.write_bytes(formatted)
    original = PolicyDistribution.verify
    staged = []

    def verify(policy, episode):
        original(policy, episode)
        if episode.id == episodes[-1].id:
            staged.extend(tmp_path.glob(".decisiongraph-trace-*"))

    with monkeypatch.context() as patch:
        patch.setattr(PolicyDistribution, "verify", verify)
        assert main(("select", *inputs, str(output), *pinned)) == 1
    failed = capsys.readouterr()
    assert "source SHA-256 differs from expected digest" in failed.err
    assert not failed.out
    assert output.read_bytes() == b"previous published selection\n"
    assert len(staged) == 1
    assert not staged[0].exists()

    assert (
        main((
            "select",
            *inputs,
            str(output),
            "--expected-source-sha256",
            sha256(formatted).hexdigest(),
        ))
        == 0
    )
    updated = decode(capsys.readouterr().out.encode())
    assert updated["source_trace_sha256"] == sha256(formatted).hexdigest()
    assert updated["selected_trace_sha256"] == audit["selected_trace_sha256"]
    assert output.read_bytes() == recorded


def test_cli_compare_pins_baseline_and_candidate_sources_separately(
    sample,
    tmp_path,
    capsys,
):
    raw_graph, raw_environment, _, _, episodes = sample
    graph, environment, baseline, candidate = (
        tmp_path / name
        for name in ("graph.json", "environment.json", "before.jsonl", "after.jsonl")
    )
    graph.write_text(encode(raw_graph), encoding="utf-8")
    environment.write_text(encode(raw_environment), encoding="utf-8")
    baseline_raw = _recorded(episodes)
    candidate_raw = _recorded(episodes[1:])
    baseline.write_bytes(baseline_raw)
    candidate.write_bytes(candidate_raw)
    args = tuple(map(str, (graph, environment, baseline, graph, candidate)))
    left_digest = sha256(baseline_raw).hexdigest()
    right_digest = sha256(candidate_raw).hexdigest()
    pins = (
        "--expected-source-sha256",
        left_digest,
        "--expected-candidate-source-sha256",
        right_digest,
    )
    assert main(("compare", *args, *pins)) == 0
    report = decode(capsys.readouterr().out.encode())
    assert report["paired_episodes"] == 3
    assert report["baseline"]["source_trace_sha256"] == left_digest
    assert report["candidate"]["source_trace_sha256"] == right_digest

    assert (
        main((
            "compare",
            *args,
            "--expected-source-sha256",
            left_digest,
            "--expected-candidate-source-sha256",
            left_digest,
        ))
        == 1
    )
    failure = capsys.readouterr()
    assert f"{candidate}: policy trace source SHA-256 differs" in failure.err
    assert not failure.out


@pytest.mark.parametrize("use_domain", [False, True])
def test_cli_source_digest_pin_applies_to_neural_trace_bindings(
    sample,
    tmp_path,
    capsys,
    use_domain,
):
    pytest.importorskip("torch")
    from decisiongraph.neural import NeuralRolloutDomain, PolicyTrainer, TrainerSpec

    _, raw_environment, _, environment, _ = sample
    settings = _MANIFEST.with_name("service.neural.trainer.json")
    spec = TrainerSpec.from_dict(decode(settings.read_bytes()))
    checkpoint = PolicyTrainer(spec, (environment,)).checkpoint()
    actor = checkpoint.actor()
    actor_path = tmp_path / "actor.json"
    environment_path = tmp_path / "environment.json"
    trace_path = tmp_path / "trace.jsonl"
    checkpoint.save(actor_path)
    if use_domain:
        raw_environment = {
            "environment": raw_environment,
            "available_actions": {environment.initial: ["defer"]},
        }
        policy = NeuralRolloutDomain.from_dict(raw_environment).bind(actor)
        flag = "--neural-domain"
    else:
        policy = actor.bind(environment)
        flag = "--neural"
    environment_path.write_text(encode(raw_environment), encoding="utf-8")
    record = _recorded((policy.sample("expected", seed=2),))
    trace_path.write_bytes(record)
    expected = sha256(record).hexdigest()
    args = tuple(map(str, (actor_path, environment_path, trace_path)))
    assert main(("inspect", *args, flag, "--expected-source-sha256", expected)) == 0
    assert decode(capsys.readouterr().out.encode())["source_trace_sha256"] == expected
    assert main(("inspect", *args, flag, "--expected-source-sha256", "0" * 64)) == 1
    failure = capsys.readouterr()
    assert "source SHA-256 differs" in failure.err
    assert not failure.out
