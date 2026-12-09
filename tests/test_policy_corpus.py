import os
from copy import deepcopy
from pathlib import Path

import pytest

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import decode, encode
from decisiongraph.policy import CategoricalPolicy
from decisiongraph.policy_batch import PolicyBatchManifest, run_policy_batch
from decisiongraph.policy_corpus import PolicyCorpus, PolicyCorpusFilter, main
from decisiongraph.policy_records import MAX_POLICY_SEED, PolicyEpisode
from decisiongraph.records import read_records
from decisiongraph.values import FormatError

_MANIFEST = Path(__file__).resolve().parents[1] / "examples/service.policy-batch.json"


@pytest.fixture
def campaign(tmp_path):
    manifest = decode(_MANIFEST.read_bytes())
    parsed = PolicyBatchManifest.from_dict(manifest)
    report = run_policy_batch(parsed, tmp_path / "campaign.sqlite").to_dict()
    corpus = PolicyCorpus.from_documents(manifest, report)
    return manifest, report, corpus


def test_audit_groups_returns_actions_and_termination(campaign):
    _, _, corpus = campaign
    audit = corpus.audit(PolicyCorpusFilter(split="holdout", environment="weekend"))
    assert audit["complete"] is True
    assert audit["committed_episodes"] == 24
    assert audit["selected_episodes"] == 8
    baseline, winner = audit["groups"]
    assert baseline == {
        "split": "holdout",
        "policy": "baseline",
        "environment": "weekend",
        "episodes": 4,
        "steps": 8,
        "termination_counts": {"terminal": 4, "horizon": 0},
        "negative_returns": 1,
        "discounted_return": {"min": -0.6, "median": 0.6, "max": 0.6, "mean": 0.3},
        "action_counts": {"defer": 5, "allocate": 3},
        "minimum_action_probability": 0.5,
    }
    assert winner["discounted_return"]["mean"] == pytest.approx(1.2)


def test_horizon_and_valid_unobserved_cohort_in_prefix(campaign, tmp_path):
    manifest, _, _ = campaign
    manifest["training"][0]["environment"]["horizon"] = 1
    parsed = PolicyBatchManifest.from_dict(manifest)
    prefix = run_policy_batch(parsed, tmp_path / "partial.sqlite", max_new_jobs=5)
    corpus = PolicyCorpus.from_documents(manifest, prefix.to_dict())
    audit = corpus.audit(PolicyCorpusFilter(termination="horizon"))
    assert audit["complete"] is False
    assert audit["winner"] is None
    assert audit["committed_episodes"] == audit["selected_episodes"] == 5
    assert sum(row["termination_counts"]["horizon"] for row in audit["groups"]) == 5
    empty = corpus.audit(PolicyCorpusFilter(split="holdout", environment="weekend"))
    assert empty["selected_episodes"] == 0
    assert empty["groups"] == []


def test_seed_and_decision_predicates_share_one_step(campaign):
    _, _, corpus = campaign
    trace = corpus.report.observations[0].trace
    selectors = {
        "policy": "baseline",
        "environment": "weekday",
        "min_seed": trace.seed,
        "max_seed": trace.seed,
    }
    assert [step.action for step in trace.steps] == ["defer", "allocate"]
    selected = corpus.select(
        PolicyCorpusFilter(
            **selectors, state="waiting", action="allocate", max_action_probability=0.5
        )
    )
    assert [x.job.ordinal for x in corpus.verify_selection(selected)] == [0]
    separated = corpus.select(
        PolicyCorpusFilter(**selectors, state="request", action="allocate")
    )
    assert separated["observations"] == []
    probability = corpus.select(
        PolicyCorpusFilter(**selectors, max_action_probability=0.3)
    )
    assert probability["observations"] == []


def test_all_source_traces_are_verified_before_filtering(campaign):
    manifest, report, _ = campaign
    broken = deepcopy(report)
    broken["observations"][2]["trace"]["steps"][0]["reward"] += 1
    with pytest.raises(ReplayMismatch, match="step 1 differs"):
        PolicyCorpus.from_documents(manifest, broken)


def test_receipt_binds_filter_source_and_selected_identities(campaign, tmp_path):
    manifest, _, corpus = campaign
    receipt = corpus.select(
        PolicyCorpusFilter(split="holdout", policy="baseline", max_return=0)
    )
    assert [item.job.ordinal for item in corpus.verify_selection(receipt)] == [17]
    bad = deepcopy(receipt)
    bad["observations"][0]["trace_sha256"] = "0" * 64
    with pytest.raises(ReplayMismatch, match="differs from verified observations"):
        corpus.verify_selection(bad)
    bad = deepcopy(receipt)
    bad["filter"]["max_return"] = 0.6
    with pytest.raises(ReplayMismatch, match="differs from verified observations"):
        corpus.verify_selection(bad)
    prefix = run_policy_batch(
        PolicyBatchManifest.from_dict(manifest),
        tmp_path / "earlier.sqlite",
        max_new_jobs=18,
    )
    earlier = PolicyCorpus.from_documents(manifest, prefix.to_dict())
    with pytest.raises(ReplayMismatch, match="different source report"):
        earlier.verify_selection(receipt)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_seed": True},
        {"max_seed": MAX_POLICY_SEED + 1},
        {"min_seed": 7, "max_seed": 6},
        {"min_return": 1, "max_return": 0},
        {"max_return": float("nan")},
        {"max_action_probability": 1.01},
        {"termination": "failure"},
    ],
)
def test_invalid_filter_is_rejected(kwargs):
    with pytest.raises(FormatError):
        PolicyCorpusFilter(**kwargs)


def test_unknown_cohort_is_not_treated_as_empty(campaign):
    _, _, corpus = campaign
    with pytest.raises(FormatError, match="unknown corpus policy"):
        corpus.audit(PolicyCorpusFilter(policy="unknown"))
    with pytest.raises(FormatError, match="unknown corpus environment"):
        corpus.audit(PolicyCorpusFilter(split="training", environment="weekend"))
    with pytest.raises(FormatError, match="unknown corpus state"):
        corpus.audit(PolicyCorpusFilter(state="typo"))


def test_cli_exports_existing_trace_format_and_preserves_inputs(
    campaign, tmp_path, capsys
):
    manifest, report, corpus = campaign
    source = tmp_path / "campaign.json"
    source.write_text(encode(report), encoding="utf-8")
    selection = tmp_path / "selection.json"
    trace_file = tmp_path / "negative.jsonl"
    args = (str(_MANIFEST), str(source))
    assert main(("inspect", *args, "--split", "holdout", "--max-return", "0")) == 0
    assert decode(capsys.readouterr().out.encode())["selected_episodes"] == 1
    assert (
        main((
            "select",
            *args,
            str(selection),
            "--split",
            "holdout",
            "--max-return",
            "0",
        ))
        == 0
    )
    assert main(("export", *args, str(selection), str(trace_file))) == 0
    episodes = tuple(
        record for _, record in read_records(trace_file, PolicyEpisode.from_dict)
    )
    assert episodes == (corpus.report.observations[17].trace,)
    parsed = PolicyBatchManifest.from_dict(manifest)
    CategoricalPolicy(parsed.policies["baseline"], parsed.holdout["weekend"]).verify(
        episodes[0]
    )

    alias = tmp_path / "alias.json"
    os.link(source, alias)
    assert main(("export", *args, str(selection), str(alias))) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert source.read_text(encoding="utf-8") == encode(report)
    broken = deepcopy(report)
    broken["observations"][0]["trace"]["discounted_return"] = 123
    source.write_text(encode(broken), encoding="utf-8")
    old_output = trace_file.read_bytes()
    assert main(("export", *args, str(selection), str(trace_file))) == 1
    assert trace_file.read_bytes() == old_output


def test_empty_and_mixed_exports_fail_atomically(campaign, tmp_path):
    _, _, corpus = campaign
    output = tmp_path / "rollout.jsonl"
    output.write_bytes(b"previous\n")
    empty = corpus.select(PolicyCorpusFilter(termination="horizon"))
    with pytest.raises(FormatError, match="contains no episodes"):
        corpus.export(empty, output)
    mixed = corpus.select(PolicyCorpusFilter(split="holdout"))
    with pytest.raises(FormatError, match="requires one graph and environment"):
        corpus.export(mixed, output)
    assert output.read_bytes() == b"previous\n"
