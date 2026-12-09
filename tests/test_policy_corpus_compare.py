import math
from copy import deepcopy
from pathlib import Path

import pytest

from decisiongraph.formats import decode, encode
from decisiongraph.policy_batch import PolicyBatchManifest, run_policy_batch
from decisiongraph.policy_corpus import PolicyCorpus, main
from decisiongraph.policy_corpus_compare import compare_policy_cohorts
from decisiongraph.values import FormatError

_MANIFEST = Path(__file__).resolve().parents[1] / "examples/service.policy-batch.json"


def _corpus(tmp_path, *, prefix=None, source=None):
    raw = source if source is not None else decode(_MANIFEST.read_bytes())
    manifest = PolicyBatchManifest.from_dict(raw)
    report = run_policy_batch(
        manifest,
        tmp_path / "campaign.sqlite",
        max_new_jobs=manifest.reserved_episodes if prefix is None else prefix,
    )
    return PolicyCorpus.from_documents(raw, report.to_dict())


def _holdout(corpus, *, candidate="load-aware"):
    return compare_policy_cohorts(
        corpus,
        split="holdout",
        baseline="baseline",
        candidate=candidate,
        environment="weekend",
    )


def test_matched_holdout_returns_and_first_divergence(tmp_path):
    corpus = _corpus(tmp_path)
    result = _holdout(corpus)
    comparison = result["environments"][0]
    assert result["scheduled"] == {"baseline": True, "load-aware": True}
    assert comparison["expected_pairs"] == comparison["paired_episodes"] == 4
    assert comparison["baseline_only"] == comparison["candidate_only"] == []
    assert [pair["return_change"] for pair in comparison["pairs"]] == pytest.approx([
        0.8,
        2,
        0,
        0.8,
    ])
    assert comparison["mean_return_change"] == pytest.approx(0.9)
    assert comparison["standard_error"] == pytest.approx(math.sqrt(2.04 / 12))
    assert (comparison["improved"], comparison["regressed"], comparison["tied"]) == (
        3,
        0,
        1,
    )
    difference = comparison["pairs"][0]["first_divergence"]
    assert (difference["step"], difference["reason"]) == (1, "action")
    assert (
        difference["baseline"]["state"] == difference["candidate"]["state"] == "request"
    )
    assert difference["baseline"]["action"] == "defer"
    assert difference["candidate"]["action"] == "allocate"
    assert comparison["pairs"][2]["first_divergence"] is None


def test_verified_prefix_keeps_unmatched_seeds_out_of_pair_metrics(tmp_path):
    corpus = _corpus(tmp_path, prefix=18)
    result = _holdout(corpus)
    assert result["complete"] is False
    comparison = result["environments"][0]
    assert comparison["expected_pairs"] == 4
    assert comparison["paired_episodes"] == 0
    assert [pair["replicate"] for pair in comparison["baseline_only"]] == [0, 1]
    assert [entry["seed"] for entry in comparison["baseline_only"]] == [
        observation.trace.seed for observation in corpus.report.observations[16:18]
    ]
    assert comparison["candidate_only"] == []
    assert comparison["mean_return_change"] is comparison["standard_error"] is None


def test_training_comparison_can_reverse_named_policies(tmp_path):
    corpus = _corpus(tmp_path, prefix=5)
    result = compare_policy_cohorts(
        corpus,
        split="training",
        baseline="load-aware",
        candidate="baseline",
        environment="weekday",
    )
    comparison = result["environments"][0]
    assert result["scheduled"] == {"load-aware": True, "baseline": True}
    assert comparison["paired_episodes"] == 1
    assert [entry["replicate"] for entry in comparison["candidate_only"]] == [1, 2, 3]
    assert comparison["baseline_only"] == []
    assert comparison["mean_return_change"] == 0
    assert comparison["standard_error"] is None


def test_holdout_excludes_valid_policies_that_were_not_scheduled(tmp_path):
    manifest = decode(_MANIFEST.read_bytes())
    other = deepcopy(manifest["policies"][0])
    other["id"] = "control-copy"
    manifest["policies"].append(other)
    manifest["max_total_steps"] = 64
    corpus = _corpus(tmp_path, source=manifest)
    result = _holdout(corpus, candidate="control-copy")
    comparison = result["environments"][0]
    assert result["complete"] is True
    assert result["scheduled"] == {"baseline": True, "control-copy": False}
    assert comparison["expected_pairs"] == comparison["paired_episodes"] == 0
    assert len(comparison["baseline_only"]) == 4


def test_overflowing_return_change_retains_the_paired_ordering(tmp_path):
    manifest = decode(_MANIFEST.read_bytes())
    manifest["training"] = manifest["training"][:1]
    for group, amount in (("training", 1e308), ("holdout", 1.1e308)):
        environment = manifest[group][0]["environment"]
        environment["horizon"] = 1
        environment["states"] = {
            "request": {
                "inputs": {"load": 1},
                "actions": {
                    "allocate": {"reward": amount, "next": None},
                    "defer": {"reward": -amount, "next": None},
                },
            },
        }
    for policy, bias in zip(manifest["policies"], (-1000, 1000), strict=True):
        nodes = policy["graph"]["nodes"]
        next(item for item in nodes if item["id"] == "gain")["value"] = 0
        next(item for item in nodes if item["id"] == "bias")["value"] = bias
    comparison = _holdout(_corpus(tmp_path, source=manifest))["environments"][0]
    assert comparison["improved"] == comparison["unrepresentable_return_changes"] == 4
    assert comparison["mean_return_change"] is comparison["standard_error"] is None
    assert all(pair["return_change"] is None for pair in comparison["pairs"])
    encode(comparison)


def test_comparison_cli_and_validation(tmp_path, capsys):
    corpus = _corpus(tmp_path)
    report = tmp_path / "report.json"
    report.write_text(encode(corpus.report.to_dict()), encoding="utf-8")
    args = (
        "compare",
        str(_MANIFEST),
        str(report),
        "--split",
        "holdout",
        "--baseline",
        "baseline",
    )
    assert main((*args, "--candidate", "load-aware", "--environment", "weekend")) == 0
    assert decode(capsys.readouterr().out.encode()) == _holdout(corpus)
    assert main((*args, "--candidate", "baseline")) == 1
    assert "two distinct policies" in capsys.readouterr().err
    with pytest.raises(FormatError, match="unknown corpus environment"):
        compare_policy_cohorts(
            corpus,
            split="training",
            baseline="baseline",
            candidate="load-aware",
            environment="weekend",
        )
