from copy import deepcopy
from pathlib import Path

import pytest

from decisiongraph.formats import decode, encode
from decisiongraph.policy_batch import PolicyBatchManifest, run_policy_batch
from decisiongraph.policy_corpus import PolicyCorpus, main
from decisiongraph.policy_corpus_runs import compare_policy_runs

_MANIFEST = Path(__file__).resolve().parents[1] / "examples/service.policy-batch.json"


def _manifest():
    return decode(_MANIFEST.read_bytes())


def _run(raw, path, *, limit=None):
    manifest = PolicyBatchManifest.from_dict(raw)
    report = run_policy_batch(
        manifest,
        path,
        max_new_jobs=manifest.reserved_episodes if limit is None else limit,
    )
    return PolicyCorpus.from_documents(raw, report.to_dict())


def _compare(baseline, candidate, *, policy="baseline", environment="weekend"):
    return compare_policy_runs(
        baseline,
        candidate,
        split="holdout",
        baseline="baseline",
        candidate=policy,
        environment=environment,
    )


def test_independent_runs_pair_shared_seeds_across_changed_policy_weights(tmp_path):
    baseline = _run(_manifest(), tmp_path / "old.sqlite")
    changed = _manifest()
    changed["policies"][0]["graph"] = deepcopy(changed["policies"][1]["graph"])
    changed["repetitions"] = 3
    candidate = _run(changed, tmp_path / "new.sqlite")
    report = _compare(baseline, candidate)
    left, right = report["baseline"], report["candidate"]
    comparison = report["environments"][0]
    assert left["policy"] == right["policy"] == "baseline"
    assert left["graph_sha256"] != right["graph_sha256"]
    assert left["report_sha256"] == baseline.report_sha256
    assert right["report_sha256"] == candidate.report_sha256
    assert left["complete"] is right["complete"] is True
    assert comparison["alignment"] == "same_environment"
    assert (
        comparison["baseline_environment_sha256"]
        == comparison["candidate_environment_sha256"]
    )
    assert (
        comparison["baseline_expected_episodes"]
        == comparison["baseline_observed_episodes"]
        == 4
    )
    assert (
        comparison["candidate_expected_episodes"]
        == comparison["candidate_observed_episodes"]
        == 3
    )
    assert (
        comparison["observed_seed_overlap"]
        == comparison["expected_pairs"]
        == comparison["paired_episodes"]
        == 3
    )
    assert [item["replicate"] for item in comparison["baseline_only"]] == [3]
    assert comparison["candidate_only"] == []
    assert comparison["mean_return_change"] == pytest.approx(2.8 / 3)
    assert (comparison["improved"], comparison["tied"]) == (2, 1)


def test_equal_labels_and_seeds_do_not_pair_changed_environment(tmp_path):
    baseline = _run(_manifest(), tmp_path / "old.sqlite")
    changed = _manifest()
    changed["holdout"][0]["environment"]["states"]["waiting"]["actions"]["defer"][
        "reward"
    ] += 0.25
    comparison = _compare(baseline, _run(changed, tmp_path / "new.sqlite"))[
        "environments"
    ][0]
    assert comparison["alignment"] == "different_environment"
    assert (
        comparison["baseline_environment_sha256"]
        != comparison["candidate_environment_sha256"]
    )
    assert comparison["observed_seed_overlap"] == 4
    assert comparison["expected_pairs"] == comparison["paired_episodes"] == 0
    assert len(comparison["baseline_only"]) == len(comparison["candidate_only"]) == 4
    assert comparison["mean_return_change"] is None


def test_different_seed_roots_report_no_common_pairs(tmp_path):
    baseline = _run(_manifest(), tmp_path / "old.sqlite")
    changed = _manifest()
    changed["seed"] += 1
    comparison = _compare(baseline, _run(changed, tmp_path / "new.sqlite"))[
        "environments"
    ][0]
    assert comparison["alignment"] == "same_environment"
    assert (
        comparison["observed_seed_overlap"]
        == comparison["expected_pairs"]
        == comparison["paired_episodes"]
        == 0
    )
    assert len(comparison["baseline_only"]) == len(comparison["candidate_only"]) == 4


def test_cross_run_prefix_keeps_holdout_schedule_unknown(tmp_path):
    baseline = _run(_manifest(), tmp_path / "old.sqlite")
    unfinished = _run(_manifest(), tmp_path / "paused.sqlite", limit=7)
    report = _compare(baseline, unfinished, policy="load-aware")
    comparison = report["environments"][0]
    assert report["candidate"]["complete"] is False
    assert report["candidate"]["scheduled"] is None
    assert (
        comparison["candidate_expected_episodes"]
        is comparison["expected_pairs"]
        is None
    )
    assert comparison["baseline_expected_episodes"] == 4
    assert (
        comparison["candidate_observed_episodes"] == comparison["paired_episodes"] == 0
    )


def test_environments_are_not_implicitly_renamed(tmp_path):
    baseline = _run(_manifest(), tmp_path / "old.sqlite")
    changed = _manifest()
    changed["holdout"][0]["id"] = "festival"
    report = _compare(
        baseline, _run(changed, tmp_path / "new.sqlite"), environment=None
    )
    by_name = {item["environment"]: item for item in report["environments"]}
    assert by_name["weekend"]["alignment"] == "baseline_only"
    assert by_name["festival"]["alignment"] == "candidate_only"
    assert (
        by_name["weekend"]["baseline_environment_sha256"]
        == by_name["festival"]["candidate_environment_sha256"]
    )
    assert all(
        item["expected_pairs"] == item["paired_episodes"] == 0
        for item in by_name.values()
    )


def test_cli_verifies_both_reports_including_unselected_training(tmp_path, capsys):
    manifest = _manifest()
    baseline = _run(manifest, tmp_path / "old.sqlite")
    changed = deepcopy(manifest)
    changed["policies"][0]["graph"] = deepcopy(changed["policies"][1]["graph"])
    candidate = _run(changed, tmp_path / "new.sqlite")
    paths = [
        tmp_path / name
        for name in ("old-manifest.json", "old.json", "new-manifest.json", "new.json")
    ]
    values = (manifest, baseline.report.to_dict(), changed, candidate.report.to_dict())
    for path, value in zip(paths, values, strict=True):
        path.write_text(encode(value), encoding="utf-8")
    arguments = (
        "compare-runs",
        *map(str, paths),
        "--split",
        "holdout",
        "--baseline",
        "baseline",
        "--candidate",
        "baseline",
        "--environment",
        "weekend",
    )
    assert main(arguments) == 0
    assert decode(capsys.readouterr().out.encode()) == _compare(baseline, candidate)
    broken = deepcopy(values[3])
    broken["observations"][0]["trace"]["steps"][0]["reward"] = 998
    paths[3].write_text(encode(broken), encoding="utf-8")
    assert main(arguments) == 1
    output = capsys.readouterr()
    assert not output.out
    assert "step 1 differs" in output.err
