import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event, Lock

import pytest

from decisiongraph import (
    CategoricalPolicy,
    FormatError,
    PolicyBatchManifest,
    ReplayMismatch,
    run_policy_batch,
    verify_policy_batch,
)
from decisiongraph.cli import main
from decisiongraph.formats import encode
from decisiongraph.policy_batch_checkpoint import PolicyBatchCheckpoint

MANIFEST = Path(__file__).resolve().parents[1] / "examples/service.policy-batch.json"


@pytest.fixture
def raw_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_resume_prefix_and_fold_boundary_match_serial_rollout(raw_manifest, tmp_path):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    checkpoint = tmp_path / "resumed.sqlite"
    inactive = run_policy_batch(manifest, checkpoint, max_new_jobs=0)
    assert not inactive.observations
    assert inactive.events[0].event == "phase_started"
    assert not inactive.complete
    prefix = run_policy_batch(
        manifest, checkpoint, workers=2, max_in_flight=4, max_new_jobs=7
    )
    assert len(prefix.observations) == 7
    assert prefix.winner is None
    assert all(
        observation.job.split == "training" for observation in prefix.observations
    )
    assert verify_policy_batch(manifest, prefix.to_dict()) == prefix
    frozen = run_policy_batch(manifest, checkpoint, max_new_jobs=9)
    assert len(frozen.observations) == 16
    assert frozen.winner == "load-aware"
    assert not frozen.complete
    assert [event.event for event in frozen.events[-2:]] == [
        "winner_frozen",
        "phase_started",
    ]
    assert frozen.events[-1].split == "holdout"

    resumed = run_policy_batch(manifest, checkpoint, workers=2, max_in_flight=3)
    original = run_policy_batch(manifest, tmp_path / "original.sqlite")
    assert resumed.complete
    assert resumed.winner == "load-aware"
    assert len(resumed.observations) == 24
    assert resumed.events[-1].event == "run_completed"
    assert resumed.summary()["observed_steps"] == 48
    assert encode(resumed.to_dict()) == encode(original.to_dict())
    assert verify_policy_batch(manifest, resumed.to_dict()) == resumed

    groups = {}
    for item in resumed.observations:
        job = item.job
        groups.setdefault((job.split, job.environment, job.replicate), []).append(
            job.seed
        )
    assert all(len(values) == 2 and len(set(values)) == 1 for values in groups.values())
    assert len({values[0] for values in groups.values()}) == len(groups)
    assert len({item.trace.id for item in resumed.observations}) == 24
    assert run_policy_batch(manifest, checkpoint).to_dict() == resumed.to_dict()


def test_tied_graphs_keep_baseline_and_evaluate_holdout_once(raw_manifest, tmp_path):
    raw_manifest["policies"][1]["graph"] = deepcopy(
        raw_manifest["policies"][0]["graph"]
    )
    raw_manifest["shuffle"] = False
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    report = run_policy_batch(manifest, tmp_path / "ties.sqlite")
    assert report.winner == "baseline"
    assert report.complete
    assert len(report.observations) == 20
    assert {
        item.job.policy for item in report.observations if item.job.split == "holdout"
    } == {"baseline"}
    assert report.summary()["reserved_episodes"] == 24
    assert list(
        dict.fromkeys(item.job.environment for item in report.observations)
    ) == ["weekday", "surge", "weekend"]

    extended = report.to_dict()
    extended["observations"].append(extended["observations"][-1])
    with pytest.raises(ReplayMismatch, match="beyond its plan"):
        verify_policy_batch(manifest, extended)


def test_interrupt_during_ordered_batch_keeps_a_replayable_prefix(
    raw_manifest, tmp_path, monkeypatch
):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    path = tmp_path / "interrupt.sqlite"
    previous = CategoricalPolicy.sample

    def interrupt(self, identifier, *, seed):
        if identifier.endswith("-3"):
            raise KeyboardInterrupt
        return previous(self, identifier, seed=seed)

    with monkeypatch.context() as patch:
        patch.setattr(CategoricalPolicy, "sample", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_policy_batch(manifest, path, workers=2, max_in_flight=4)
    saved = PolicyBatchCheckpoint(path, manifest.fingerprint).load()
    assert len(saved) == 3
    prefix = run_policy_batch(manifest, path, max_new_jobs=0)
    assert tuple(item.trace for item in prefix.observations) == saved
    resumed = run_policy_batch(manifest, path, workers=2)
    serial = run_policy_batch(manifest, tmp_path / "serial.sqlite")
    assert resumed.to_dict() == serial.to_dict()


def test_worker_window_bounds_speculation_while_first_job_is_pending(
    raw_manifest, tmp_path, monkeypatch
):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    sample = CategoricalPolicy.sample
    release = Event()
    prefetched = Event()
    lock = Lock()
    started = []
    completed = []

    def delayed(self, episode_id, *, seed):
        ordinal = int(episode_id.rsplit("-", 1)[-1])
        with lock:
            started.append(ordinal)
        try:
            if ordinal == 0:
                assert release.wait(5)
            return sample(self, episode_id, seed=seed)
        finally:
            with lock:
                completed.append(ordinal)
                if set(completed) == {1, 2}:
                    prefetched.set()

    monkeypatch.setattr(CategoricalPolicy, "sample", delayed)
    with ThreadPoolExecutor(max_workers=1) as manager:
        pending = manager.submit(
            run_policy_batch,
            manifest,
            tmp_path / "bounded.sqlite",
            workers=2,
            max_in_flight=3,
            max_new_jobs=4,
        )
        try:
            assert prefetched.wait(5)
            with lock:
                assert sorted(started) == [0, 1, 2]
                assert sorted(completed) == [1, 2]
        finally:
            release.set()
        result = pending.result(timeout=5)
    assert [item.job.ordinal for item in result.observations] == [0, 1, 2, 3]


def test_idempotent_concurrent_case_commit_and_gap_rejection(raw_manifest, tmp_path):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    original = run_policy_batch(manifest, tmp_path / "source.sqlite", max_new_jobs=3)
    path = tmp_path / "race.sqlite"
    trace = original.observations[0].trace
    checkpoint = PolicyBatchCheckpoint(path, manifest.fingerprint)
    assert checkpoint.load() == ()
    gate = Barrier(2)

    def save():
        gate.wait(timeout=5)
        PolicyBatchCheckpoint(path, manifest.fingerprint).append(0, trace)

    with ThreadPoolExecutor(max_workers=2) as callers:
        pending = [callers.submit(save) for _ in range(2)]
        for result in pending:
            result.result(timeout=5)
    assert checkpoint.load() == (trace,)
    with pytest.raises(ReplayMismatch, match="conflicting"):
        checkpoint.append(0, replace(trace, discounted_return=9))
    with pytest.raises(ReplayMismatch, match="leave a gap"):
        checkpoint.append(2, original.observations[2].trace)
    assert checkpoint.load() == (trace,)


def test_resume_rejects_tampered_checkpoint_and_changed_manifest(
    raw_manifest, tmp_path
):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    path = tmp_path / "tampered.sqlite"
    report = run_policy_batch(manifest, path, max_new_jobs=2)
    different = PolicyBatchManifest.from_dict({
        **raw_manifest,
        "seed": manifest.seed + 1,
    })
    with pytest.raises(ReplayMismatch, match="different manifest"):
        run_policy_batch(different, path)
    payload = report.observations[0].trace.to_dict()
    payload["steps"][0]["reward"] = 5.0
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "UPDATE episodes SET document=? WHERE ordinal=0",
            (encode(payload).encode("ascii"),),
        )
    with pytest.raises(ReplayMismatch, match="step 1 differs"):
        run_policy_batch(manifest, path)


def test_report_rejects_signed_zero_that_changes_canonical_seeded_trace(
    raw_manifest, tmp_path
):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    report = run_policy_batch(manifest, tmp_path / "exact.sqlite").to_dict()
    step = next(
        step
        for item in report["observations"]
        for step in item["trace"]["steps"]
        if step["reward"] == 0 and str(step["reward"]) == "0.0"
    )
    step["reward"] = -0.0
    with pytest.raises(ReplayMismatch, match="canonical seeded trace"):
        verify_policy_batch(manifest, report)


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("gap", "contiguous episode prefix"),
        ("truncated", "invalid checkpoint episode"),
        ("noncanonical", "is not canonical"),
    ],
)
def test_resume_rejects_corrupt_storage_prefix(
    raw_manifest, tmp_path, corruption, message
):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    path = tmp_path / "corrupt.sqlite"
    partial = run_policy_batch(manifest, path, max_new_jobs=2)
    with closing(sqlite3.connect(path)) as connection, connection:
        if corruption == "gap":
            connection.execute("DELETE FROM episodes WHERE ordinal=0")
        else:
            payload = (
                b"{"
                if corruption == "truncated"
                else encode(partial.observations[0].trace.to_dict()).encode("ascii")
                + b" "
            )
            connection.execute(
                "UPDATE episodes SET document=? WHERE ordinal=0", (payload,)
            )
    corrupted = path.read_bytes()
    with pytest.raises(ReplayMismatch, match=message):
        run_policy_batch(manifest, path)
    assert path.read_bytes() == corrupted


@pytest.mark.parametrize("field", ["seed", "events", "manifest_sha256"])
def test_independent_report_replay_rejects_changed_provenance(
    raw_manifest, tmp_path, field
):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    report = run_policy_batch(
        manifest, tmp_path / "replay.sqlite", max_new_jobs=5
    ).to_dict()
    if field == "seed":
        report["observations"][0]["trace"]["seed"] = 0
    elif field == "events":
        report["events"][0]["event"] = "winner_frozen"
    else:
        report[field] = "a" * 64
    with pytest.raises(ReplayMismatch, match=r"differs|different manifest"):
        verify_policy_batch(manifest, report)


def test_manifest_guards_split_leakage_and_work_reservation(raw_manifest):
    id_collision = deepcopy(raw_manifest)
    id_collision["holdout"][0]["id"] = id_collision["training"][0]["id"]
    with pytest.raises(FormatError, match="environment IDs must be distinct"):
        PolicyBatchManifest.from_dict(id_collision)
    content_collision = deepcopy(raw_manifest)
    content_collision["holdout"][0]["environment"] = deepcopy(
        content_collision["training"][0]["environment"]
    )
    with pytest.raises(FormatError, match="distinct environment fingerprints"):
        PolicyBatchManifest.from_dict(content_collision)
    with pytest.raises(FormatError, match="reserves 48 steps"):
        PolicyBatchManifest.from_dict({**raw_manifest, "max_total_steps": 47})
    with pytest.raises(FormatError, match="reserves more than 512 episodes"):
        PolicyBatchManifest.from_dict({**raw_manifest, "repetitions": 128})
    with pytest.raises(FormatError, match="shuffle must be a boolean"):
        PolicyBatchManifest.from_dict({**raw_manifest, "shuffle": "true"})


def test_checkpoint_rejects_unrelated_sqlite_file_without_changes(
    raw_manifest, tmp_path
):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    path = tmp_path / "unrelated.sqlite"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE user_table (sample TEXT)")
        connection.execute("INSERT INTO user_table VALUES ('preserve')")
    before = path.read_bytes()
    with pytest.raises(FormatError, match="not a supported policy batch checkpoint"):
        run_policy_batch(manifest, path)
    assert path.read_bytes() == before


def test_cli_partial_then_resume_and_check_existing_file_protection(tmp_path, capsys):
    state = tmp_path / "state.sqlite"
    report = tmp_path / "batch.json"
    paths = tuple(map(str, (MANIFEST, state, report)))
    assert main(("policy-batch", *paths, "--max-new-jobs", "7")) == 0
    assert not json.loads(capsys.readouterr().out)["complete"]
    assert main(("replay-policy-batch", str(MANIFEST), str(report))) == 0
    assert not json.loads(capsys.readouterr().out)["complete"]
    assert main(("policy-batch", *paths, "--workers", "2")) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["complete"]
    assert done["winner"] == "load-aware"
    assert main(("replay-policy-batch", str(MANIFEST), str(report))) == 0
    assert json.loads(capsys.readouterr().out) == done
    before = state.read_bytes()
    assert main(("policy-batch", str(MANIFEST), str(state), str(state))) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert state.read_bytes() == before


@pytest.mark.parametrize("limits", [(0, 1, 4), (2, 1, 4), (1, 6, 7)])
def test_batch_prefix_property_across_worker_windows(raw_manifest, tmp_path, limits):
    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    path = tmp_path / "progress.sqlite"
    original = run_policy_batch(manifest, tmp_path / "oracle.sqlite")
    count = 0
    for index, limit in enumerate(limits):
        partial = run_policy_batch(
            manifest,
            path,
            workers=index + 1,
            max_in_flight=index + 2,
            max_new_jobs=limit,
        )
        count += limit
        assert partial.observations == original.observations[:count]
        assert verify_policy_batch(manifest, partial.to_dict()) == partial
    assert encode(run_policy_batch(manifest, path).to_dict()) == encode(
        original.to_dict()
    )


@pytest.mark.parametrize(
    "malformation", ["empty", "duplicate", "version", "non_numeric", "wrong_action"]
)
def test_batch_manifest_rejects_nonreplayable_shapes(raw_manifest, malformation):
    if malformation == "empty":
        raw_manifest["holdout"] = []
        message = "must contain"
    elif malformation == "duplicate":
        raw_manifest["policies"].append(deepcopy(raw_manifest["policies"][0]))
        message = "IDs must be unique"
    elif malformation == "version":
        raw_manifest["schema"] = "unrecognized"
        message = "manifest schema"
    elif malformation == "non_numeric":
        graph = raw_manifest["policies"][0]["graph"]
        graph["nodes"].append({"id": "flag", "op": "literal", "value": True})
        graph["outputs"]["defer"] = "flag"
        message = "requires numeric logit"
    else:
        graph = raw_manifest["policies"][0]["graph"]
        graph["outputs"]["invalid"] = graph["outputs"].pop("allocate")
        message = "outputs must match"
    with pytest.raises(FormatError, match=message):
        PolicyBatchManifest.from_dict(raw_manifest)


def test_batch_checkpoint_rejects_oversized_trace_before_decode(
    raw_manifest, tmp_path, monkeypatch
):
    from decisiongraph import policy_batch_checkpoint

    manifest = PolicyBatchManifest.from_dict(raw_manifest)
    path = tmp_path / "trace-limit.sqlite"
    run_policy_batch(manifest, path, max_new_jobs=1)
    before = path.read_bytes()
    monkeypatch.setattr(policy_batch_checkpoint, "_MAX_RECORD_BYTES", 1)
    with pytest.raises(FormatError, match="exceeds its trace limits"):
        run_policy_batch(manifest, path)
    assert path.read_bytes() == before
