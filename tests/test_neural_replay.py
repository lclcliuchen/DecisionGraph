import json
import math
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from decisiongraph import FormatError, PolicyEnvironment, ReplayMismatch
from decisiongraph.cli import main
from decisiongraph.policy_records import PolicyEpisode
from decisiongraph.records import read_records, write_traces

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from decisiongraph.neural import (
        PolicyTrainer,
        ReplayBuffer,
        ReplayCheckpoint,
        ReplayTrainer,
        TrainerSpec,
    )
    from decisiongraph.neural import replay_buffer as replay_storage

pytestmark = pytest.mark.skipif(
    torch is None, reason="optional PyTorch backend is not installed"
)
_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def replay_data():
    settings = json.loads((_EXAMPLES / "service.neural.trainer.json").read_text())
    raw_environment = json.loads(
        (_EXAMPLES / "service.replay.environment.json").read_text()
    )
    spec = replace(TrainerSpec.from_dict(settings), seed=17, gradient_clip=1_000_000.0)
    environment = PolicyEnvironment.from_dict(raw_environment)
    checkpoint = PolicyTrainer(replace(spec, seed=23), [environment]).checkpoint()
    source = checkpoint.actor().bind(environment)
    return spec, environment, checkpoint, source


def test_cli_builds_a_buffer_and_resumes_training(tmp_path, capsys, replay_data):
    spec, _, checkpoint, source = replay_data
    buffer = tmp_path / "experience.sqlite3"
    behavior = tmp_path / "behavior.json"
    trace = tmp_path / "sampled.jsonl"
    settings = tmp_path / "settings.json"
    output = tmp_path / "trained.json"
    environment_path = _EXAMPLES / "service.replay.environment.json"
    settings.write_text(json.dumps(spec.to_dict()), encoding="utf-8")
    checkpoint.save(behavior)
    write_traces(
        trace, (source.sample(f"episode-{seed}", seed=seed) for seed in range(4))
    )

    def invoke(*args):
        assert main(tuple(map(str, args))) == 0
        return json.loads(capsys.readouterr().out)

    invoke("replay-buffer-init", buffer, "--capacity", 3)
    added = invoke("replay-buffer-add", buffer, behavior, environment_path, trace)
    assert added["inserted"] == 4
    summary = invoke("replay-buffer-status", buffer)
    assert summary == {
        name: value for name, value in added.items() if name != "inserted"
    }
    command = (
        "neural-replay-train",
        settings,
        buffer,
        output,
        environment_path,
        "--steps",
        2,
    )
    trained = invoke(*command)
    assert trained["completed_steps"] == 2
    resumed = invoke(*command, "--resume", output)
    assert resumed["completed_steps"] == 4
    assert (
        invoke("neural-replay-evaluate", output, environment_path) == resumed["final"]
    )


def test_capacity_persists_and_repeated_seed_is_deduplicated(tmp_path, replay_data):
    _, environment, checkpoint, source = replay_data
    path = tmp_path / "replay.sqlite3"
    buffer = ReplayBuffer.create(path, capacity=3)
    assert (
        buffer.append(
            checkpoint,
            environment,
            (source.sample(f"episode-{seed}", seed=seed) for seed in range(6)),
        )
        == 6
    )
    reopened = ReplayBuffer(path)
    snapshot = reopened.snapshot()
    assert [item.episode.seed for item in snapshot.experiences] == [3, 4, 5]
    assert len(snapshot.behaviors) == 1
    assert (
        reopened.append(
            checkpoint, environment, [source.sample("alias-of-last", seed=5)]
        )
        == 0
    )
    assert reopened.summary()["buffer_sha256"] == snapshot.fingerprint
    with pytest.raises(FormatError, match="existing replay buffer capacity differs"):
        ReplayBuffer.create(path, capacity=4)


def test_late_invalid_trajectory_rolls_back_already_written_batches(
    tmp_path, replay_data
):
    _, environment, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=4)
    buffer.append(checkpoint, environment, [source.sample("preserved", seed=91)])
    before = buffer.summary()
    episodes = [source.sample(f"good-{seed}", seed=seed) for seed in range(33)]
    valid = source.sample("tampered", seed=62)
    episodes.append(replace(valid, discounted_return=valid.discounted_return + 1))
    with pytest.raises(ReplayMismatch, match="different discounted return"):
        buffer.append(checkpoint, environment, episodes)
    assert buffer.summary() == before


def test_replay_append_file_retains_fifo_and_checks_path_and_byte_limit(
    tmp_path, replay_data
):
    _, environment, checkpoint, source = replay_data
    destination = tmp_path / "replay.sqlite3"
    trace = tmp_path / "episodes.jsonl"
    buffer = ReplayBuffer.create(destination, capacity=4)
    write_traces(
        trace, (source.sample(f"entry-{seed}", seed=seed) for seed in range(36))
    )
    assert buffer.append_file(checkpoint, environment, trace) == 36
    assert [item.episode.seed for item in buffer.snapshot().experiences] == [
        32,
        33,
        34,
        35,
    ]
    before = buffer.summary()
    with pytest.raises(FormatError, match="refers to the destination buffer"):
        buffer.append_file(checkpoint, environment, destination)
    with pytest.raises(FormatError, match="replay traces exceed 16 bytes"):
        buffer.append_file(checkpoint, environment, trace, max_bytes=16)
    assert buffer.summary() == before


def test_replay_append_file_checks_raw_digest_before_committing(
    tmp_path,
    replay_data,
    monkeypatch,
):
    _, environment, checkpoint, source = replay_data
    trace = tmp_path / "episodes.jsonl"
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=4)
    prior = source.sample("preserved", seed=91)
    buffer.append(checkpoint, environment, [prior])
    before = buffer.summary()
    write_traces(
        trace, (source.sample(f"entry-{seed}", seed=seed) for seed in range(40))
    )
    canonical = trace.read_bytes()
    recorded = canonical.replace(b"\n", b"\r\n").removesuffix(b"\r\n")
    trace.write_bytes(recorded)
    old_digest = sha256(canonical).hexdigest()
    current_digest = sha256(recorded).hexdigest()
    append = replay_storage._append_batch
    completed = []

    def record(*args):
        inserted = append(*args)
        completed.append(inserted)
        return inserted

    monkeypatch.setattr(replay_storage, "_append_batch", record)
    with pytest.raises(
        ReplayMismatch, match="source SHA-256 differs from expected digest"
    ):
        buffer.append_file(
            checkpoint, environment, trace, expected_source_sha256=old_digest
        )
    assert completed == [32]
    assert buffer.summary() == before

    with pytest.raises(FormatError, match="must be a lowercase SHA-256 digest"):
        buffer.append_file(
            checkpoint,
            environment,
            trace,
            expected_source_sha256=current_digest.upper(),
        )
    assert completed == [32]
    assert buffer.summary() == before

    assert (
        buffer.append_file(
            checkpoint, environment, trace, expected_source_sha256=current_digest
        )
        == 40
    )
    reference = ReplayBuffer.create(tmp_path / "reference.sqlite3", capacity=4)
    reference.append(checkpoint, environment, [prior])
    assert reference.append_file(checkpoint, environment, trace) == 40
    assert buffer.summary() == reference.summary()


@pytest.mark.parametrize(
    ("limit", "value"),
    [("_TRACE_ID_MEMORY_LIMIT", 4), ("_TRACE_ID_MEMORY_BYTES", 16)],
)
def test_replay_append_file_keeps_evicted_ids_in_the_temporary_index(
    tmp_path,
    replay_data,
    monkeypatch,
    limit,
    value,
):
    _, environment, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=4)
    buffer.append(checkpoint, environment, [source.sample("preserved", seed=91)])
    before = buffer.summary()
    trace = tmp_path / "episodes.jsonl"
    special_id = "\ud800-identifier\x00"
    originals = [
        source.sample(special_id if seed == 0 else f"source-{seed}", seed=seed)
        for seed in range(40)
    ]
    duplicate = source.sample(special_id, seed=40)
    write_traces(trace, (*originals, duplicate))
    index = replay_storage._trace_id_table
    append = replay_storage._append_batch
    directories = []
    writes = []

    @contextmanager
    def record_index(initial):
        with index(initial) as connection:
            _, _, index_path = connection.execute("PRAGMA database_list").fetchone()
            directories.append(Path(index_path).parent)
            yield connection

    def record_append(*args):
        inserted = append(*args)
        writes.append(inserted)
        if inserted == replay_storage._APPEND_BATCH_SIZE:
            assert directories[-1].is_dir()
        return inserted

    monkeypatch.setattr(replay_storage, limit, value)
    monkeypatch.setattr(replay_storage, "_trace_id_table", record_index)
    monkeypatch.setattr(replay_storage, "_append_batch", record_append)
    with pytest.raises(FormatError, match=":41: duplicate episode ID"):
        buffer.append_file(checkpoint, environment, trace)
    assert writes == [32]
    assert len(directories) == 1
    assert not directories[-1].exists()
    assert buffer.summary() == before

    write_traces(trace, (*originals, source.sample("\ud800-retry\x00", seed=40)))
    assert buffer.append_file(checkpoint, environment, trace) == 41
    assert len(directories) == 2
    assert not directories[-1].exists()
    assert [item.episode.seed for item in buffer.snapshot().experiences] == [
        37,
        38,
        39,
        40,
    ]


def test_replay_append_file_closes_live_index_on_destination_error(
    tmp_path,
    replay_data,
    monkeypatch,
):
    _, environment, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=4)
    buffer.append(checkpoint, environment, [source.sample("preserved", seed=91)])
    before = buffer.summary()
    trace = tmp_path / "episodes.jsonl"
    write_traces(
        trace, (source.sample(f"source-{seed}", seed=seed) for seed in range(40))
    )
    index = replay_storage._trace_id_table
    append = replay_storage._append_batch
    opened = []

    @contextmanager
    def record_index(initial):
        with index(initial) as connection:
            _, _, index_path = connection.execute("PRAGMA database_list").fetchone()
            opened.append((connection, Path(index_path)))
            yield connection

    def fail_after_writing(*args):
        assert append(*args) == 32
        assert opened[-1][1].is_file()
        raise OSError("destination write failed")

    monkeypatch.setattr(replay_storage, "_TRACE_ID_MEMORY_LIMIT", 4)
    monkeypatch.setattr(replay_storage, "_trace_id_table", record_index)
    monkeypatch.setattr(replay_storage, "_append_batch", fail_after_writing)
    with pytest.raises(OSError, match="destination write failed"):
        buffer.append_file(checkpoint, environment, trace)
    connection, index_path = opened[0]
    assert not index_path.parent.exists()
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")
    assert buffer.summary() == before


@pytest.mark.parametrize("failure", ["parser", "replay"])
def test_replay_append_file_rolls_back_late_errors(
    tmp_path, replay_data, monkeypatch, failure
):
    _, environment, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=4)
    buffer.append(checkpoint, environment, [source.sample("preserved", seed=91)])
    before = buffer.summary()
    trace = tmp_path / "late-error.jsonl"
    verified = [source.sample(f"entry-{seed}", seed=seed) for seed in range(40)]
    if failure == "parser":
        write_traces(trace, verified)
        with trace.open("ab") as output:
            output.write(b'{"not_utf8":"\xff"}\n')
        expected = FormatError, "invalid JSON"
    else:
        wrong = source.sample("different-return", seed=41)
        write_traces(
            trace,
            (*verified, replace(wrong, discounted_return=wrong.discounted_return + 1)),
        )
        expected = ReplayMismatch, "different discounted return"
    original = replay_storage._append_batch
    writes = []

    def append(*args):
        result = original(*args)
        writes.append(result)
        return result

    monkeypatch.setattr(replay_storage, "_append_batch", append)
    error, message = expected
    with pytest.raises(error, match=message):
        buffer.append_file(checkpoint, environment, trace)
    assert writes == [32]
    assert buffer.summary() == before


@pytest.mark.parametrize("mutation", ["replace", "unlink"])
def test_replay_append_file_rolls_back_an_unbound_source_after_insertion(
    tmp_path, replay_data, monkeypatch, mutation
):
    _, environment, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=4)
    buffer.append(checkpoint, environment, [source.sample("preserved", seed=91)])
    before = buffer.summary()
    trace = tmp_path / "episodes.jsonl"
    staged = tmp_path / "new-source.jsonl"
    write_traces(trace, (source.sample(f"old-{seed}", seed=seed) for seed in range(40)))
    write_traces(
        staged, (source.sample(f"new-{seed}", seed=seed) for seed in range(100, 140))
    )
    original = replay_storage._append_batch
    writes = []

    def append(*args):
        result = original(*args)
        writes.append(result)
        if len(writes) == 1:
            try:
                if mutation == "replace":
                    staged.replace(trace)
                else:
                    trace.unlink()
            except PermissionError:
                pytest.skip("filesystem prevents replacing an open trace file")
        return result

    monkeypatch.setattr(replay_storage, "_append_batch", append)
    with pytest.raises(ReplayMismatch, match="source changed during replay"):
        buffer.append_file(checkpoint, environment, trace)
    assert writes[0] == 32
    assert buffer.summary() == before
    if mutation == "unlink":
        staged.replace(trace)
    assert buffer.append_file(checkpoint, environment, trace) == 40
    assert [item.episode.seed for item in buffer.snapshot().experiences] == [
        136,
        137,
        138,
        139,
    ]


def test_cli_replay_append_bounds_records_without_limiting_the_total(
    tmp_path, replay_data, monkeypatch, capsys
):
    _, _, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=4)
    behavior, trace = tmp_path / "behavior.json", tmp_path / "episodes.jsonl"
    checkpoint.save(behavior)
    raw = [
        json.dumps(source.sample(f"seed-{seed}", seed=seed).to_dict()).encode("ascii")
        for seed in range(5)
    ]
    budget = 2048
    monkeypatch.setattr(
        "decisiongraph.policy_trace_source._MAX_TRACE_RECORD_BYTES", budget, raising=False
    )
    trace.write_bytes(b"".join(line.ljust(budget) + b"\r\n" for line in raw))
    assert trace.stat().st_size > budget
    args = (
        "replay-buffer-add",
        *map(
            str,
            (
                buffer.path,
                behavior,
                _EXAMPLES / "service.replay.environment.json",
                trace,
            ),
        ),
    )
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] == 5
    before = buffer.summary()

    trace.write_bytes(raw[0].ljust(budget + 1) + b"\r\n")
    _, episode = next(read_records(trace, PolicyEpisode.from_dict))
    assert episode.seed == 0
    assert main(args) == 1
    assert "policy trace record exceeds 2,048 bytes" in capsys.readouterr().err
    assert buffer.summary() == before


def test_cli_replay_append_rolls_back_replaced_file_after_insert(
    tmp_path, replay_data, monkeypatch, capsys
):
    _, environment, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "buffer.sqlite3", capacity=4)
    buffer.append(checkpoint, environment, [source.sample("existing", seed=91)])
    before = buffer.summary()
    behavior = tmp_path / "behavior.json"
    trace, alternate = tmp_path / "original.jsonl", tmp_path / "alternate.jsonl"
    checkpoint.save(behavior)
    write_traces(trace, (source.sample(f"old-{seed}", seed=seed) for seed in range(40)))
    write_traces(
        alternate, (source.sample(f"new-{seed}", seed=seed) for seed in range(100, 140))
    )
    append = replay_storage._append_batch
    inserted = []

    def record(*args):
        count = append(*args)
        inserted.append(count)
        if len(inserted) == 1:
            try:
                alternate.replace(trace)
            except PermissionError:
                pytest.skip("filesystem prevents replacing an open trace file")
        return count

    monkeypatch.setattr(replay_storage, "_append_batch", record)
    args = (
        "replay-buffer-add",
        *map(
            str,
            (
                buffer.path,
                behavior,
                _EXAMPLES / "service.replay.environment.json",
                trace,
            ),
        ),
    )
    assert main(args) == 1
    assert "source changed during replay" in capsys.readouterr().err
    assert inserted[0] == 32
    assert buffer.summary() == before


def test_cli_replay_append_enforces_the_raw_source_digest(
    tmp_path,
    replay_data,
    capsys,
):
    _, environment, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "buffer.sqlite3", capacity=4)
    prior = source.sample("preserved", seed=91)
    buffer.append(checkpoint, environment, [prior])
    before = buffer.path.read_bytes()
    report = buffer.summary()
    actor, trace = tmp_path / "actor.json", tmp_path / "trace.jsonl"
    checkpoint.save(actor)
    write_traces(
        trace, (source.sample(f"entry-{seed}", seed=seed) for seed in range(40))
    )
    canonical = trace.read_bytes()
    formatted = canonical.replace(b"\n", b"\r\n")
    trace.write_bytes(formatted)
    inputs = tuple(
        map(str, (actor, _EXAMPLES / "service.replay.environment.json", trace))
    )
    command = (
        "replay-buffer-add",
        str(buffer.path),
        *inputs,
        "--expected-source-sha256",
    )
    assert main((*command, sha256(canonical).hexdigest())) == 1
    rejection = capsys.readouterr()
    assert "source SHA-256 differs from expected digest" in rejection.err
    assert not rejection.out
    assert buffer.path.read_bytes() == before
    assert buffer.summary() == report

    assert main((*command, sha256(formatted).hexdigest())) == 0
    pinned_output = capsys.readouterr().out
    assert json.loads(pinned_output)["inserted"] == 40
    reference = ReplayBuffer.create(tmp_path / "reference.sqlite3", capacity=4)
    reference.append(checkpoint, environment, [prior])
    assert main(("replay-buffer-add", str(reference.path), *inputs)) == 0
    assert capsys.readouterr().out == pinned_output


def test_wrong_behavior_and_modified_stored_episode_are_rejected(tmp_path, replay_data):
    spec, environment, checkpoint, source = replay_data
    path = tmp_path / "replay.sqlite3"
    buffer = ReplayBuffer.create(path, capacity=2)
    episode = source.sample("verified", seed=4)
    wrong = PolicyTrainer(spec, [environment]).checkpoint()
    with pytest.raises(ReplayMismatch, match="different graph fingerprint"):
        buffer.append(wrong, environment, [episode])
    buffer.append(checkpoint, environment, [episode])
    with closing(sqlite3.connect(path)) as connection, connection:
        document = episode.to_dict()
        document["steps"][0]["reward"] *= -1
        connection.execute(
            "UPDATE experiences SET document = ?",
            (json.dumps(document).encode("ascii"),),
        )
    with pytest.raises(ReplayMismatch, match="step 1 differs"):
        ReplayTrainer(spec, [environment], buffer)


def test_two_step_objective_and_adam_gradient_match_direct_calculation(
    tmp_path, replay_data
):
    spec, environment, checkpoint, source = replay_data
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=3)
    episode = source.sample("two-steps", seed=3)
    buffer.append(checkpoint, environment, [episode])
    trainer = ReplayTrainer(spec, [environment], buffer)
    target = trainer.actor.bind(environment)

    product, expected = 1.0, 0.0
    log_derivatives = dict.fromkeys(spec.actor.actions, 0.0)
    bias_gradients = dict.fromkeys(spec.actor.actions, 0.0)
    for index, step in enumerate(episode.steps):
        probabilities = target.probabilities[step.state]
        product *= probabilities[step.action] / step.probability
        weighted_reward = environment.discount**index * step.reward * product
        expected += weighted_reward
        for action, probability in probabilities.items():
            log_derivatives[action] += float(action == step.action) - probability
            bias_gradients[action] += weighted_reward * log_derivatives[action]

    assert trainer.step() == pytest.approx(expected, rel=1e-13, abs=1e-13)
    first, _ = trainer.checkpoint().neural_checkpoint.moments()
    output_bias = first[f"biases.{len(trainer.actor.biases) - 1}"].tolist()
    assert output_bias == pytest.approx(
        [0.1 * bias_gradients[action] for action in spec.actor.actions],
        rel=1e-13,
        abs=1e-13,
    )


def test_prioritized_updates_resume_byte_identically_and_bind_dataset(
    tmp_path, replay_data
):
    spec, environment, checkpoint, source = replay_data
    spec = replace(spec, batch_size=2)
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=8)
    episodes = [source.sample(f"episode-{seed}", seed=seed) for seed in range(8)]
    buffer.append(checkpoint, environment, episodes)
    continuous = ReplayTrainer(spec, [environment], buffer, priority_alpha=0.75)
    initial = continuous.evaluate().mean_return
    objectives = continuous.fit(8)

    split = ReplayTrainer(spec, [environment], buffer, priority_alpha=0.75)
    assert split.fit(3) == objectives[:3]
    path = tmp_path / "step-3.json"
    split.checkpoint().save(path)
    saved = ReplayCheckpoint.load(path)
    resumed = ReplayTrainer(spec, [environment], buffer, checkpoint=saved)
    assert math.isfinite(initial)
    assert resumed.fit(5) == objectives[3:]
    continuous_path, resumed_path = tmp_path / "joined.json", tmp_path / "split.json"
    continuous.checkpoint().save(continuous_path)
    resumed.checkpoint().save(resumed_path)
    assert continuous_path.read_bytes() == resumed_path.read_bytes()
    with pytest.raises(FormatError, match="priority alpha differs"):
        ReplayTrainer(spec, [environment], buffer, checkpoint=saved, priority_alpha=0.5)
    buffer.append(checkpoint, environment, [source.sample("new-data", seed=92)])
    with pytest.raises(FormatError, match="buffer fingerprint differs"):
        ReplayTrainer(spec, [environment], buffer, checkpoint=saved)


def test_priority_sampling_applies_inverse_selection_probability(tmp_path, replay_data):
    spec, environment, checkpoint, source = replay_data
    spec = replace(spec, batch_size=2)
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=5)
    episodes = [source.sample(f"episode-{seed}", seed=seed) for seed in range(5)]
    buffer.append(checkpoint, environment, episodes)
    alpha = 0.6
    trainer = ReplayTrainer(spec, [environment], buffer, priority_alpha=alpha)
    first = source.probabilities["first"]
    last = source.probabilities["last"]
    reference = (
        2 * first["allocate"]
        + first["defer"]
        + environment.discount * (-3 * last["allocate"] + 5 * last["defer"])
    )
    weights = [
        (1 + abs(item.discounted_return - reference)) ** alpha for item in episodes
    ]
    probabilities = [
        0.9 * weight / sum(weights) + 0.1 / len(episodes) for weight in weights
    ]
    for index, correction in trainer._batch():
        assert correction == pytest.approx(1 / (len(episodes) * probabilities[index]))
