import math
from dataclasses import replace

import pytest

from decisiongraph import PolicyEpisode, PolicyStep, ReplayMismatchError, pair_holdout_returns
from decisiongraph.policy_batch import PolicyBatchObservation, _Job


def _observation(policy, replicate, value, environment="shift", *, seed=None):
    seed = 17 + replicate if seed is None else seed
    job = _Job(
        ordinal=0,
        episode_id=f"{environment}-{policy}-{replicate}",
        split="holdout",
        batch=0,
        batch_end=False,
        policy=policy,
        environment=environment,
        replicate=replicate,
        seed=seed,
    )
    step = PolicyStep("state", "action", 0.0, 1.0, 0, None, 1.0, value, None)
    trace = PolicyEpisode(job.episode_id, "a" * 64, "b" * 64, seed, (step,), value)
    return PolicyBatchObservation(job, trace)


def test_paired_statistics_follow_replicate_seeds_and_ignore_unmatched_returns():
    observations = [
        _observation("trained", 2, 7.0),
        _observation("baseline", 1, 8.0),
        _observation("trained", 0, 2.0),
        _observation("baseline", 0, 3.0),
        _observation("baseline", 2, 4.0),
        _observation("trained", 1, 8.0),
        _observation("baseline", 0, 1.0, "partial"),
        _observation("trained", 2, 1000.0, "partial"),
    ]
    partial, shift = pair_holdout_returns(
        observations, ["shift", "partial"], 3, exact_returns={"shift": (3.0, 4.0)}
    )
    assert [pair.seed for pair in shift.pairs] == [17, 18, 19]
    assert [pair.change for pair in shift.pairs] == [-1, 0, 3]
    stats = shift.to_dict()
    assert stats["mean_return_change"] == pytest.approx(2 / 3)
    assert stats["standard_error"] == pytest.approx(math.sqrt(13) / 3)
    assert (stats["improved"], stats["regressed"], stats["tied"]) == (1, 1, 1)
    assert stats["exact_return_change"] == 1

    missing = partial.to_dict()
    assert missing["paired_episodes"] == 0
    assert missing["baseline_unpaired"] == missing["trained_unpaired"] == 1
    assert missing["mean_return_change"] is None
    assert missing["standard_error"] is None


def test_paired_standard_error_stays_finite_for_large_opposing_changes():
    data = [
        _observation("baseline", 0, 0),
        _observation("trained", 0, 1.4e308),
        _observation("baseline", 1, 0),
        _observation("trained", 1, -1.4e308),
    ]
    [summary] = pair_holdout_returns(data, ["shift"], 2)
    values = summary.to_dict()
    assert values["mean_return_change"] == 0
    assert values["standard_error"] == pytest.approx(1.4e308)


def test_identical_paired_returns_have_zero_standard_error():
    observations = [
        _observation(policy, replicate, value)
        for replicate, value in enumerate((1e300, -1e300, 0.0))
        for policy in ("baseline", "trained")
    ]
    [summary] = pair_holdout_returns(observations, ["shift"], 3)
    assert summary.to_dict()["mean_return_change"] == 0.0
    assert summary.to_dict()["standard_error"] == 0.0
    assert summary.to_dict()["tied"] == 3


@pytest.mark.parametrize("problem", ["duplicate", "seed", "reused-seed", "environment"])
def test_paired_stats_refuse_inconsistent_observation_identities(problem):
    first = _observation("baseline", 0, 1.0)
    second = _observation("trained", 0, 2.0)
    if problem == "duplicate":
        data, error = [first, first], "duplicate"
    elif problem == "seed":
        data, error = (
            [first, _observation("trained", 0, 2.0, seed=99)],
            "different seeds",
        )
    elif problem == "reused-seed":
        data = [first, _observation("trained", 1, 2.0, seed=first.trace.seed)]
        error = "assigned to multiple replicates"
    else:
        data = [
            first,
            replace(
                second, trace=replace(second.trace, environment_fingerprint="f" * 64)
            ),
        ]
        error = "different environment fingerprints"
    with pytest.raises(ReplayMismatchError, match=error):
        pair_holdout_returns(data, ["shift"], 2)
