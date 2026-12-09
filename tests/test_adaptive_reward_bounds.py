from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from decisiongraph import adaptive_reward_bounds as reward_runtime
from decisiongraph.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from decisiongraph.adaptive_reward_bounds import (
    RewardBoundQuery,
    adaptive_reward_bounds,
    adaptive_reward_bounds_many,
    main,
)
from decisiongraph.adaptive_rollouts import AdaptiveRolloutPolicy
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import decode, document_hash, encode
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.records import write_document
from decisiongraph.reward_intervals import RewardChangeInterval, RewardChangeIntervals
from decisiongraph.values import FormatError


def _environment_document(discount=0.5, *, unused_reward=False):
    document = {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "loop",
        "horizon": 4,
        "discount": discount,
        "states": {
            "loop": {
                "inputs": {},
                "actions": {
                    "collect": {
                        "outcomes": [
                            {"reward": 1, "next": "loop", "weight": 1},
                            {"reward": 2, "next": None, "weight": 1},
                        ]
                    },
                    "stop": {"reward": 1, "next": None},
                },
            },
        },
    }
    if unused_reward:
        document["states"]["loop"]["actions"]["idle"] = {"reward": -5, "next": None}
    return document


def _environment(discount=0.5):
    return PolicyEnvironment.from_dict(_environment_document(discount))


def _settings(depth):
    return (
        AdaptivePolicySettings(depth, 8, 32),
        AdaptivePolicySettings(
            depth, 8, 32, available_actions_by_step=((1, (("loop", ("stop",)),)),)
        ),
    )


def _plans(environment, depth=3):
    return tuple(
        AdaptiveRolloutPolicy(
            environment, item, solve_adaptive_policy(environment, item).to_dict()
        )
        for item in _settings(depth)
    )


@pytest.fixture
def plan_files(tmp_path):
    document = _environment_document(unused_reward=True)
    before, after = _plans(PolicyEnvironment.from_dict(document))
    settings = _settings(3)
    source = tmp_path / "environment.json"
    write_document(source, document)
    paths = [source]
    for name, policy, configuration in zip(
        ("baseline", "candidate"), (before, after), settings, strict=True
    ):
        settings_path, plan = (
            tmp_path / f"{name}-settings.json",
            tmp_path / f"{name}-plan.json",
        )
        write_document(settings_path, configuration.to_dict())
        write_document(plan, policy.plan.to_dict())
        paths.extend((settings_path, plan))
    return tuple(map(str, paths)), before, after


def _path_mean(actions, rewards, step=0):
    if step == len(actions):
        return Fraction(0)
    if actions[step] == "stop":
        return rewards[2]
    continued = rewards[0] + Fraction(1, 2) * _path_mean(actions, rewards, step + 1)
    return (continued + rewards[1]) / 2


def test_reward_bounds_match_independent_shared_reward_corners():
    baseline, candidate = _plans(_environment())
    before = tuple(baseline.plan.action("loop", step) for step in range(3))
    after = tuple(candidate.plan.action("loop", step) for step in range(2))
    assert before == ("collect", "collect", "collect")
    assert after == ("collect", "stop")

    radius = Fraction(1, 2)
    report = adaptive_reward_bounds(baseline, candidate, reward_radius=radius)
    assert report["baseline_policy_sha256"] == baseline.fingerprint
    assert report["candidate_policy_sha256"] == candidate.fingerprint
    assert report["state_steps"] == 5
    assert report["transition_terms"] == 9

    nominal_rewards = (Fraction(1), Fraction(2), Fraction(1))
    nominal = _path_mean(after, nominal_rewards) - _path_mean(before, nominal_rewards)
    changes = []
    for corner in product((-radius, radius), repeat=3):
        rewards = tuple(
            value + change
            for value, change in zip(nominal_rewards, corner, strict=True)
        )
        changes.append(_path_mean(after, rewards) - _path_mean(before, rewards))
    assert nominal == Fraction(-7, 32)
    assert report["nominal_expected_change"] == str(nominal)
    assert report["lower_expected_change"] == str(min(changes)) == "-1/2"
    assert report["upper_expected_change"] == str(max(changes)) == "1/16"
    assert report["absolute_coefficient_sum"] == "9/16"
    assert [row["discounted_visit_change"] for row in report["coefficients"]] == [
        "-5/32",
        "-5/32",
        "1/4",
    ]
    assert [(row["action"], row["outcome"]) for row in report["coefficients"]] == [
        ("collect", 0),
        ("collect", 1),
        ("stop", 0),
    ]
    reversed_report = adaptive_reward_bounds(candidate, baseline, reward_radius=radius)
    assert Fraction(reversed_report["lower_expected_change"]) == -max(changes)
    assert Fraction(reversed_report["upper_expected_change"]) == -min(changes)


def test_reward_bounds_cancel_shared_paths_and_ignore_zero_discount_tail():
    baseline, candidate = _plans(_environment())
    shared = adaptive_reward_bounds(baseline, baseline, reward_radius=7)
    assert shared["coefficients"] == []
    assert shared["absolute_coefficient_sum"] == shared["lower_expected_change"] == "0"
    zero_radius = adaptive_reward_bounds(baseline, candidate, reward_radius=0)
    assert (
        zero_radius["lower_expected_change"]
        == zero_radius["upper_expected_change"]
        == "-7/32"
    )

    baseline, candidate = _plans(_environment(discount=0.0))
    result = adaptive_reward_bounds(baseline, candidate, reward_radius=7)
    assert result["horizon"] == 3
    assert result["state_steps"] == 2
    assert result["transition_terms"] == 4
    assert result["coefficients"] == []
    assert result["nominal_expected_change"] == result["upper_expected_change"] == "0"


def test_reward_bounds_reject_invalid_pairs_radii_and_work_limits():
    environment = _environment()
    baseline, candidate = _plans(environment)
    shorter, _ = _plans(environment, depth=2)
    changed, _ = _plans(_environment(discount=1.0))
    with pytest.raises(ReplayMismatch, match="different effective horizons"):
        adaptive_reward_bounds(baseline, shorter, reward_radius=0)
    with pytest.raises(ReplayMismatch, match="different environment fingerprints"):
        adaptive_reward_bounds(baseline, changed, reward_radius=0)
    with pytest.raises(FormatError, match="reward radius must be nonnegative"):
        adaptive_reward_bounds(baseline, candidate, reward_radius=-1)
    for bad in (True, float("inf"), float("nan")):
        with pytest.raises(FormatError, match="reward radius must be a finite number"):
            adaptive_reward_bounds(baseline, candidate, reward_radius=bad)
    with pytest.raises(FormatError, match="exceed the state step limit"):
        adaptive_reward_bounds(baseline, candidate, reward_radius=0, max_state_steps=4)
    with pytest.raises(FormatError, match="exceed the transition term limit"):
        adaptive_reward_bounds(
            baseline, candidate, reward_radius=0, max_transition_terms=8
        )


def test_reward_bounds_limit_fraction_field_and_serialized_record_sizes(monkeypatch):
    baseline, candidate = _plans(_environment())
    with monkeypatch.context() as patch:
        patch.setattr("decisiongraph.adaptive_reward_bounds._MAX_RATIONAL_BITS", 4)
        with pytest.raises(FormatError, match="4-bit rational limit"):
            adaptive_reward_bounds(baseline, candidate, reward_radius=Fraction(1, 2))
    with monkeypatch.context() as patch:
        patch.setattr("decisiongraph.adaptive_reward_bounds._MAX_REWARD_FIELDS", 1)
        with pytest.raises(FormatError, match="exceed 1 reward fields"):
            adaptive_reward_bounds(baseline, candidate, reward_radius=0)
    monkeypatch.setattr("decisiongraph.adaptive_reward_bounds._MAX_ROW_BYTES", 1)
    with pytest.raises(FormatError, match="coefficient rows exceed 1 bytes"):
        adaptive_reward_bounds(baseline, candidate, reward_radius=0)


def test_reward_bound_receipt_recomputes_the_effective_radius_and_plans(
    plan_files, tmp_path, capsys
):
    paths, baseline, candidate = plan_files
    receipt = tmp_path / "bounds.json"
    args = (*paths, "--reward-radius", "1/2")
    assert main((*args, "--report", str(receipt))) == 0
    stdout = capsys.readouterr().out
    expected = adaptive_reward_bounds(baseline, candidate, reward_radius=Fraction(1, 2))
    assert stdout == encode(expected) + "\n"
    raw = receipt.read_bytes()
    document = decode(raw)
    assert document.pop("sha256") == document_hash(expected)
    assert document == expected
    assert main((*args, "--verify-report", str(receipt))) == 0
    assert capsys.readouterr().out == stdout

    assert (
        main((*paths, "--reward-radius", "1/4", "--verify-report", str(receipt))) == 1
    )
    mismatch = capsys.readouterr()
    assert "differs from verified inputs" in mismatch.err
    assert not mismatch.out
    assert receipt.read_bytes() == raw

    document["lower_expected_change"] = "0"
    write_document(receipt, {**document, "sha256": document_hash(document)})
    assert main((*args, "--verify-report", str(receipt))) == 1
    forged = capsys.readouterr()
    assert "differs from verified inputs" in forged.err
    assert not forged.out


def test_reward_bound_save_protects_inputs_and_keeps_prior_report_on_plan_error(
    plan_files, tmp_path, capsys
):
    paths, _, _ = plan_files
    plan = Path(paths[-1])
    inputs = {path: Path(path).read_bytes() for path in paths}
    alias = tmp_path / "alias.json"
    alias.hardlink_to(plan)
    args = (*paths, "--reward-radius", "1/2", "--report")
    for destination in (*paths, str(alias)):
        assert main((*args, destination)) == 1
        rejected = capsys.readouterr()
        assert "output would overwrite input" in rejected.err
        assert not rejected.out
    assert {path: Path(path).read_bytes() for path in paths} == inputs

    prior = tmp_path / "prior.json"
    prior.write_bytes(b"previous result\n")
    unsealed = decode(plan.read_bytes())
    unsealed["sha256"] = "0" * 64
    write_document(plan, unsealed)
    assert main((*args, str(prior))) == 1
    mismatch = capsys.readouterr()
    assert "adaptive policy seal differs" in mismatch.err
    assert not mismatch.out
    assert prior.read_bytes() == b"previous result\n"


def _interval_document(*entries):
    return {
        "schema": "decisiongraph.reward-change-intervals.v2",
        "intervals": [
            {
                "state": "loop",
                "action": action,
                "outcome": outcome,
                "lower": lower,
                "upper": upper,
            }
            for action, outcome, lower, upper in entries
        ],
    }


def test_reward_interval_overrides_match_heterogeneous_corner_extrema(plan_files):
    _, baseline, candidate = plan_files
    document = _interval_document(("stop", 0, "0", "1/4"), ("collect", 0, "-1/4", "1"))
    intervals = RewardChangeIntervals.from_dict(document)
    report = adaptive_reward_bounds(
        baseline, candidate, reward_radius=Fraction(1, 2), reward_intervals=intervals
    )
    assert report["reward_intervals_sha256"] == intervals.fingerprint
    assert report["reward_interval_fields"] == 2
    assert report["nominal_expected_change"] == "-7/32"
    independent = []
    for first, second, final in product(
        (Fraction(-1, 4), Fraction(1)),
        (Fraction(-1, 2), Fraction(1, 2)),
        (Fraction(0), Fraction(1, 4)),
    ):
        reward = (1 + first, 2 + second, 1 + final)
        independent.append(
            _path_mean(("collect", "stop"), reward)
            - _path_mean(("collect", "collect", "collect"), reward)
        )
    assert report["lower_expected_change"] == str(min(independent)) == "-29/64"
    assert report["upper_expected_change"] == str(max(independent)) == "-5/128"

    reordered = _interval_document(
        ("collect", 0, "-2/8", "1/1"), ("stop", 0, "0", "2/8")
    )
    assert (
        RewardChangeIntervals.from_dict(reordered).fingerprint == intervals.fingerprint
    )


def test_reward_interval_receipt_binds_an_override_with_zero_exposure(
    plan_files, tmp_path, capsys
):
    paths, baseline, candidate = plan_files
    interval_path, receipt = tmp_path / "overrides.json", tmp_path / "result.json"
    first = _interval_document(("idle", 0, "-9", "2"))
    modified = _interval_document(("idle", 0, "-9", "3"))
    write_document(interval_path, first)
    args = (*paths, "--reward-radius", "1/2", "--reward-intervals", str(interval_path))
    assert main((*args, "--report", str(receipt))) == 0
    stdout = capsys.readouterr().out
    assert main((*args, "--verify-report", str(receipt))) == 0
    assert capsys.readouterr().out == stdout
    saved = receipt.read_bytes()
    first_report = decode(stdout.encode())
    changed = adaptive_reward_bounds(
        baseline,
        candidate,
        reward_radius=Fraction(1, 2),
        reward_intervals=RewardChangeIntervals.from_dict(modified),
    )
    assert changed.pop("reward_intervals_sha256") != first_report.pop(
        "reward_intervals_sha256"
    )
    assert changed == first_report

    write_document(interval_path, modified)
    assert main((*args, "--verify-report", str(receipt))) == 1
    rejected = capsys.readouterr()
    assert "differs from verified inputs" in rejected.err
    assert not rejected.out
    assert receipt.read_bytes() == saved
    source = interval_path.read_bytes()
    assert main((*args, "--report", str(interval_path))) == 1
    assert "output would overwrite input" in capsys.readouterr().err
    assert interval_path.read_bytes() == source


def test_reward_interval_bounds_reject_invalid_and_unknown_fields(
    plan_files, monkeypatch
):
    _, baseline, candidate = plan_files
    with pytest.raises(FormatError, match="duplicate reward interval field"):
        RewardChangeIntervals.from_dict(
            _interval_document(("collect", 0, "0", "1"), ("collect", 0, "1", "2"))
        )
    with pytest.raises(
        FormatError, match="lower bound must be at most its upper bound"
    ):
        RewardChangeIntervals.from_dict(_interval_document(("collect", 0, "2", "1")))
    with pytest.raises(FormatError, match="bounded fraction string"):
        RewardChangeIntervals.from_dict(_interval_document(("collect", 0, "0", "1/0")))
    with pytest.raises(FormatError, match="4,096-bit rational limit"):
        RewardChangeInterval("loop", "collect", 0, Fraction(0), Fraction(2**4096))
    wrong = RewardChangeIntervals.from_dict(_interval_document(("stop", 1, "0", "1")))
    with pytest.raises(FormatError, match="unknown reward interval field"):
        adaptive_reward_bounds(
            baseline, candidate, reward_radius=0, reward_intervals=wrong
        )
    for limit in (1, 8):
        monkeypatch.setattr("decisiongraph.reward_intervals._MAX_INTERVAL_ROW_BYTES", limit)
        with pytest.raises(
            FormatError, match=f"reward interval rows exceed {limit} bytes"
        ):
            RewardChangeIntervals.from_dict(_interval_document(("stop", 0, "0", "1")))


def _budget_vertices(intervals, budget):
    # Each orthant is a box cut by one linear inequality. Its vertices have at
    # most one coordinate away from an endpoint of that box.
    orthants = [
        ((lower, Fraction(0)), (Fraction(0), upper))
        if lower < 0 < upper
        else ((lower, upper),)
        for lower, upper in intervals
    ]
    return {
        vertex for box in product(*orthants) for vertex in _box_vertices(box, budget)
    }


def _box_vertices(box, budget):
    vertices = {point for point in product(*box) if sum(map(abs, point)) <= budget}
    for free, (lower, upper) in enumerate(box):
        for fixed in product(
            *(bounds for axis, bounds in enumerate(box) if axis != free)
        ):
            remaining = budget - sum(map(abs, fixed))
            if remaining >= 0:
                vertices.update(
                    (*fixed[:free], value, *fixed[free:])
                    for value in (-remaining, remaining)
                    if lower <= value <= upper
                )
    return vertices


def _changed_mean(point):
    rewards = tuple(
        value + change for value, change in zip((1, 2, 1), point[:3], strict=True)
    )
    return _path_mean(("collect", "stop"), rewards) - _path_mean(
        ("collect", "collect", "collect"), rewards
    )


def _witness_values(report, side):
    witness = report[f"{side}_witness"]
    changes = {
        (row["action"], row["outcome"]): Fraction(row["reward_change"])
        for row in witness["changes"]
    }
    order = (("collect", 0), ("collect", 1), ("stop", 0), ("idle", 0))
    point = tuple(changes.get(key, Fraction(0)) for key in order)
    assert sum(map(abs, point)) == Fraction(witness["used_reward_budget"])
    assert _changed_mean(point) == Fraction(report[f"{side}_expected_change"])
    return point


def test_total_reward_budget_matches_exact_vertices_and_breaks_endpoint_ties(
    plan_files,
):
    _, baseline, candidate = plan_files
    radius, budget = Fraction(1, 2), Fraction(3, 4)
    report = adaptive_reward_bounds(
        baseline, candidate, reward_radius=radius, total_reward_budget=budget
    )
    oracle = [
        _changed_mean(point)
        for point in _budget_vertices([(-radius, radius)] * 3, budget)
    ]
    assert (
        Fraction(report["lower_expected_change"]) == min(oracle) == Fraction(-49, 128)
    )
    assert Fraction(report["upper_expected_change"]) == max(oracle) == Fraction(-7, 128)
    assert report["required_reward_budget"] == "0"
    assert _witness_values(report, "lower") == (Fraction(1, 4), 0, Fraction(-1, 2), 0)
    assert _witness_values(report, "upper") == (Fraction(-1, 4), 0, Fraction(1, 2), 0)


def test_total_reward_budget_counts_every_forced_adjustment(plan_files):
    _, baseline, candidate = plan_files
    intervals = RewardChangeIntervals.from_dict(
        _interval_document(
            ("collect", 0, "1/4", "1/2"),
            ("stop", 0, "-1/4", "-1/8"),
            ("idle", 0, "1/8", "1/8"),
        )
    )
    radius = Fraction(1, 2)
    with pytest.raises(FormatError, match="below the required interval adjustments"):
        adaptive_reward_bounds(
            baseline,
            candidate,
            reward_radius=radius,
            reward_intervals=intervals,
            total_reward_budget=Fraction(3, 8),
        )
    options = {"reward_radius": radius, "reward_intervals": intervals}
    forced = adaptive_reward_bounds(
        baseline, candidate, total_reward_budget=Fraction(1, 2), **options
    )
    assert forced["required_reward_budget"] == "1/2"
    assert (
        forced["lower_expected_change"] == forced["upper_expected_change"] == "-37/128"
    )
    assert _witness_values(forced, "lower") == (
        Fraction(1, 4),
        0,
        Fraction(-1, 8),
        Fraction(1, 8),
    )

    budget = Fraction(5, 8)
    report = adaptive_reward_bounds(
        baseline, candidate, total_reward_budget=budget, **options
    )
    corners = _budget_vertices(
        (
            (Fraction(1, 4), Fraction(1, 2)),
            (-radius, radius),
            (Fraction(-1, 4), Fraction(-1, 8)),
            (Fraction(1, 8), Fraction(1, 8)),
        ),
        budget,
    )
    values = [_changed_mean(point) for point in corners]
    assert (
        Fraction(report["lower_expected_change"]) == min(values) == Fraction(-41, 128)
    )
    assert (
        Fraction(report["upper_expected_change"]) == max(values) == Fraction(-69, 256)
    )
    assert sum(map(abs, _witness_values(report, "lower"))) == budget
    assert sum(map(abs, _witness_values(report, "upper"))) == budget


def test_total_reward_budget_receipt_requires_the_original_budget(
    plan_files, tmp_path, capsys
):
    paths, _, _ = plan_files
    receipt = tmp_path / "budget.json"
    args = (*paths, "--reward-radius", "1/2", "--total-reward-budget")
    assert main((*args, "3/4", "--report", str(receipt))) == 0
    stdout = capsys.readouterr().out
    assert main((*args, "3/4", "--verify-report", str(receipt))) == 0
    assert capsys.readouterr().out == stdout
    saved = receipt.read_bytes()
    assert main((*args, "1", "--verify-report", str(receipt))) == 1
    refused = capsys.readouterr()
    assert "differs from verified inputs" in refused.err
    assert not refused.out
    assert receipt.read_bytes() == saved


def test_grouped_reward_bounds_share_one_exposure_and_keep_query_order(
    plan_files, monkeypatch
):
    _, baseline, candidate = plan_files
    intervals = RewardChangeIntervals.from_dict(
        _interval_document(("stop", 0, "0", "1/4"))
    )
    first = RewardBoundQuery(Fraction(1, 2))
    queries = (
        first,
        RewardBoundQuery(0, intervals),
        RewardBoundQuery(Fraction(1, 4), intervals, Fraction(1, 8)),
        first,
    )
    single = [
        adaptive_reward_bounds(
            baseline,
            candidate,
            reward_radius=item.reward_radius,
            reward_intervals=item.reward_intervals,
            total_reward_budget=item.total_reward_budget,
        )
        for item in queries
    ]
    original = reward_runtime._accumulate
    observed = []

    def accumulate(policy, sign, exposure):
        observed.append((policy.fingerprint, sign))
        original(policy, sign, exposure)

    monkeypatch.setattr(reward_runtime, "_accumulate", accumulate)
    report = adaptive_reward_bounds_many(
        baseline, candidate, queries, max_state_steps=5, max_transition_terms=9
    )
    assert observed == [(baseline.fingerprint, -1), (candidate.fingerprint, 1)]
    assert report["transition_terms"] == 9
    assert report["schema"] == "decisiongraph.adaptive-reward-bounds-queries.v2"
    shared = {
        field: value
        for field, value in report.items()
        if field not in {"schema", "queries"}
    }
    reconstructed = [
        {"schema": "decisiongraph.adaptive-reward-bounds.v2", **shared, **row}
        for row in report["queries"]
    ]
    assert [encode(row) for row in reconstructed] == [encode(row) for row in single]
    assert [row["reward_radius"] for row in report["queries"]] == [
        "1/2",
        "0",
        "1/4",
        "1/2",
    ]


def test_grouped_reward_bounds_identify_infeasible_query_and_bound_work(
    plan_files, monkeypatch
):
    _, baseline, candidate = plan_files
    query = RewardBoundQuery(1)
    for outside in ((), (query,) * 65):
        with pytest.raises(
            FormatError, match="query count must be an integer between 1 and 64"
        ):
            adaptive_reward_bounds_many(baseline, candidate, outside)
    required = RewardChangeIntervals.from_dict(
        _interval_document(("idle", 0, "1", "1"))
    )
    impossible = RewardBoundQuery(0, required, 0)
    with pytest.raises(FormatError, match="query 2: total reward budget is below"):
        adaptive_reward_bounds_many(baseline, candidate, (query, impossible))
    with pytest.raises(FormatError, match="query 1: reward radius must be nonnegative"):
        adaptive_reward_bounds_many(baseline, candidate, (RewardBoundQuery(-1),))

    monkeypatch.setattr(reward_runtime, "_MAX_ROW_BYTES", 1)
    with pytest.raises(FormatError, match="query rows exceed 1 bytes"):
        adaptive_reward_bounds_many(baseline, baseline, (query,))


def test_grouped_reward_query_file_matches_api_and_replays_exact_order(
    plan_files, tmp_path, capsys
):
    paths, baseline, candidate = plan_files
    queries, receipt = tmp_path / "queries.json", tmp_path / "grouped.json"
    one = {"reward_radius": "1/2"}
    two = {
        "reward_radius": "1/4",
        "total_reward_budget": "1/8",
        "reward_intervals": _interval_document(("stop", 0, "0", "1/4")),
    }
    document = {"schema": "decisiongraph.adaptive-reward-queries.v2", "queries": [one, two, one]}
    write_document(queries, document)
    args = (*paths, "--queries", str(queries))
    assert main((*args, "--report", str(receipt))) == 0
    output = capsys.readouterr().out
    expected = adaptive_reward_bounds_many(
        baseline,
        candidate,
        tuple(RewardBoundQuery.from_dict(item) for item in document["queries"]),
    )
    assert output == encode(expected) + "\n"
    assert [row["reward_radius"] for row in decode(output.encode())["queries"]] == [
        "1/2",
        "1/4",
        "1/2",
    ]
    raw = receipt.read_bytes()
    assert main((*args, "--verify-report", str(receipt))) == 0
    assert capsys.readouterr().out == output

    document["queries"] = [two, one, one]
    write_document(queries, document)
    assert main((*args, "--verify-report", str(receipt))) == 1
    refused = capsys.readouterr()
    assert "differs from verified inputs" in refused.err
    assert not refused.out
    assert receipt.read_bytes() == raw
    with pytest.raises(SystemExit, match="2"):
        main((*args, "--total-reward-budget", "0"))
    assert "require --reward-radius" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("bad_query", "detail"),
    [
        ({"reward_radius": 0.5}, "must be a fraction string"),
        (
            {
                "reward_radius": "0",
                "total_reward_budget": "0",
                "reward_intervals": _interval_document(("idle", 0, "1", "1")),
            },
            "below the required interval adjustments",
        ),
    ],
)
def test_grouped_query_failure_and_alias_leave_existing_report_intact(
    plan_files, tmp_path, capsys, bad_query, detail
):
    paths, _, _ = plan_files
    queries, receipt = tmp_path / "queries.json", tmp_path / "group.json"
    write_document(
        queries,
        {
            "schema": "decisiongraph.adaptive-reward-queries.v2",
            "queries": [{"reward_radius": "1/2"}, bad_query],
        },
    )
    receipt.write_bytes(b"earlier grouped result\n")
    args = (*paths, "--queries", str(queries), "--report")
    assert main((*args, str(receipt))) == 1
    refusal = capsys.readouterr()
    assert "reward bound query 2" in refusal.err
    assert detail in refusal.err
    assert not refusal.out
    assert receipt.read_bytes() == b"earlier grouped result\n"
    original = queries.read_bytes()
    alias = tmp_path / "query-alias.json"
    alias.hardlink_to(queries)
    assert main((*args, str(alias))) == 1
    assert "output would overwrite input" in capsys.readouterr().err
    assert queries.read_bytes() == original
