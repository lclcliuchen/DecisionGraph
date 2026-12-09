from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest

from decisiongraph.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from decisiongraph.adaptive_coverage import audit_adaptive_rollouts, main
from decisiongraph.adaptive_rollouts import AdaptiveRolloutPolicy
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import decode, encode
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.records import write_document, write_traces
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _environment(states, *, initial="start", horizon=2, discount=0.0):
    return PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": initial,
        "horizon": horizon,
        "discount": discount,
        "states": {
            name: {"inputs": {}, "actions": actions} for name, actions in states.items()
        },
    })


def _policy(environment, settings):
    report = solve_adaptive_policy(environment, settings)
    return AdaptiveRolloutPolicy(environment, settings, report.to_dict())


def _weighted(*choices):
    return {
        "outcomes": [
            {"reward": reward, "next": successor, "weight": weight}
            for reward, successor, weight in choices
        ]
    }


@pytest.fixture
def cohort(tmp_path):
    environment = _environment({
        "start": {
            "route": _weighted((1.0, "loop", 2), (1.0, "loop", 1), (0.0, None, 1)),
            "stop": {"reward": 0, "next": "side"},
        },
        "loop": {
            "route": {"reward": 6, "next": "loop"},
            "stop": _weighted((3.0, None, 1), (3.0, "loop", 1)),
        },
        "side": {
            "route": {"reward": -3, "next": None},
            "stop": {"reward": 0, "next": None},
        },
    })
    settings = AdaptivePolicySettings(
        2, 8, 32, available_actions_by_step=((1, (("loop", ("stop",)),)),)
    )
    policy = _policy(environment, settings)
    rows = tuple(
        policy.sample(f"episode-{index}", seed=seed)
        for index, seed in enumerate((0, 3, 3))
    )
    path = tmp_path / "adaptive.jsonl"
    write_traces(path, rows)
    return policy, path, rows


def test_adaptive_coverage_uses_selected_state_step_actions_and_distinct_seeds(cohort):
    policy, path, rows = cohort
    assert rows[0].terminated
    assert not rows[1].terminated
    assert [event.action for event in rows[1].steps] == ["route", "stop"]

    digest = sha256(path.read_bytes()).hexdigest()
    report = audit_adaptive_rollouts(policy, path, expected_source_sha256=digest)
    assert report["source_trace_sha256"] == digest
    assert report["graph_sha256"] == policy.fingerprint
    assert report["horizon"] == 2
    assert report["outcome_rows"] == 6
    assert report["reachable_state_steps"] == 2
    assert report["verified_episodes"] == 3
    assert report["distinct_seeds"] == report["included_episodes"] == 2
    assert report["excluded_repeated_episodes"] == 1

    # Two hidden outcomes merge at the loop before the next decision.
    routes = (
        (Fraction(1, 4), ("start",), True),
        *(
            (incoming * Fraction(1, 2), ("start", "loop"), terminal)
            for incoming in (Fraction(1, 2), Fraction(1, 4))
            for terminal in (True, False)
        ),
    )
    start, loop, side = report["decisions"]
    for row, state, step, action, seen in (
        (start, "start", 0, "route", 2),
        (loop, "loop", 1, "stop", 1),
        (side, "side", 1, "stop", 0),
    ):
        mass = sum(
            weight
            for weight, visits, _ in routes
            if visits[step : step + 1] == (state,)
        )
        assert (row["state"], row["step"], row["action"]) == (state, step, action)
        assert row["reachable"] == bool(mass)
        assert Fraction(row["expected_per_episode"]) == mass
        assert row["recorded_count"] == seen
        assert Fraction(row["recorded_per_episode"]) == Fraction(seen, 2)

    assert [branch["expected_per_episode"] for branch in loop["outcomes"]] == [
        "3/8",
        "3/8",
    ]
    assert [branch["recorded_count"] for branch in loop["outcomes"]] == [0, 1]
    assert report["steps"]["expected_per_episode"] == str(
        sum(weight * len(visits) for weight, visits, _ in routes)
    )
    assert report["steps"]["recorded_count"] == 3
    for key, terminal in (("terminal", True), ("horizon_cutoff", False)):
        assert report[key]["expected_per_episode"] == str(
            sum(weight for weight, _, ended in routes if terminal == ended)
        )
        assert report[key]["recorded_per_episode"] == "1/2"

    repeated = audit_adaptive_rollouts(policy, path, include_repeated_seeds=True)
    assert repeated["included_episodes"] == 3
    assert repeated["excluded_repeated_episodes"] == 0
    assert repeated["horizon_cutoff"]["recorded_per_episode"] == "2/3"
    assert repeated["horizon_cutoff"]["expected_per_episode"] == "3/8"


def test_adaptive_coverage_checks_raw_revision_and_resamples_every_episode(cohort):
    policy, path, rows = cohort
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    path.write_bytes(raw.replace(b"\n", b"\r\n"))
    with pytest.raises(ReplayMismatch, match="source SHA-256 differs"):
        audit_adaptive_rollouts(policy, path, expected_source_sha256=digest)

    write_traces(path, (*rows[:-1], replace(rows[-1], discounted_return=2.0)))
    with pytest.raises(ReplayMismatch, match=r"line 3: .*discounted return"):
        audit_adaptive_rollouts(policy, path)


@pytest.mark.parametrize("replace_path", [False, True])
def test_adaptive_coverage_refuses_file_changes_after_incremental_counting(
    cohort, monkeypatch, replace_path
):
    policy, path, rows = cohort
    raw = path.read_bytes()
    original = AdaptiveRolloutPolicy.verify
    seen = []

    def verify(current, episode):
        original(current, episode)
        seen.append(episode.id)
        if len(seen) == len(rows):
            if replace_path:
                replacement = path.with_suffix(".replacement")
                replacement.write_bytes(raw)
                replacement.replace(path)
            else:
                revised = raw.replace(b'"seed":0', b'"seed":1', 1)
                assert revised != raw
                assert len(revised) == len(raw)
                path.write_bytes(revised)

    monkeypatch.setattr(AdaptiveRolloutPolicy, "verify", verify)
    with pytest.raises(
        ReplayMismatch, match="policy trace source changed during replay"
    ):
        audit_adaptive_rollouts(
            policy, path, expected_source_sha256=sha256(raw).hexdigest()
        )
    assert seen == [row.id for row in rows]


def test_adaptive_coverage_bounds_selected_outcome_rows_before_reading(cohort):
    policy, path, _ = cohort
    assert audit_adaptive_rollouts(policy, path, max_outcomes=6)["outcome_rows"] == 6
    path.unlink()
    with pytest.raises(FormatError, match="5-outcome limit"):
        audit_adaptive_rollouts(policy, path, max_outcomes=5)
    with pytest.raises(FormatError, match="outcome limit must be an integer"):
        audit_adaptive_rollouts(policy, path, max_outcomes=True)
    with pytest.raises(FormatError, match="include_repeated_seeds must be a boolean"):
        audit_adaptive_rollouts(policy, path, include_repeated_seeds=1)


def test_adaptive_coverage_tracks_tiny_modeled_mass_at_zero_discount(tmp_path):
    environment = _environment(
        {"stay": {"play": _weighted((0, "stay", 1), (0, None, 1))}},
        initial="stay",
        horizon=1024,
    )
    policy = _policy(environment, AdaptivePolicySettings(1024, 1024, 2048))
    path = tmp_path / "tiny.jsonl"
    write_traces(path, (policy.sample("trial", seed=0),))
    report = audit_adaptive_rollouts(policy, path)
    final = report["decisions"][-1]
    assert final["reachable"]
    assert final["recorded_count"] == 0
    assert Fraction(final["expected_per_episode"]) == Fraction(1, 2**1023)
    assert Fraction(report["horizon_cutoff"]["expected_per_episode"]) == Fraction(
        1, 2**1024
    )
    assert Fraction(report["steps"]["expected_per_episode"]) == 2 - Fraction(1, 2**1023)


def test_adaptive_coverage_refuses_mass_and_serialization_over_budget(
    cohort, monkeypatch
):
    policy, path, _ = cohort
    with monkeypatch.context() as patch:
        patch.setattr("decisiongraph.adaptive_coverage._MAX_MASS_BITS", 2)
        with pytest.raises(FormatError, match="2-bit mass limit"):
            audit_adaptive_rollouts(policy, path)
    monkeypatch.setattr("decisiongraph.adaptive_coverage._MAX_ROW_BYTES", 1)
    with pytest.raises(FormatError, match="coverage rows exceed 1 bytes"):
        audit_adaptive_rollouts(policy, path)


def test_adaptive_coverage_cli_matches_python_and_rejects_a_stale_pin(tmp_path, capsys):
    environment_path = _EXAMPLES / "service.neural.uncertain.json"
    settings_path = _EXAMPLES / "service.policy.adaptive.json"
    policy = _policy(
        PolicyEnvironment.from_dict(decode(environment_path.read_bytes())),
        AdaptivePolicySettings.from_dict(decode(settings_path.read_bytes())),
    )
    plan, trace = tmp_path / "plan.json", tmp_path / "trace.jsonl"
    write_document(plan, policy.plan.to_dict())
    write_traces(
        trace,
        (
            policy.sample(f"service-{index}", seed=seed)
            for index, seed in enumerate((2, 4, 2))
        ),
    )
    raw = trace.read_bytes()
    pin = sha256(raw).hexdigest()
    args = (
        *map(str, (environment_path, settings_path, plan, trace)),
        "--expected-source-sha256",
        pin,
        "--include-repeated-seeds",
        "--max-outcomes",
        "32",
    )
    assert main(args) == 0
    checked = capsys.readouterr()
    assert not checked.err
    expected = audit_adaptive_rollouts(
        policy,
        trace,
        expected_source_sha256=pin,
        include_repeated_seeds=True,
        max_outcomes=32,
    )
    assert checked.out == encode(expected) + "\n"
    assert expected["included_episodes"] == 3

    padded = raw.replace(b"\n", b"\r\n")
    trace.write_bytes(padded)
    assert main(args) == 1
    refused = capsys.readouterr()
    assert "source SHA-256 differs" in refused.err
    assert not refused.out
    assert trace.read_bytes() == padded
