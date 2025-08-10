from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from ldp.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from ldp.adaptive_rollouts import AdaptiveRolloutPolicy, main
from ldp.experiment import ReplayMismatch
from ldp.formats import decode, document_hash
from ldp.policy import PolicyEnvironment
from ldp.policy_records import MAX_POLICY_SEED, PolicyEpisode
from ldp.records import write_document
from ldp.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _environment(actions, *, discount=1.0):
    return PolicyEnvironment.from_dict({
        "schema": "ldp.policy-environment.v2",
        "initial": "loop",
        "horizon": 4,
        "discount": discount,
        "states": {"loop": {"inputs": {}, "actions": actions}},
    })


def _outcomes(*edges):
    return {
        "outcomes": [
            {"reward": reward, "next": destination, "weight": weight}
            for reward, destination, weight in edges
        ],
    }


@pytest.fixture
def adaptive():
    environment = _environment({
        "gain": _outcomes((1, "loop", 3), (0, None, 1)),
        "stop": {"reward": 1.5, "next": None},
    })
    settings = AdaptivePolicySettings(2, 8, 32)
    plan = solve_adaptive_policy(environment, settings)
    return environment, settings, plan.to_dict()


def test_adaptive_trace_replays_a_step_dependent_action_and_hidden_outcome(adaptive):
    environment, settings, saved = adaptive
    policy = AdaptiveRolloutPolicy(environment, settings, saved)
    assert policy.plan.action("loop", 0) == "gain"
    assert policy.plan.action("loop", 1) == "stop"
    assert policy.plan.summary()["expected_return"] == float(
        Fraction(3, 4) * Fraction(5, 2)
    )
    assert policy.plan.horizon == 2

    for seed in (0, 3):
        oracle = Random(seed)
        expected_draw = oracle.random()
        expected_outcome_draw = oracle.random()
        early = expected_outcome_draw >= 0.75
        trace = policy.sample(f"adaptive-{seed}", seed=seed)
        assert trace.graph_fingerprint == saved["sha256"]
        assert trace.environment_fingerprint == environment.fingerprint
        assert trace.terminated
        assert trace.steps[0].state == "loop"
        assert trace.steps[0].action == "gain"
        assert trace.steps[0].probability == 1
        assert trace.steps[0].draw == expected_draw
        assert trace.steps[0].outcome_draw == expected_outcome_draw
        assert trace.steps[0].outcome == int(early)
        assert trace.steps[0].outcome_probability == (0.25 if early else 0.75)
        assert trace.discounted_return == (0 if early else 2.5)
        if not early:
            assert trace.steps[1].action == "stop"
            assert trace.steps[1].draw == oracle.random()
            assert trace.steps[1].outcome_draw is None
        policy.verify(PolicyEpisode.from_dict(trace.to_dict()))


def test_adaptive_trace_keeps_final_reward_and_live_state_at_plan_cutoff():
    environment = _environment(
        {"gain": _outcomes((2, "loop", 2), (-1, None, 1))}, discount=0.5
    )
    settings = AdaptivePolicySettings(2, 8, 32)
    plan = solve_adaptive_policy(environment, settings)
    policy = AdaptiveRolloutPolicy(environment, settings, plan.to_dict())
    trace = policy.sample("cutoff", seed=3)
    assert environment.horizon == 4
    assert len(trace.steps) == 2
    assert trace.steps[-1].next_state == "loop"
    assert not trace.terminated
    assert trace.discounted_return == 3
    assert sum(step.reward for step in trace.steps) == 4
    assert policy.plan.summary()["truncation_probability"] == pytest.approx(4 / 9)
    policy.verify(trace)


def test_adaptive_policy_requires_recomputed_plan_not_only_self_consistent_seal(
    adaptive,
):
    environment, settings, saved = adaptive
    altered = deepcopy(saved)
    altered["decisions"][0]["selected"] = "stop"
    altered.pop("sha256")
    altered["sha256"] = document_hash(altered)
    with pytest.raises(ReplayMismatch, match="policy decisions or values differ"):
        AdaptiveRolloutPolicy(environment, settings, altered)

    with pytest.raises(
        ReplayMismatch, match="environment or settings identity differs"
    ):
        AdaptiveRolloutPolicy(environment, replace(settings, max_depth=1), saved)
    invalid = {**saved, "sha256": "0" * 64}
    with pytest.raises(ReplayMismatch, match="policy seal differs"):
        AdaptiveRolloutPolicy(environment, settings, invalid)


def test_adaptive_verify_detects_changed_trace_fields_and_invalid_seed(adaptive):
    environment, settings, saved = adaptive
    policy = AdaptiveRolloutPolicy(environment, settings, saved)
    trace = policy.sample("verified", seed=3)
    with pytest.raises(ReplayMismatch, match="different graph fingerprint"):
        policy.verify(replace(trace, graph_fingerprint="0" * 64))
    with pytest.raises(ReplayMismatch, match="different environment fingerprint"):
        policy.verify(replace(trace, environment_fingerprint="0" * 64))
    with pytest.raises(ReplayMismatch, match="step 1 differs"):
        policy.verify(
            replace(trace, steps=(replace(trace.steps[0], reward=5), trace.steps[1]))
        )
    with pytest.raises(ReplayMismatch, match="different discounted return"):
        policy.verify(replace(trace, discounted_return=10))
    with pytest.raises(FormatError, match="policy seed must be an integer"):
        policy.sample("invalid-seed", seed=-1)


def test_adaptive_rollouts_execute_the_checked_in_weighted_service_plan():
    environment = PolicyEnvironment.from_dict(
        decode((_EXAMPLES / "service.neural.uncertain.json").read_bytes())
    )
    settings = AdaptivePolicySettings.from_dict(
        decode((_EXAMPLES / "service.policy.adaptive.json").read_bytes())
    )
    plan = solve_adaptive_policy(environment, settings)
    policy = AdaptiveRolloutPolicy(environment, settings, plan.to_dict())
    traces = tuple(policy.sample(f"service-{seed}", seed=seed) for seed in range(8))
    assert all(trace.steps[0].action == "allocate" for trace in traces)
    assert {trace.steps[0].outcome for trace in traces} == {0, 1}
    for trace in traces:
        policy.verify(trace)


@pytest.fixture
def adaptive_files(tmp_path):
    environment_path = _EXAMPLES / "service.neural.uncertain.json"
    settings_path = _EXAMPLES / "service.policy.adaptive.json"
    environment = PolicyEnvironment.from_dict(decode(environment_path.read_bytes()))
    settings = AdaptivePolicySettings.from_dict(decode(settings_path.read_bytes()))
    plan = solve_adaptive_policy(environment, settings)
    report, trace = tmp_path / "plan.json", tmp_path / "adaptive.jsonl"
    write_document(report, plan.to_dict())
    return (
        report,
        trace,
        tuple(map(str, (environment_path, settings_path, report, trace))),
    )


def test_adaptive_cli_sample_and_verify_with_raw_pin(adaptive_files, capsys):
    report, trace, args = adaptive_files
    assert main(("sample", *args, "--seed", "0", "--count", "8")) == 0
    assert decode(capsys.readouterr().out.encode()) == {"written": 8}
    original = trace.read_bytes()
    plan = decode(report.read_bytes())
    assert decode(original.splitlines()[0])["graph_sha256"] == plan["sha256"]
    pin = ("--expected-source-sha256", sha256(original).hexdigest())
    assert main(("verify", *args, *pin)) == 0
    assert decode(capsys.readouterr().out.encode()) == {"verified": 8}

    updated = original.replace(b"\n", b"\r\n").removesuffix(b"\r\n")
    trace.write_bytes(updated)
    assert main(("verify", *args, *pin)) == 1
    failure = capsys.readouterr()
    assert "source SHA-256 differs" in failure.err
    assert not failure.out
    assert (
        main(("verify", *args, "--expected-source-sha256", sha256(updated).hexdigest()))
        == 0
    )
    assert decode(capsys.readouterr().out.encode()) == {"verified": 8}


def test_adaptive_cli_rejects_seed_wrap_and_rechecks_seal_before_writing(
    adaptive_files, capsys
):
    report, trace, args = adaptive_files
    previous = b"previous trace\n"
    trace.write_bytes(previous)
    assert main(("sample", *args, "--seed", str(MAX_POLICY_SEED), "--count", "2")) == 1
    assert "first policy seed must be an integer" in capsys.readouterr().err
    assert trace.read_bytes() == previous
    assert main(("sample", *args[:-1], str(report))) == 1
    assert "output would overwrite input" in capsys.readouterr().err

    invalid = decode(report.read_bytes())
    invalid["sha256"] = "0" * 64
    write_document(report, invalid)
    assert main(("sample", *args)) == 1
    failure = capsys.readouterr()
    assert "adaptive policy seal differs" in failure.err
    assert not failure.out
    assert trace.read_bytes() == previous


def test_adaptive_cli_bounds_episode_count_for_verification(
    adaptive_files, monkeypatch, capsys
):
    _, _, args = adaptive_files
    assert main(("sample", *args, "--count", "3")) == 0
    capsys.readouterr()
    monkeypatch.setattr("ldp.cli._MAX_SAMPLED_EPISODES", 2)
    assert main(("verify", *args)) == 1
    failure = capsys.readouterr()
    assert "exceeds 2 episodes" in failure.err
    assert not failure.out
