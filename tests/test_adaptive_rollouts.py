from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from decisiongraph.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from decisiongraph.adaptive_rollouts import AdaptiveRolloutPolicy, compare_adaptive_rollouts, main
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import decode, document_hash, encode
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.policy_records import MAX_POLICY_SEED, PolicyEpisode
from decisiongraph.records import write_document, write_traces
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _environment(actions, *, discount=1.0):
    return PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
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
    last = policy.explain(trace, step=1)["steps"][0]
    assert last["ending"] == "horizon"
    assert last["outcome_continuation_return"] == "0"
    assert last["outcome_expected_return"] == "2"
    assert last["outcome_deviation"] == "1"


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


def test_adaptive_explanation_distinguishes_action_values_from_observed_outcomes(
    adaptive,
):
    policy = AdaptiveRolloutPolicy(*adaptive)
    early = policy.explain(policy.sample("early", seed=0))
    terminal = early["steps"][0]
    assert early["termination"] == "terminal"
    assert terminal["ending"] == "terminal"
    assert terminal["outcome_continuation_return"] == "0"
    assert terminal["chosen_expected_return"] == "1.875"
    assert terminal["outcome_expected_return"] == "0"
    assert terminal["outcome_deviation"] == "-1.875"
    assert {
        item["action"]: item["value_gap_from_chosen"] for item in terminal["actions"]
    } == {
        "gain": "0",
        "stop": "0.375",
    }

    trace = policy.sample("continued", seed=3)
    through = policy.explain(trace)["steps"][0]
    assert through["ending"] is None
    assert through["outcome_continuation_return"] == "1.5"
    assert through["outcome_expected_return"] == "2.5"
    assert through["outcome_deviation"] == "0.625"
    last = policy.explain(trace, step=1)["steps"][0]
    assert last["observed"]["action"] == "stop"
    assert last["outcome_deviation"] == "0"
    with pytest.raises(FormatError, match="adaptive trace step must be an integer"):
        policy.explain(trace, step=2)
    changed = replace(trace, steps=(replace(trace.steps[0], reward=9), trace.steps[1]))
    with pytest.raises(ReplayMismatch, match="step 1 differs"):
        policy.explain(changed, step=1)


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
    monkeypatch.setattr("decisiongraph.cli._MAX_SAMPLED_EPISODES", 2)
    assert main(("verify", *args)) == 1
    failure = capsys.readouterr()
    assert "exceeds 2 episodes" in failure.err
    assert not failure.out


def test_adaptive_comparison_pairs_seeds_and_checks_both_raw_sources(
    adaptive, tmp_path
):
    environment, settings, saved = adaptive
    baseline = AdaptiveRolloutPolicy(environment, settings, saved)
    restricted = replace(settings, available_actions=(("loop", ("stop",)),))
    plan = solve_adaptive_policy(environment, restricted)
    candidate = AdaptiveRolloutPolicy(environment, restricted, plan.to_dict())
    before, after = tmp_path / "baseline.jsonl", tmp_path / "candidate.jsonl"
    write_traces(
        before,
        (
            baseline.sample(f"before-{index}", seed=seed)
            for index, seed in enumerate((0, 3, 7, 3))
        ),
    )
    write_traces(
        after,
        (
            candidate.sample(f"after-{index}", seed=seed)
            for index, seed in enumerate((3, 0, 11, 0))
        ),
    )
    left, right = (
        sha256(before.read_bytes()).hexdigest(),
        sha256(after.read_bytes()).hexdigest(),
    )
    report = compare_adaptive_rollouts(
        baseline,
        candidate,
        before,
        after,
        expected_source_sha256=left,
        expected_candidate_source_sha256=right,
    )
    assert report["schema"] == "decisiongraph.adaptive-policy-trace-comparison.v2"
    assert report["horizon"] == 2
    assert report["paired_episodes"] == 2
    assert [item["seed"] for item in report["pairs"]] == [0, 3]
    assert [item["return_change"] for item in report["pairs"]] == [1.5, -1.0]
    assert report["mean_return_change"] == 0.25
    assert report["standard_error"] == pytest.approx(1.25)
    assert report["baseline_only"] == [{"seed": 7, "id": "before-2"}]
    assert report["candidate_only"] == [{"seed": 11, "id": "after-2"}]
    assert report["baseline"]["repeated_seeds"] == [
        {
            "seed": 3,
            "included_id": "before-1",
            "excluded_ids": ["before-3"],
        }
    ]
    assert report["candidate"]["repeated_seeds"] == [
        {
            "seed": 0,
            "included_id": "after-1",
            "excluded_ids": ["after-3"],
        }
    ]
    assert report["baseline"]["settings_sha256"] == settings.fingerprint
    assert report["candidate"]["settings_sha256"] == restricted.fingerprint
    assert report["baseline"]["source_trace_sha256"] == left
    assert report["candidate"]["source_trace_sha256"] == right

    after.write_bytes(after.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(
        ReplayMismatch, match=r"candidate\.jsonl: policy trace source SHA-256 differs"
    ):
        compare_adaptive_rollouts(
            baseline,
            candidate,
            before,
            after,
            expected_source_sha256=left,
            expected_candidate_source_sha256=right,
        )


def test_adaptive_comparison_rejects_incompatible_inputs_before_opening_logs(
    adaptive, tmp_path
):
    environment, settings, saved = adaptive
    baseline = AdaptiveRolloutPolicy(environment, settings, saved)
    short = replace(settings, max_depth=1)
    short_plan = solve_adaptive_policy(environment, short)
    candidate = AdaptiveRolloutPolicy(environment, short, short_plan.to_dict())
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(ReplayMismatch, match="different effective horizons"):
        compare_adaptive_rollouts(baseline, candidate, missing, missing)

    other = _environment({"stop": {"reward": 1, "next": None}})
    other_plan = solve_adaptive_policy(other, settings)
    candidate = AdaptiveRolloutPolicy(other, settings, other_plan.to_dict())
    with pytest.raises(ReplayMismatch, match="different environment fingerprints"):
        compare_adaptive_rollouts(baseline, candidate, missing, missing)


@pytest.fixture
def paired_files(adaptive_files, tmp_path, capsys):
    _, _, args = adaptive_files
    assert main(("sample", *args, "--count", "8")) == 0
    capsys.readouterr()
    environment = PolicyEnvironment.from_dict(decode(Path(args[0]).read_bytes()))
    baseline = AdaptivePolicySettings.from_dict(decode(Path(args[1]).read_bytes()))
    restricted = replace(
        baseline, available_actions=((environment.initial, ("defer",)),)
    )
    candidate_plan = solve_adaptive_policy(environment, restricted)
    candidate_settings = tmp_path / "candidate-settings.json"
    candidate_report = tmp_path / "candidate-plan.json"
    candidate_trace = tmp_path / "candidate.jsonl"
    write_document(candidate_settings, restricted.to_dict())
    write_document(candidate_report, candidate_plan.to_dict())
    candidate_args = (
        args[0],
        *map(str, (candidate_settings, candidate_report, candidate_trace)),
    )
    assert main(("sample", *candidate_args, "--count", "8")) == 0
    capsys.readouterr()
    return (*args, *candidate_args[1:]), candidate_plan.fingerprint


def test_adaptive_compare_command_replays_two_sealed_service_plans(
    paired_files, capsys
):
    args, candidate_fingerprint = paired_files
    assert (
        main((
            "compare",
            *args,
            "--expected-source-sha256",
            sha256(Path(args[3]).read_bytes()).hexdigest(),
            "--expected-candidate-source-sha256",
            sha256(Path(args[6]).read_bytes()).hexdigest(),
        ))
        == 0
    )
    report = decode(capsys.readouterr().out.encode())
    assert report["paired_episodes"] == 8
    assert report["candidate"]["graph_sha256"] == candidate_fingerprint


def test_saved_adaptive_comparison_requires_exact_sources(
    paired_files, tmp_path, capsys
):
    args, _ = paired_files
    assert main(("compare", *args)) == 0
    ordinary = capsys.readouterr().out

    report_path = tmp_path / "comparison.json"
    save = ("compare", *args, "--report", str(report_path))
    replay = ("verify-comparison", *args, "--report", str(report_path))
    assert main(save) == 0
    assert capsys.readouterr().out == ordinary
    saved = report_path.read_bytes()
    document = decode(saved)
    seal = document.pop("sha256")
    assert document["comparison"] == decode(ordinary.encode())
    assert seal == document_hash(document)

    assert main(replay) == 0
    assert capsys.readouterr().out == ordinary
    candidate_trace = Path(args[6])
    raw = candidate_trace.read_bytes()
    candidate_trace.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert main(replay) == 1
    rejected = capsys.readouterr()
    assert "source SHA-256 differs" in rejected.err
    assert not rejected.out
    assert report_path.read_bytes() == saved


def test_adaptive_comparison_replay_rejects_resealed_metrics(
    paired_files, tmp_path, capsys
):
    args, _ = paired_files
    path = tmp_path / "comparison.json"
    output = ("--report", str(path))
    assert main(("compare", *args, *output)) == 0
    capsys.readouterr()
    document = decode(path.read_bytes())
    assert document["comparison"]["paired_episodes"] == 8
    document["comparison"]["paired_episodes"] = 8.0
    write_document(path, document)

    assert main(("verify-comparison", *args, *output)) == 1
    rejected = capsys.readouterr()
    assert "comparison seal differs" in rejected.err
    assert not rejected.out

    del document["sha256"]
    write_document(path, {**document, "sha256": document_hash(document)})
    forged = path.read_bytes()
    assert main(("verify-comparison", *args, *output)) == 1
    rejected = capsys.readouterr()
    assert "comparison differs from verified inputs" in rejected.err
    assert not rejected.out
    assert path.read_bytes() == forged


def test_saved_adaptive_comparison_protects_every_input(paired_files, capsys):
    args, _ = paired_files
    inputs = {path: Path(path).read_bytes() for path in args}
    for path in args:
        assert main(("compare", *args, "--report", path)) == 1
        rejected = capsys.readouterr()
        assert "output would overwrite input" in rejected.err
        assert not rejected.out
    assert {path: Path(path).read_bytes() for path in args} == inputs


@pytest.mark.parametrize("source_index", [3, 6])
def test_streamed_adaptive_comparison_replays_ignored_repeated_seeds(
    paired_files, tmp_path, capsys, source_index
):
    args, _ = paired_files
    trace = Path(args[source_index])
    raw = trace.read_bytes()
    repeated = decode(raw.splitlines()[0])
    repeated["id"] = "repeated-first-seed"
    trace.write_bytes(raw + (encode(repeated) + "\n").encode("ascii"))
    path = tmp_path / "paired.json"
    command = ("compare", *args, "--report", str(path))
    assert main(command) == 0
    report = decode(capsys.readouterr().out.encode())
    side = "baseline" if source_index == 3 else "candidate"
    assert report["paired_episodes"] == 8
    assert report[side]["verified_episodes"] == 9
    assert report[side]["repeated_seeds"] == [
        {"seed": 0, "included_id": "episode-1", "excluded_ids": ["repeated-first-seed"]}
    ]
    saved = path.read_bytes()

    repeated["discounted_return"] += 1
    trace.write_bytes(raw + (encode(repeated) + "\n").encode("ascii"))
    assert main(command) == 1
    refused = capsys.readouterr()
    assert "policy trace line 9" in refused.err
    assert "different discounted return" in refused.err
    assert not refused.out
    assert path.read_bytes() == saved


def test_adaptive_explain_command_verifies_full_source_before_selecting(
    adaptive_files, capsys
):
    _, trace, args = adaptive_files
    assert main(("sample", *args, "--count", "3")) == 0
    capsys.readouterr()
    raw = trace.read_bytes()
    digest = sha256(raw).hexdigest()
    arguments = (
        "explain",
        *args,
        "--episode",
        "episode-1",
        "--step",
        "0",
        "--expected-source-sha256",
        digest,
    )
    assert main(arguments) == 0
    response = decode(capsys.readouterr().out.encode())
    assert response["episode_id"] == "episode-1"
    assert response["schema"] == "decisiongraph.adaptive-policy-episode-explanation.v2"
    assert response["source_trace_sha256"] == digest
    assert [step["step"] for step in response["steps"]] == [0]

    *first, last = raw.splitlines(keepends=True)
    corrupt = decode(last)
    corrupt["discounted_return"] += 1
    trace.write_bytes(b"".join(first) + (encode(corrupt) + "\n").encode("ascii"))
    assert main(arguments) == 1
    rejected = capsys.readouterr()
    assert "episode-3" in rejected.err
    assert "different discounted return" in rejected.err
    assert not rejected.out


def test_adaptive_explain_rejects_a_replaced_source_after_finding_the_match(
    adaptive_files, monkeypatch, capsys
):
    _, trace, args = adaptive_files
    assert main(("sample", *args, "--count", "3")) == 0
    capsys.readouterr()
    raw = trace.read_bytes()
    original = AdaptiveRolloutPolicy.verify
    observed = []

    def verify(policy, episode):
        original(policy, episode)
        observed.append(episode.id)
        if episode.id == "episode-3":
            replacement = trace.with_suffix(".replacement")
            replacement.write_bytes(raw)
            replacement.replace(trace)

    monkeypatch.setattr(AdaptiveRolloutPolicy, "verify", verify)
    assert main(("explain", *args, "--episode", "episode-1")) == 1
    rejected = capsys.readouterr()
    assert "policy trace source changed during replay" in rejected.err
    assert not rejected.out
    assert observed == ["episode-1", "episode-2", "episode-3"]
