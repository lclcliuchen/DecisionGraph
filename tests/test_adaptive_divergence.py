from fractions import Fraction
from pathlib import Path

import pytest

from decisiongraph.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from decisiongraph.adaptive_divergence import adaptive_action_divergence, main
from decisiongraph.adaptive_rollouts import AdaptiveRolloutPolicy
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import decode, document_hash, encode
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.records import write_document
from decisiongraph.values import FormatError

_RARE_STOP = ((1, (("rare", ("stop",)),)),)


def _environment_document(discount=0.0):
    def branch(weight, destination):
        return {"reward": 1, "next": destination, "weight": weight}

    def choice(*outcomes):
        return {
            "advance": {"outcomes": list(outcomes)},
            "stop": {"reward": -1, "next": None},
        }

    return {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "source",
        "horizon": 4,
        "discount": discount,
        "states": {
            "source": {
                "inputs": {},
                "actions": choice(
                    branch(6, "stable"),
                    branch(1, "stable"),
                    branch(1, "rare"),
                    branch(8, None),
                ),
            },
            "stable": {
                "inputs": {},
                "actions": choice(branch(1, "stable"), branch(1, None)),
            },
            "rare": {"inputs": {}, "actions": choice(branch(1, "stable"))},
        },
    }


def _environment(discount=0.0):
    return PolicyEnvironment.from_dict(_environment_document(discount))


def _policy(environment, *, depth=3, schedule=()):
    settings = AdaptivePolicySettings(depth, 16, 64, available_actions_by_step=schedule)
    return AdaptiveRolloutPolicy(
        environment, settings, solve_adaptive_policy(environment, settings).to_dict()
    )


@pytest.fixture
def plans():
    environment = _environment()
    baseline = _policy(environment)
    candidate = _policy(environment, schedule=_RARE_STOP)
    return baseline, candidate


@pytest.fixture
def plan_files(plans, tmp_path):
    baseline, candidate = plans
    environment = tmp_path / "environment.json"
    write_document(environment, _environment_document())
    files = [environment]
    for name, policy, schedule in (
        ("baseline", baseline, ()),
        ("candidate", candidate, _RARE_STOP),
    ):
        settings = tmp_path / f"{name}-settings.json"
        plan = tmp_path / f"{name}-plan.json"
        write_document(
            settings,
            AdaptivePolicySettings(
                3, 16, 64, available_actions_by_step=schedule
            ).to_dict(),
        )
        write_document(plan, policy.plan.to_dict())
        files.extend((settings, plan))
    return tuple(map(str, files))


def test_adaptive_divergence_finds_a_rare_change_without_a_sampled_witness(plans):
    baseline, candidate = plans
    for seed in (0, 3, 4, 5):
        first = baseline.sample("trial", seed=seed)
        second = candidate.sample("trial", seed=seed)
        assert first.steps == second.steps

    result = adaptive_action_divergence(baseline, candidate)
    assert result["baseline_policy_sha256"] == baseline.fingerprint
    assert result["candidate_policy_sha256"] == candidate.fingerprint
    assert result["environment_sha256"] == baseline.environment.fingerprint
    assert result["horizon"] == 3
    assert result["state_steps"] == 4
    assert result["transition_terms"] == 8
    assert result["first_differences"] == [
        {
            "state": "rare",
            "step": 1,
            "baseline_action": "advance",
            "candidate_action": "stop",
            "probability": "1/16",
        }
    ]

    # Independently enumerate the complete common prefixes, keeping both hidden
    # arrivals at the stable state and counting terminal outcomes at the last step.
    stable_prefixes = [
        (weight * probability, ending)
        for weight in (Fraction(6, 16), Fraction(1, 16))
        for probability, ending in (
            (Fraction(1, 2), "terminal"),
            (Fraction(1, 4), "terminal"),
            (Fraction(1, 4), "horizon_cutoff"),
        )
    ]
    prefixes = [
        (Fraction(8, 16), "terminal"),
        (Fraction(1, 16), "divergence"),
        *stable_prefixes,
    ]
    fields = {
        "terminal": "equal_action_terminal_probability",
        "horizon_cutoff": "equal_action_horizon_cutoff_probability",
        "divergence": "divergence_probability",
    }
    for ending, field in fields.items():
        assert Fraction(result[field]) == sum(
            mass for mass, end in prefixes if end == ending
        )
    assert sum(Fraction(result[field]) for field in fields.values()) == 1

    reversed_order = adaptive_action_divergence(candidate, baseline)
    assert reversed_order["divergence_probability"] == result["divergence_probability"]
    assert reversed_order["first_differences"][0]["baseline_action"] == "stop"


def test_adaptive_divergence_handles_equal_and_immediately_different_plans(plans):
    baseline, _ = plans
    equal = adaptive_action_divergence(baseline, baseline)
    assert equal["divergence_probability"] == "0"
    assert equal["first_differences"] == []
    assert equal["equal_action_terminal_probability"] == "55/64"
    assert equal["equal_action_horizon_cutoff_probability"] == "9/64"
    assert equal["transition_terms"] == 9

    immediate = _policy(baseline.environment, schedule=((0, (("source", ("stop",)),)),))
    changed = adaptive_action_divergence(
        baseline, immediate, max_state_steps=1, max_transition_terms=1
    )
    assert changed["divergence_probability"] == "1"
    assert changed["first_differences"][0]["step"] == 0
    assert changed["state_steps"] == 1
    assert changed["transition_terms"] == 0
    assert changed["equal_action_terminal_probability"] == "0"
    assert changed["equal_action_horizon_cutoff_probability"] == "0"


def test_adaptive_divergence_checks_environment_horizon_and_work_limits(plans):
    baseline, candidate = plans
    with pytest.raises(ReplayMismatch, match="different effective horizons"):
        adaptive_action_divergence(baseline, _policy(baseline.environment, depth=2))
    with pytest.raises(ReplayMismatch, match="different environment fingerprints"):
        adaptive_action_divergence(baseline, _policy(_environment(discount=1.0)))
    assert (
        adaptive_action_divergence(
            baseline, candidate, max_state_steps=4, max_transition_terms=8
        )["divergence_probability"]
        == "1/16"
    )
    with pytest.raises(FormatError, match="exceeds the state step limit"):
        adaptive_action_divergence(baseline, candidate, max_state_steps=3)
    with pytest.raises(FormatError, match="exceeds the transition term limit"):
        adaptive_action_divergence(baseline, candidate, max_transition_terms=7)


def test_adaptive_divergence_bounds_exact_mass_and_report_rows(plans, monkeypatch):
    baseline, candidate = plans
    with monkeypatch.context() as patch:
        patch.setattr("decisiongraph.adaptive_divergence._MAX_MASS_BITS", 4)
        with pytest.raises(FormatError, match="4-bit mass limit"):
            adaptive_action_divergence(baseline, candidate)
    monkeypatch.setattr("decisiongraph.adaptive_divergence._MAX_ROW_BYTES", 1)
    with pytest.raises(FormatError, match="divergence rows exceed 1 bytes"):
        adaptive_action_divergence(baseline, candidate)


def test_adaptive_divergence_command_replays_a_sealed_unsampled_change(
    plans, plan_files, tmp_path, capsys
):
    receipt = tmp_path / "divergence.json"
    expected = adaptive_action_divergence(*plans)
    assert expected["divergence_probability"] == "1/16"
    assert main((*plan_files, "--report", str(receipt))) == 0
    stdout = capsys.readouterr().out
    assert stdout == encode(expected) + "\n"
    payload = decode(receipt.read_bytes())
    assert payload.pop("sha256") == document_hash(payload)
    assert payload == expected

    assert main((*plan_files, "--verify-report", str(receipt))) == 0
    assert capsys.readouterr().out == stdout
    payload["divergence_probability"] = "0"
    write_document(receipt, {**payload, "sha256": document_hash(payload)})
    forged = receipt.read_bytes()
    assert main((*plan_files, "--verify-report", str(receipt))) == 1
    rejected = capsys.readouterr()
    assert "adaptive divergence report differs from verified plans" in rejected.err
    assert not rejected.out
    assert receipt.read_bytes() == forged


def test_adaptive_divergence_refuses_aliased_output_and_preserves_receipt(
    plan_files, tmp_path, capsys
):
    inputs = {path: Path(path).read_bytes() for path in plan_files}
    alias = tmp_path / "alias.json"
    alias.hardlink_to(Path(plan_files[-1]))
    for output in (*plan_files, str(alias)):
        assert main((*plan_files, "--report", output)) == 1
        rejected = capsys.readouterr()
        assert "output would overwrite input" in rejected.err
        assert not rejected.out
    assert inputs == {path: Path(path).read_bytes() for path in plan_files}
    assert alias.read_bytes() == inputs[plan_files[-1]]

    receipt = tmp_path / "existing.json"
    receipt.write_bytes(b"saved result\n")
    candidate = Path(plan_files[-1])
    plan = decode(candidate.read_bytes())
    plan["sha256"] = "0" * 64
    write_document(candidate, plan)
    assert main((*plan_files, "--report", str(receipt))) == 1
    rejected = capsys.readouterr()
    assert "adaptive policy seal differs" in rejected.err
    assert not rejected.out
    assert receipt.read_bytes() == b"saved result\n"
