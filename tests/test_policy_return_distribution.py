from collections import defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path

import pytest

from decisiongraph.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from decisiongraph.adaptive_rollouts import AdaptiveRolloutPolicy
from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import decode
from decisiongraph.policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_moments import policy_return_moments
from decisiongraph.policy_return_distribution import main, policy_return_distribution
from decisiongraph.records import write_document
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_GRAPH = _EXAMPLES / "service.policy.graph.json"
_ENVIRONMENT = _EXAMPLES / "service.policy.environment.json"


def _loop(steps, *, discount=1, rewards=(-1, 1)):
    environment = PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "cycle",
        "discount": discount,
        "horizon": steps,
        "states": {
            "cycle": {
                "inputs": {},
                "actions": {
                    "act": {
                        "outcomes": [
                            {"reward": reward, "next": "cycle", "weight": 1}
                            for reward in rewards
                        ],
                    },
                },
            },
        },
    })
    return PolicyDistribution("frozen", environment, {"cycle": {"act": 1.0}})


def _atoms(report):
    return {atom.value: atom.probability for atom in report.atoms}


def test_distribution_matches_four_service_trajectories_and_bellman_moments():
    graph = DecisionGraph.load(_EXAMPLES / "service.policy.graph.json")
    environment = PolicyEnvironment.from_dict(
        decode((_EXAMPLES / "service.policy.environment.json").read_bytes())
    )
    policy = CategoricalPolicy(graph, environment)
    discount = Fraction(environment.discount)
    paths = [-1 - 2 * discount, -1 + 3 * discount, discount, -discount]
    report = policy_return_distribution(policy, max_atoms=4, max_expansions=6)
    assert list(_atoms(report)) == sorted(paths)
    assert _atoms(report) == dict.fromkeys(paths, Fraction(1, 4))
    assert report.peak_atoms == 4
    assert report.outcome_expansions == 6
    mean = sum(paths) / 4
    variance = sum((path - mean) ** 2 for path in paths) / 4
    moments = policy_return_moments(policy)
    assert moments.expected_return == float(mean)
    assert moments.variance == float(variance)
    document = report.to_dict()
    assert document["schema"] == "decisiongraph.policy-return-distribution.v2"
    assert document["policy_sha256"] == graph.fingerprint
    assert document["environment_sha256"] == environment.fingerprint
    assert document["atoms"] == [
        {"return": str(value), "probability": "1/4"} for value in sorted(paths)
    ]


def test_equal_partial_returns_merge_for_long_alternating_branches():
    steps = 12
    report = policy_return_distribution(_loop(steps))
    assert sum(atom.probability for atom in report.atoms) == 1
    assert _atoms(report) == {
        Fraction(2 * successes - steps): Fraction(comb(steps, successes), 2**steps)
        for successes in range(steps + 1)
    }
    assert report.peak_atoms == steps + 1
    assert report.outcome_expansions == steps * (steps + 1)


def test_hidden_terminal_and_horizon_outcomes_coalesce():
    environment = PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "state",
        "discount": 0.5,
        "horizon": 2,
        "states": {
            "state": {
                "inputs": {},
                "actions": {
                    "act": {
                        "outcomes": [
                            {"reward": 3, "next": None, "weight": 1},
                            {"reward": 2, "next": "state", "weight": 3},
                        ],
                    },
                },
            },
        },
    })
    policy = PolicyDistribution("frozen", environment, {"state": {"act": 1.0}})
    report = policy_return_distribution(policy, max_atoms=2, max_expansions=4)
    assert _atoms(report) == {
        Fraction(3): Fraction(13, 16),
        Fraction(7, 2): Fraction(3, 16),
    }
    assert report.peak_atoms == 2
    assert report.outcome_expansions == 4


def test_discounted_loop_matches_independent_ordered_bit_enumeration():
    steps = 7
    discount = Fraction(1, 2)
    report = policy_return_distribution(_loop(steps, discount=float(discount)))
    observed = defaultdict(Fraction)
    for trajectory in range(2**steps):
        value = sum(
            (1 if trajectory & (1 << step) else -1) * discount**step
            for step in range(steps)
        )
        observed[value] += Fraction(1, 2**steps)
    assert observed == _atoms(report)
    assert len(report.atoms) == 2**steps


def test_adaptive_plan_pmf_follows_sealed_step_values_and_weighted_outcomes():
    environment = PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "loop",
        "discount": 1,
        "horizon": 4,
        "states": {
            "loop": {
                "inputs": {},
                "actions": {
                    "gain": {
                        "outcomes": [
                            {"reward": 1, "next": "loop", "weight": 3},
                            {"reward": 0, "next": None, "weight": 1},
                        ],
                    },
                    "stop": {"reward": 1.5, "next": None},
                },
            },
        },
    })
    settings = AdaptivePolicySettings(2, 8, 32)
    plan = solve_adaptive_policy(environment, settings)
    policy = AdaptiveRolloutPolicy(environment, settings, plan.to_dict())
    report = policy_return_distribution(policy, max_atoms=2, max_expansions=3)
    exact = {Fraction(0): Fraction(1, 4), Fraction(1) + Fraction(3, 2): Fraction(3, 4)}
    assert _atoms(report) == exact
    assert report.horizon == 2
    assert report.policy_fingerprint == plan.fingerprint
    assert report.environment_fingerprint == environment.fingerprint
    assert report.outcome_expansions == 3
    assert sum(value * probability for value, probability in exact.items()) == Fraction(
        15, 8
    )
    assert plan.summary()["expected_return"] == 1.875
    assert report.lower_tail(Fraction(1, 2)).mean == Fraction(5, 4)
    with pytest.raises(FormatError, match="exceeds the expansion limit"):
        policy_return_distribution(policy, max_expansions=2)


def test_adaptive_plan_pmf_keeps_reward_at_nonterminal_horizon_cutoff():
    environment = _loop(4, discount=0.5).environment
    settings = AdaptivePolicySettings(1, 8, 32)
    plan = solve_adaptive_policy(environment, settings)
    report = policy_return_distribution(
        AdaptiveRolloutPolicy(environment, settings, plan.to_dict())
    )
    assert report.horizon == 1
    assert plan.summary()["truncation_probability"] == 1
    assert report.outcome_expansions == 2
    assert _atoms(report) == {Fraction(-1): Fraction(1, 2), Fraction(1): Fraction(1, 2)}


def test_zero_discount_and_zero_probability_reduce_work():
    report = policy_return_distribution(_loop(20, discount=0), max_expansions=2)
    assert report.horizon == 20
    assert report.outcome_expansions == 2
    assert _atoms(report) == {Fraction(-1): Fraction(1, 2), Fraction(1): Fraction(1, 2)}

    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "load", "op": "input", "name": "load", "type": "number"},
            {"id": "hidden", "op": "literal", "value": -1000},
            {"id": "available", "op": "literal", "value": 0},
        ],
        "outputs": {"allocate": "hidden", "defer": "available"},
    })
    environment = PolicyEnvironment.from_dict(
        decode((_EXAMPLES / "service.policy.environment.json").read_bytes())
    )
    zero_weight = policy_return_distribution(CategoricalPolicy(graph, environment))
    assert _atoms(zero_weight) == {-Fraction(environment.discount): Fraction(1)}
    assert zero_weight.outcome_expansions == 2


def test_distribution_exactly_retains_binary64_subnormal_model_probability():
    tiny = float.fromhex("0x0.0000000000001p-1022")
    environment = PolicyEnvironment.from_dict(
        decode((_EXAMPLES / "service.policy.environment.json").read_bytes())
    )
    policy = PolicyDistribution(
        "frozen",
        environment,
        {
            "request": {"allocate": tiny, "defer": 1.0},
            "served": {"allocate": tiny, "defer": 1.0},
            "waiting": {"allocate": 0.0, "defer": 1.0},
        },
    )
    report = policy_return_distribution(policy)
    probability = Fraction(tiny) / (1 + Fraction(tiny))
    assert _atoms(report)[-1 - 2 * Fraction(environment.discount)] == probability**2
    assert sum(atom.probability for atom in report.atoms) == 1


def test_distribution_refuses_excess_atoms_expansions_and_rational_precision():
    with pytest.raises(FormatError, match="exceeds the atom limit"):
        policy_return_distribution(_loop(6, discount=0.5), max_atoms=31)
    with pytest.raises(FormatError, match="exceeds the expansion limit"):
        policy_return_distribution(_loop(4), max_expansions=19)
    tiny = float.fromhex("0x0.0000000000001p-1022")
    with pytest.raises(FormatError, match="exceeds the 4,096-bit rational limit"):
        policy_return_distribution(_loop(5, discount=tiny, rewards=(1,)))


@pytest.mark.parametrize(
    "limits",
    [{"max_atoms": 0}, {"max_atoms": True}, {"max_expansions": 262_145}],
)
def test_distribution_validates_requested_limits(limits):
    with pytest.raises(FormatError, match="limit must be an integer between"):
        policy_return_distribution(_loop(2), **limits)


def test_lower_tail_uses_fraction_of_boundary_atom():
    report = policy_return_distribution(_loop(4))
    outcomes = sorted(
        sum(1 if tosses & (1 << toss) else -1 for toss in range(4))
        for tosses in range(16)
    )
    before = report.to_dict()
    for count in (1, 4, 5, 8, 16):
        tail = report.lower_tail(Fraction(count, len(outcomes)))
        assert tail.quantile == outcomes[count - 1]
        assert tail.mean == Fraction(sum(outcomes[:count]), count)
    assert report.probability_at_or_below(-2) == Fraction(
        sum(value <= -2 for value in outcomes), len(outcomes)
    )
    assert report.probability_at_or_below(-5) == 0
    assert report.probability_at_or_below(4) == 1
    assert report.lower_tail(Fraction(1, 4)).to_dict() == {
        "mass": "1/4",
        "quantile": "-2",
        "mean": "-5/2",
    }
    assert report.to_dict() == before


@pytest.mark.parametrize("bad_mass", [0, -1, 1.01, True, float("nan"), float("inf")])
def test_lower_tail_refuses_invalid_mass(bad_mass):
    report = policy_return_distribution(_loop(1))
    with pytest.raises(FormatError, match="lower-tail mass"):
        report.lower_tail(bad_mass)


def test_risk_cli_preserves_the_distribution_and_reports_exact_queries(capsys):
    inputs = [str(_GRAPH), str(_ENVIRONMENT)]
    assert main(inputs) == 0
    original = decode(capsys.readouterr().out.encode())
    assert main([*inputs, "--at-or-below", "0", "--lower-tail", ".5"]) == 0
    audited = decode(capsys.readouterr().out.encode())
    discount = Fraction(0.8)
    assert audited.pop("probability_at_or_below") == {
        "threshold": "0",
        "probability": "1/2",
    }
    assert audited.pop("lower_tail") == {
        "mass": "1/2",
        "quantile": str(-discount),
        "mean": str((-1 - 3 * discount) / 2),
    }
    assert audited == original

    assert main([*inputs, "--lower-tail", "0"]) == 1
    failure = capsys.readouterr()
    assert not failure.out
    assert "mass must be greater than zero" in failure.err


@pytest.mark.parametrize("invalid", ["1/0", "1e200000", "4" * 2501])
def test_risk_cli_refuses_invalid_rational_before_loading_files(capsys, invalid):
    with pytest.raises(SystemExit) as refusal:
        main(["graph", "environment", "--at-or-below", invalid])
    assert refusal.value.code == 2
    result = capsys.readouterr()
    assert not result.out
    assert "--at-or-below" in result.err


def test_risk_cli_binds_neural_action_masks_before_enumerating(tmp_path, capsys):
    pytest.importorskip("torch")
    from decisiongraph.neural import NeuralRolloutDomain, PolicyTrainer, TrainerSpec

    environment = decode(_ENVIRONMENT.read_bytes())
    domain_source = {
        "environment": environment,
        "available_actions": {"request": ["defer"], "waiting": ["allocate"]},
    }
    domain = NeuralRolloutDomain.from_dict(domain_source)
    spec = TrainerSpec.from_dict(
        decode((_EXAMPLES / "service.neural.trainer.json").read_bytes())
    )
    checkpoint = PolicyTrainer(spec, (domain.environment,)).checkpoint()
    checkpoint_path, domain_path = tmp_path / "model.json", tmp_path / "domain.json"
    checkpoint.save(checkpoint_path)
    write_document(domain_path, domain_source)
    assert (
        main([
            str(checkpoint_path),
            str(domain_path),
            "--neural-domain",
            "--lower-tail",
            "1/17",
        ])
        == 0
    )
    report = decode(capsys.readouterr().out.encode())
    expected = str(Fraction(domain.environment.discount))
    assert report["policy_sha256"] == domain.bind(checkpoint.actor()).fingerprint
    assert report["outcome_expansions"] == 2
    assert report["atoms"] == [{"return": expected, "probability": "1"}]
    assert report["lower_tail"] == {
        "mass": "1/17",
        "quantile": expected,
        "mean": expected,
    }


def test_risk_cli_computes_sealed_adaptive_plan_distribution(tmp_path, capsys):
    environment_path = _EXAMPLES / "service.neural.uncertain.json"
    settings_path = _EXAMPLES / "service.policy.adaptive.json"
    environment = PolicyEnvironment.from_dict(decode(environment_path.read_bytes()))
    settings = AdaptivePolicySettings.from_dict(decode(settings_path.read_bytes()))
    raw = solve_adaptive_policy(environment, settings).to_dict()
    report = tmp_path / "plan.json"
    write_document(report, raw)
    policy = AdaptiveRolloutPolicy(environment, settings, raw)
    expected = policy_return_distribution(policy).to_dict()
    argv = [
        str(report),
        str(environment_path),
        "--adaptive-settings",
        str(settings_path),
    ]
    assert main(argv) == 0
    assert decode(capsys.readouterr().out.encode()) == expected
    raw["sha256"] = "0" * 64
    write_document(report, raw)
    assert main(argv) == 1
    failure = capsys.readouterr()
    assert "adaptive policy seal differs" in failure.err
    assert not failure.out


def test_risk_cli_rejects_conflicting_adaptive_and_neural_flags_before_loading(capsys):
    with pytest.raises(SystemExit) as error:
        main([
            "missing-plan",
            "missing-environment",
            "--adaptive-settings",
            "missing-settings",
            "--neural",
        ])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
