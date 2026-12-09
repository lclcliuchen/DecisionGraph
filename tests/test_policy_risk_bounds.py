from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from decisiongraph import policy_risk_bounds
from decisiongraph.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from decisiongraph.adaptive_rollouts import AdaptiveRolloutPolicy
from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import decode, encode
from decisiongraph.policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_return_distribution import policy_return_distribution
from decisiongraph.policy_risk_bounds import bound_return_cdf, bound_return_cdf_many, main
from decisiongraph.records import write_document
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _cycle(steps, *, discount=0.5, options=None):
    if options is None:
        options = ((-1, "cycle", 1), (1, "cycle", 1))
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
                            {"reward": reward, "next": target, "weight": weight}
                            for reward, target, weight in options
                        ],
                    },
                },
            },
        },
    })
    return PolicyDistribution("frozen", environment, {"cycle": {"act": 1.0}})


def _enumerated_cdf(steps, discount, threshold):
    matches = 0
    for path in product((-1, 1), repeat=steps):
        value = sum(reward * discount**step for step, reward in enumerate(path))
        matches += value <= threshold
    return Fraction(matches, 2**steps)


def test_directed_bounds_converge_on_nested_grids_against_fraction_oracle():
    steps = 6
    threshold = Fraction(1, 4)
    policy = _cycle(steps)
    oracle = _enumerated_cdf(steps, Fraction(1, 2), threshold)
    grids = [Fraction(1), Fraction(1, 4), Fraction(1, 32)]
    coarse, medium, fine = [
        bound_return_cdf(policy, threshold, grid_step=width) for width in grids
    ]
    for report in (coarse, medium, fine):
        assert report.lower_probability <= oracle <= report.upper_probability
        assert (
            report.lower_probability + report.unresolved_probability
            == report.upper_probability
        )
        assert report.upper_probability + report.known_above_probability == 1
    assert (
        coarse.lower_probability <= medium.lower_probability <= fine.lower_probability
    )
    assert (
        coarse.upper_probability >= medium.upper_probability >= fine.upper_probability
    )
    assert coarse.unresolved_probability > fine.unresolved_probability
    assert fine.lower_probability == fine.upper_probability == oracle
    assert fine.to_dict()["threshold"] == "1/4"


def test_grid_bounds_handle_negative_rewards_and_inclusive_cutoff():
    policy = _cycle(1, options=((-0.75, None, 1), (-0.25, None, 1), (0.25, None, 1)))
    report = bound_return_cdf(policy, Fraction(-1, 2), grid_step=Fraction(1, 2))
    assert report.lower_probability == Fraction(1, 3)
    assert report.upper_probability == Fraction(2, 3)
    assert report.known_above_probability == Fraction(1, 3)
    assert report.unresolved_probability == Fraction(1, 3)

    exact = bound_return_cdf(policy, Fraction(-1, 4), grid_step=Fraction(1, 4))
    assert exact.lower_probability == exact.upper_probability == Fraction(2, 3)
    assert exact.unresolved_probability == 0


def test_grid_bounds_keep_terminal_reward_and_last_horizon_outcome():
    policy = _cycle(3, options=((-1, "cycle", 1), (1, None, 1)))
    rewards = (
        (Fraction(1), Fraction(1, 2)),
        (Fraction(-1, 2), Fraction(1, 4)),
        (Fraction(-5, 4), Fraction(1, 8)),
        (Fraction(-7, 4), Fraction(1, 8)),
    )
    threshold = Fraction(-1, 2)
    reference = sum(mass for reward, mass in rewards if reward <= threshold)
    report = bound_return_cdf(policy, threshold, grid_step=Fraction(1, 4))
    assert report.lower_probability == reference == report.upper_probability
    assert report.outcome_expansions == 6
    assert report.peak_atoms == 1


def test_bounded_grid_retains_useful_interval_when_exact_frontier_exceeds_cap():
    steps = 11
    policy = _cycle(steps)
    with pytest.raises(FormatError, match="exceeds the atom limit"):
        policy_return_distribution(policy, max_atoms=32)
    threshold = Fraction(3, 8)
    report = bound_return_cdf(
        policy, threshold, grid_step=Fraction(1, 4), max_atoms=32, max_expansions=400
    )
    oracle = _enumerated_cdf(steps, Fraction(1, 2), threshold)
    assert 0 < report.lower_probability <= oracle <= report.upper_probability < 1
    assert report.peak_atoms <= 32
    assert report.outcome_expansions <= 400


def test_grid_service_covers_both_graph_actions():
    graph = DecisionGraph.load(_EXAMPLES / "service.policy.graph.json")
    environment = PolicyEnvironment.from_dict(
        decode((_EXAMPLES / "service.policy.environment.json").read_bytes())
    )
    policy = CategoricalPolicy(graph, environment)
    report = bound_return_cdf(policy, 0, grid_step=Fraction(1, 4))
    assert report.lower_probability == report.upper_probability == Fraction(1, 2)
    assert report.outcome_expansions == 6
    assert report.policy_fingerprint == graph.fingerprint
    assert report.environment_fingerprint == environment.fingerprint


def test_grid_service_binds_actual_masked_neural_probabilities(tmp_path, capsys):
    pytest.importorskip("torch")
    from decisiongraph.neural import NeuralRolloutDomain, PolicyTrainer, TrainerSpec

    environment = decode((_EXAMPLES / "service.policy.environment.json").read_bytes())
    domain_values = {
        "environment": environment,
        "available_actions": {"request": ["defer"], "waiting": ["allocate"]},
    }
    domain = NeuralRolloutDomain.from_dict(domain_values)
    settings = decode((_EXAMPLES / "service.neural.trainer.json").read_bytes())
    checkpoint = PolicyTrainer(
        TrainerSpec.from_dict(settings), (domain.environment,)
    ).checkpoint()
    actor = domain.bind(checkpoint.actor())
    report = bound_return_cdf(actor, Fraction(4, 5), grid_step=Fraction(1, 2))
    assert report.lower_probability == 0
    assert report.upper_probability == 1
    assert report.unresolved_probability == 1
    assert report.outcome_expansions == 2
    assert report.policy_fingerprint == actor.fingerprint
    actor_path = tmp_path / "actor.json"
    domain_path = tmp_path / "domain.json"
    checkpoint.save(actor_path)
    write_document(domain_path, domain_values)
    assert (
        main([
            str(actor_path),
            str(domain_path),
            "--neural-domain",
            "--grid-step",
            "1/2",
            "--threshold",
            "4/5",
        ])
        == 0
    )
    assert decode(capsys.readouterr().out.encode()) == report.to_dict()


def test_zero_discount_bounds_use_first_reward_and_respect_ties():
    report = bound_return_cdf(_cycle(100, discount=0), 1, grid_step=1, max_expansions=2)
    assert report.horizon == 100
    assert report.lower_probability == report.upper_probability == 1
    assert report.outcome_expansions == 2


def test_cdf_checks_grid_and_runtime_limits():
    policy = _cycle(3)
    with pytest.raises(FormatError, match="grid step must be positive"):
        bound_return_cdf(policy, 0, grid_step=0)
    with pytest.raises(FormatError, match="threshold must be a finite number"):
        bound_return_cdf(policy, float("nan"), grid_step=1)
    with pytest.raises(FormatError, match="CDF bounds exceed the atom limit"):
        bound_return_cdf(policy, 0, grid_step=1, max_atoms=1)
    with pytest.raises(FormatError, match="CDF bounds exceed the expansion limit"):
        bound_return_cdf(policy, 0, grid_step=1, max_expansions=1)
    with pytest.raises(FormatError, match="rational limit"):
        bound_return_cdf(policy, 1, grid_step=Fraction(1, 2**4096))


def test_adaptive_cdf_uses_the_sealed_action_for_each_state_and_step():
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
    exact = policy_return_distribution(policy)
    thresholds = (Fraction(2), Fraction(5, 2))
    reports = bound_return_cdf_many(
        policy, thresholds, grid_step=Fraction(1, 2), max_expansions=3
    )
    for report in reports:
        probability = exact.probability_at_or_below(report.threshold)
        assert report.lower_probability == report.upper_probability == probability
        assert report.policy_fingerprint == plan.fingerprint
        assert report.horizon == 2
        assert report.outcome_expansions == 3
    assert reports[0].lower_probability == Fraction(1, 4)
    assert reports[1].lower_probability == 1

    coarse = bound_return_cdf(policy, thresholds[1], grid_step=2)
    assert coarse.lower_probability == Fraction(1, 4)
    assert coarse.upper_probability == 1
    assert coarse.unresolved_probability == Fraction(3, 4)


def test_multi_cdf_shares_frontier_across_unsorted_and_duplicate_cutoffs(monkeypatch):
    policy = _cycle(7)
    width = Fraction(1, 8)
    requested = (
        Fraction(5, 8),
        Fraction(-3, 4),
        Fraction(1, 8),
        Fraction(1, 8),
        Fraction(3, 16),
        Fraction(20),
        Fraction(-20),
    )
    expected = [
        bound_return_cdf(policy, threshold, grid_step=width) for threshold in requested
    ]
    traverse = policy_risk_bounds._traverse
    traversals = []

    def record(*args):
        result = traverse(*args)
        traversals.append(result)
        return result

    monkeypatch.setattr(policy_risk_bounds, "_traverse", record)
    reports = bound_return_cdf_many(
        policy,
        iter(requested),
        grid_step=width,
        max_expansions=expected[0].outcome_expansions,
    )
    assert tuple(item.threshold for item in reports) == requested
    assert traversals == [(expected[0].outcome_expansions, expected[0].peak_atoms)]
    assert [encode(item.to_dict()) for item in reports] == [
        encode(item.to_dict()) for item in expected
    ]
    for item in reports:
        actual = _enumerated_cdf(7, Fraction(1, 2), item.threshold)
        assert item.lower_probability <= actual <= item.upper_probability
    assert reports[2] == reports[3]
    assert reports[2].lower_probability == reports[4].lower_probability
    assert reports[2].upper_probability == reports[4].upper_probability
    assert reports[-2].lower_probability == reports[-2].upper_probability == 1
    assert reports[-1].lower_probability == reports[-1].upper_probability == 0


def test_multi_cdf_bounds_threshold_iterator_consumption():
    policy = _cycle(1)
    with pytest.raises(FormatError, match="between 1 and 256 thresholds"):
        bound_return_cdf_many(policy, (), grid_step=1)
    requested = iter(range(1_000_000))
    with pytest.raises(FormatError, match="between 1 and 256 thresholds"):
        bound_return_cdf_many(policy, requested, grid_step=1)
    assert next(requested) == 257


def test_risk_cli_orders_thresholds_and_preserves_the_single_report_schema(capsys):
    graph = _EXAMPLES / "service.policy.graph.json"
    environment = _EXAMPLES / "service.policy.environment.json"
    args = [str(graph), str(environment), "--grid-step", "1/8"]
    assert main([*args, "--threshold=-1/2"]) == 0
    single = decode(capsys.readouterr().out.encode())
    assert single["schema"] == "decisiongraph.policy-return-cdf-bounds.v2"
    assert (
        main([*args, "--threshold", "1/3", "--threshold=-1/2", "--threshold", "1/3"])
        == 0
    )
    multiple = decode(capsys.readouterr().out.encode())
    assert multiple["schema"] == "decisiongraph.policy-return-cdf-reports.v2"
    rows = multiple["reports"]
    assert [item["threshold"] for item in rows] == ["1/3", "-1/2", "1/3"]
    assert rows[0] == rows[2]
    assert rows[1] == single


def test_risk_cli_refuses_to_emit_results_on_runtime_limit(capsys):
    graph = _EXAMPLES / "service.policy.graph.json"
    environment = _EXAMPLES / "service.policy.environment.json"
    assert (
        main([
            str(graph),
            str(environment),
            "--grid-step",
            "1/8",
            "--threshold",
            "0",
            "--max-expansions",
            "1",
        ])
        == 1
    )
    result = capsys.readouterr()
    assert not result.out
    assert "CDF bounds exceed the expansion limit" in result.err


def test_cdf_cli_compares_thresholds_for_a_verified_adaptive_plan(tmp_path, capsys):
    environment_path = _EXAMPLES / "service.neural.uncertain.json"
    settings_path = _EXAMPLES / "service.policy.adaptive.json"
    environment = PolicyEnvironment.from_dict(decode(environment_path.read_bytes()))
    settings = AdaptivePolicySettings.from_dict(decode(settings_path.read_bytes()))
    raw = solve_adaptive_policy(environment, settings).to_dict()
    report = tmp_path / "plan.json"
    write_document(report, raw)
    policy = AdaptiveRolloutPolicy(environment, settings, raw)
    expected = bound_return_cdf_many(policy, (0, 1), grid_step=Fraction(1, 4))
    assert (
        main([
            str(report),
            str(environment_path),
            "--adaptive-settings",
            str(settings_path),
            "--grid-step",
            "1/4",
            "--threshold",
            "0",
            "--threshold",
            "1",
        ])
        == 0
    )
    saved = decode(capsys.readouterr().out.encode())
    assert saved["reports"] == [item.to_dict() for item in expected]


def test_cdf_cli_rejects_conflicting_adaptive_and_neural_flags_before_loading(capsys):
    with pytest.raises(SystemExit) as error:
        main([
            "missing-plan",
            "missing-environment",
            "--grid-step",
            "1/4",
            "--threshold",
            "0",
            "--adaptive-settings",
            "missing-settings",
            "--neural-domain",
        ])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
