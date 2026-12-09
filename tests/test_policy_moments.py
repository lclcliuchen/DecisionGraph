import os
import shutil
import subprocess
import sys
from decimal import ROUND_UP, localcontext
from fractions import Fraction
from math import isclose, sqrt
from pathlib import Path

import pytest

import decisiongraph
from decisiongraph.adaptive import AdaptivePolicySettings, solve_adaptive_policy
from decisiongraph.adaptive_rollouts import AdaptiveRolloutPolicy
from decisiongraph.decision import DecisionGraph, EvaluationError
from decisiongraph.formats import decode
from decisiongraph.policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_moments import main, policy_return_moments
from decisiongraph.policy_return_distribution import policy_return_distribution
from decisiongraph.records import write_document
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_GRAPH = _EXAMPLES / "service.policy.graph.json"
_ENVIRONMENT = _EXAMPLES / "service.policy.environment.json"
_TRAINER = _EXAMPLES / "service.neural.trainer.json"


def _environment(states, *, horizon=3, discount=0.5):
    return {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "initial",
        "horizon": horizon,
        "discount": discount,
        "states": {
            name: {"inputs": {}, "actions": actions} for name, actions in states.items()
        },
    }


def _graph(environment, logits=None):
    values = dict.fromkeys(environment.actions, 0.0) if logits is None else logits
    return DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": action, "op": "literal", "value": logit}
            for action, logit in values.items()
        ],
        "outputs": {action: action for action in values},
    })


def _terminal(reward):
    return {"next": None, "reward": reward}


def _outcomes(*options):
    return {
        "outcomes": [
            {"next": state, "reward": reward, "weight": weight}
            for state, reward, weight in options
        ],
    }


def _paths(raw, state, remaining, probabilities):
    """Exhaustively enumerate complete trajectories with rational weights."""
    for action, edge in raw["states"][state]["actions"].items():
        chance = probabilities[state][action]
        if not chance:
            continue
        outcomes = edge.get("outcomes", [edge])
        total = sum(outcome.get("weight", 1) for outcome in outcomes)
        for outcome in outcomes:
            weight = chance * Fraction(outcome.get("weight", 1), total)
            reward = Fraction(outcome["reward"])
            target = outcome["next"]
            if target is None or remaining == 1:
                yield weight, reward
            else:
                for tail_weight, tail in _paths(
                    raw, target, remaining - 1, probabilities
                ):
                    yield (
                        weight * tail_weight,
                        reward + Fraction(raw["discount"]) * tail,
                    )


def _oracle(raw, probabilities):
    paths = list(_paths(raw, raw["initial"], raw["horizon"], probabilities))
    assert sum(weight for weight, _ in paths) == 1
    mean = sum(weight * total for weight, total in paths)
    variance = sum(weight * total**2 for weight, total in paths) - mean**2
    return mean, variance, len(paths)


@pytest.fixture
def branching():
    return _environment({
        "initial": {
            "advance": _outcomes(("loop", -2, 3), (None, 6, 1)),
            "finish": _terminal(4),
        },
        "loop": {
            "advance": _outcomes(("loop", -1, 1), (None, 3, 1)),
            "finish": _terminal(0),
        },
        "unreachable": {"advance": _terminal(100), "finish": _terminal(-100)},
    })


def test_return_moments_match_fraction_path_enumeration_and_objective(branching):
    environment = PolicyEnvironment.from_dict(branching)
    policy = CategoricalPolicy(_graph(environment), environment)
    probabilities = {
        state: dict.fromkeys(environment.actions, Fraction(1, 2))
        for state in environment.states
    }
    mean, variance, path_count = _oracle(branching, probabilities)
    assert path_count == 7
    report = policy_return_moments(policy, max_transition_terms=9)
    assert report.to_dict() == {
        "schema": "decisiongraph.policy-return-moments.v2",
        "policy_sha256": policy.graph.fingerprint,
        "environment_sha256": environment.fingerprint,
        "horizon": 3,
        "expected_return": float(mean),
        "variance": float(variance),
        "standard_deviation": sqrt(float(variance)),
        "transition_terms": 9,
    }
    assert report.expected_return == policy.objective().expected_return
    with pytest.raises(FormatError, match="exceed the transition term limit"):
        policy_return_moments(policy, max_transition_terms=8)


def test_return_moments_skip_zero_mass_actions_and_stop_after_terminal(branching):
    environment = PolicyEnvironment.from_dict(branching)
    policy = CategoricalPolicy(
        _graph(environment, {"advance": -1000.0, "finish": 0.0}), environment
    )
    report = policy_return_moments(policy, max_transition_terms=1)
    assert report.expected_return == 4.0
    assert report.variance == 0.0
    assert report.standard_deviation == 0.0
    assert report.transition_terms == 1


def test_zero_discount_only_evaluates_first_reward(branching):
    branching["discount"] = 0.0
    environment = PolicyEnvironment.from_dict(branching)
    policy = CategoricalPolicy(_graph(environment), environment)
    report = policy_return_moments(policy, max_transition_terms=3)
    assert report.horizon == 3
    assert report.expected_return == 2.0
    assert report.variance == 10.0
    assert report.transition_terms == 3


def test_return_moments_keep_sub_ulp_continuation_until_final_rounding():
    base = 2**52
    raw = _environment(
        {
            "initial": {"act": {"next": "tail", "reward": -base}},
            "tail": {"act": _outcomes((None, base, 1), (None, base + 1, 1))},
        },
        horizon=2,
        discount=1,
    )
    environment = PolicyEnvironment.from_dict(raw)
    policy = CategoricalPolicy(_graph(environment), environment)
    with localcontext() as caller:
        caller.prec = 2
        caller.rounding = ROUND_UP
        report = policy_return_moments(policy)
    assert report.expected_return == 0.5
    assert report.variance == 0.25
    assert report.standard_deviation == 0.5


def test_return_moments_retain_rare_outcome_with_representable_variance():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    reward = 1e308
    raw = _environment({
        "initial": {
            "rare": _outcomes((None, reward, 1), (None, 0, 3)),
            "usual": _terminal(0),
        },
    })
    environment = PolicyEnvironment.from_dict(raw)
    policy = PolicyDistribution(
        "frozen", environment, {"initial": {"rare": smallest, "usual": 1.0}}
    )
    chance = Fraction(smallest) / (1 + Fraction(smallest))
    mean, variance, _ = _oracle(raw, {"initial": {"rare": chance, "usual": 1 - chance}})
    report = policy_return_moments(policy)
    assert report.expected_return == float(mean)
    assert report.variance == float(variance)
    assert isclose(report.standard_deviation, sqrt(float(variance)), rel_tol=1e-15)
    assert report.transition_terms == 3


def test_standard_deviation_survives_when_variance_rounds_to_zero():
    environment = PolicyEnvironment.from_dict(
        _environment({"initial": {"act": _outcomes((None, 0, 1), (None, 2e-200, 1))}})
    )
    report = policy_return_moments(CategoricalPolicy(_graph(environment), environment))
    assert report.expected_return == 1e-200
    assert report.variance == 0
    assert report.standard_deviation == 1e-200


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (((None, 1e308, 1), (None, -1e308, 1)), "return variance"),
        ((("initial", 1e308, 1),), "expected return"),
    ],
)
def test_return_moments_refuse_unrepresentable_results(options, message):
    environment = PolicyEnvironment.from_dict(
        _environment({"initial": {"act": _outcomes(*options)}}, discount=1)
    )
    with pytest.raises(EvaluationError, match=f"{message} cannot be represented"):
        policy_return_moments(CategoricalPolicy(_graph(environment), environment))


@pytest.mark.parametrize(
    ("probabilities", "message"),
    [
        ({"initial": {"advance": 1.0}}, "must match its actions"),
        ({"initial": {"advance": -1.0, "finish": 2.0}}, "must be within"),
        ({"initial": {"advance": 0.2, "finish": 0.3}}, "must sum to one"),
        (
            {"initial": {"advance": float("nan"), "finish": 0}},
            "must be a finite number",
        ),
    ],
)
def test_return_moments_refuse_malformed_frozen_distribution(
    branching, probabilities, message
):
    environment = PolicyEnvironment.from_dict(branching)
    with pytest.raises(FormatError, match=message):
        policy_return_moments(PolicyDistribution("frozen", environment, probabilities))


def test_return_moments_validate_term_limit(branching):
    environment = PolicyEnvironment.from_dict(branching)
    policy = CategoricalPolicy(_graph(environment), environment)
    with pytest.raises(FormatError, match="transition term limit must be an integer"):
        policy_return_moments(policy, max_transition_terms=True)


def test_policy_moments_module_runs_from_installed_package_without_torch(tmp_path):
    isolated = tmp_path / "package-only"
    shutil.copytree(
        Path(decisiongraph.__file__).resolve().parent,
        isolated / "decisiongraph",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    command = [sys.executable, "-S", "-P", "-m", "decisiongraph.policy_moments"]
    inputs = [str(_GRAPH), str(_ENVIRONMENT)]
    environment = {**os.environ, "PYTHONPATH": str(isolated)}
    # The interpreter and test fixtures are local and use no shell expansion.
    result = subprocess.run(  # noqa: S603
        [*command, *inputs, "--max-transition-terms", "6"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert decode(result.stdout)["variance"] == 2.41
    missing = subprocess.run(  # noqa: S603
        [*command, *inputs, "--neural"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert missing.returncode == 1
    assert missing.stdout == b""
    assert b"neural policies require PyTorch" in missing.stderr


def test_policy_moments_cli_refuses_to_emit_over_budget(capsys):
    assert main([str(_GRAPH), str(_ENVIRONMENT), "--max-transition-terms", "5"]) == 1
    result = capsys.readouterr()
    assert not result.out
    assert "return moments exceed the transition term limit" in result.err


def test_policy_moments_cli_uses_actual_frozen_neural_checkpoints(tmp_path, capsys):
    pytest.importorskip("torch")
    from decisiongraph.neural import NeuralRolloutDomain, PolicyTrainer, TrainerSpec

    raw = decode(_ENVIRONMENT.read_bytes())
    assert isinstance(raw, dict)
    environment = PolicyEnvironment.from_dict(raw)
    cfg = TrainerSpec.from_dict(decode(_TRAINER.read_bytes()))
    checkpoint = PolicyTrainer(cfg, (environment,)).checkpoint()
    path = tmp_path / "checkpoint.json"
    checkpoint.save(path)
    actor = checkpoint.actor()

    assert main([str(path), str(_ENVIRONMENT), "--neural"]) == 0
    ordinary = decode(capsys.readouterr().out.encode())
    frozen = actor.bind(environment)
    probabilities = {}
    for name, row in frozen.probabilities.items():
        total = sum(Fraction(value) for value in row.values())
        probabilities[name] = {
            action: Fraction(value) / total for action, value in row.items()
        }
    expected, variance, path_count = _oracle(raw, probabilities)
    assert path_count == 4
    assert ordinary["policy_sha256"] == frozen.fingerprint
    assert ordinary["expected_return"] == pytest.approx(float(expected), abs=1e-15)
    assert ordinary["variance"] == pytest.approx(float(variance), abs=1e-15)

    masks = {"request": ["defer"], "waiting": ["allocate"]}
    raw_domain = {"environment": raw, "available_actions": masks}
    domain_path = tmp_path / "domain.json"
    write_document(domain_path, raw_domain)
    masked = NeuralRolloutDomain.from_dict(raw_domain).bind(actor)
    assert main([str(path), str(domain_path), "--neural-domain"]) == 0
    result = decode(capsys.readouterr().out.encode())
    assert result["policy_sha256"] == masked.fingerprint
    assert result["environment_sha256"] == ordinary["environment_sha256"]
    assert result["expected_return"] == 0.8
    assert result["variance"] == 0
    assert result["transition_terms"] == 2


def test_adaptive_return_moments_track_action_changes_at_the_same_state():
    raw = _environment(
        {
            "initial": {
                "gain": _outcomes(("initial", 1, 3), (None, 0, 1)),
                "stop": _terminal(1.5),
            }
        },
        horizon=4,
        discount=1,
    )
    environment = PolicyEnvironment.from_dict(raw)
    settings = AdaptivePolicySettings(2, 8, 32)
    plan = solve_adaptive_policy(environment, settings)
    policy = AdaptiveRolloutPolicy(environment, settings, plan.to_dict())
    moments = policy_return_moments(policy, max_transition_terms=3)
    returns = ((Fraction(0), Fraction(1, 4)), (Fraction(5, 2), Fraction(3, 4)))
    mean = sum(value * weight for value, weight in returns)
    variance = sum(weight * (value - mean) ** 2 for value, weight in returns)
    assert moments.expected_return == float(mean) == plan.summary()["expected_return"]
    assert moments.variance == float(variance)
    assert moments.standard_deviation == sqrt(float(variance))
    assert moments.policy_fingerprint == plan.fingerprint
    assert moments.horizon == 2
    assert moments.transition_terms == 3
    with pytest.raises(FormatError, match="transition term limit"):
        policy_return_moments(policy, max_transition_terms=2)


def test_policy_moments_cli_replays_sealed_adaptive_plan(tmp_path, capsys):
    environment_path = _EXAMPLES / "service.neural.uncertain.json"
    settings_path = _EXAMPLES / "service.policy.adaptive.json"
    environment = PolicyEnvironment.from_dict(decode(environment_path.read_bytes()))
    settings = AdaptivePolicySettings.from_dict(decode(settings_path.read_bytes()))
    plan = solve_adaptive_policy(environment, settings)
    report = tmp_path / "plan.json"
    write_document(report, plan.to_dict())
    args = [
        str(report),
        str(environment_path),
        "--adaptive-settings",
        str(settings_path),
    ]
    assert main(args) == 0
    moments = decode(capsys.readouterr().out.encode())
    policy = AdaptiveRolloutPolicy(environment, settings, plan.to_dict())
    exact = policy_return_distribution(policy)
    mean = sum(atom.value * atom.probability for atom in exact.atoms)
    variance = sum(atom.probability * (atom.value - mean) ** 2 for atom in exact.atoms)
    assert moments["policy_sha256"] == plan.fingerprint
    assert moments["expected_return"] == float(mean)
    assert moments["variance"] == float(variance)

    with pytest.raises(SystemExit) as refusal:
        main([*args, "--neural"])
    assert refusal.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
