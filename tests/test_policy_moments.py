from decimal import ROUND_UP, localcontext
from fractions import Fraction
from math import isclose, sqrt

import pytest

from ldp.decision import DecisionGraph, EvaluationError
from ldp.policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from ldp.policy_moments import policy_return_moments
from ldp.values import FormatError


def _environment(states, *, horizon=3, discount=0.5):
    return {
        "schema": "ldp.policy-environment.v2",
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
        "schema": "ldp.graph.v2",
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
        "schema": "ldp.policy-return-moments.v2",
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
