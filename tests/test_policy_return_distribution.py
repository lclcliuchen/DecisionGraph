from collections import defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path

import pytest

from ldp.decision import DecisionGraph
from ldp.formats import decode
from ldp.policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from ldp.policy_moments import policy_return_moments
from ldp.policy_return_distribution import policy_return_distribution
from ldp.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _loop(steps, *, discount=1, rewards=(-1, 1)):
    environment = PolicyEnvironment.from_dict({
        "schema": "ldp.policy-environment.v2",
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
    assert document["schema"] == "ldp.policy-return-distribution.v2"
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
        "schema": "ldp.policy-environment.v2",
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


def test_zero_discount_and_zero_probability_reduce_work():
    report = policy_return_distribution(_loop(20, discount=0), max_expansions=2)
    assert report.horizon == 20
    assert report.outcome_expansions == 2
    assert _atoms(report) == {Fraction(-1): Fraction(1, 2), Fraction(1): Fraction(1, 2)}

    graph = DecisionGraph.from_dict({
        "schema": "ldp.graph.v2",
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
