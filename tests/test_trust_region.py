import json
import math
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import pytest

from decisiongraph import (
    CategoricalPolicy,
    DecisionGraph,
    FormatError,
    PolicyEnvironment,
    ReplayMismatch,
)
from decisiongraph.cli import main
from decisiongraph.trust_region import (
    discounted_occupancy,
    expected_policy_kl,
    optimize_trust_region,
    policy_fisher,
    verify_trust_region,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def service():
    return tuple(
        json.loads((EXAMPLES / f"service.policy.{suffix}.json").read_text())
        for suffix in ("graph", "environment", "trust-region")
    )


def test_cli_replays_a_trust_region_receipt_and_rejects_altered_metrics(
    tmp_path, capsys
):
    arguments = [
        str(EXAMPLES / f"service.policy.{kind}.json")
        for kind in ("graph", "environment", "trust-region")
    ]
    report = tmp_path / "trust-region.json"
    assert main(["policy-trust-region", *arguments, str(report)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["accepted_updates"] > 0
    assert main(["replay-policy-trust-region", *arguments, str(report)]) == 0
    assert json.loads(capsys.readouterr().out) == summary

    document = json.loads(report.read_bytes())
    document["stop_reason"] = "altered"
    report.write_text(json.dumps(document), encoding="utf-8")
    assert main(["replay-policy-trust-region", *arguments, str(report)]) == 1
    assert "trust-region report differs" in capsys.readouterr().err


def with_parameters(document, **parameters):
    graph = deepcopy(document)
    for node in graph["nodes"]:
        if node["id"] in parameters:
            node["value"] = parameters[node["id"]]
    return graph


def logistic(value):
    return 1 / (1 + math.exp(-value))


def allocation(document, parameters):
    return {
        name: logistic(parameters["bias"] + spec["inputs"]["load"] * parameters["gain"])
        for name, spec in document["states"].items()
    }


def trained_policy(graph, environment):
    return CategoricalPolicy(
        DecisionGraph.from_dict(graph), PolicyEnvironment.from_dict(environment)
    )


def test_exact_alive_occupancy_and_fisher_with_stochastic_termination(service):
    graph, document, _ = service
    theta = {"gain": 0.3, "bias": -0.4}
    states = document["states"]
    states["request"]["actions"]["allocate"] = {
        "outcomes": [
            {"reward": -1, "next": "served", "weight": 3},
            {"reward": 1, "next": None, "weight": 1},
        ]
    }
    states["unreachable"] = deepcopy(states["waiting"])
    probabilities = allocation(document, theta)
    first = probabilities["request"]
    discount = document["discount"]
    visits = {
        "request": 1,
        "served": discount * first * 0.75,
        "waiting": discount * (1 - first),
        "unreachable": 0,
    }
    expected_weights = {
        name: mass / sum(visits.values()) for name, mass in visits.items()
    }
    expected = [
        [
            sum(
                expected_weights[name]
                * probability
                * (1 - probability)
                * [1, states[name]["inputs"]["load"]][i]
                * [1, states[name]["inputs"]["load"]][j]
                for name, probability in probabilities.items()
            )
            for j in range(2)
        ]
        for i in range(2)
    ]
    policy = trained_policy(with_parameters(graph, **theta), document)
    result = policy_fisher(policy, ["gain", "bias"])
    assert result.parameters == ("bias", "gain")
    assert result.state_weights == pytest.approx(expected_weights)
    for row, reference in zip(result.matrix, expected, strict=True):
        assert row == pytest.approx(reference, abs=1e-15)
    document["discount"] = 0
    assert dict(discounted_occupancy(trained_policy(graph, document))) == {
        "request": 1,
        "served": 0,
        "unreachable": 0,
        "waiting": 0,
    }


def test_natural_step_and_report_constraints_against_independent_calculation(service):
    graph, document, plan = service
    environment = PolicyEnvironment.from_dict(document)
    report = optimize_trust_region(graph, environment, plan)
    assert report.stop_reason == "iteration_limit"
    assert len(report.updates) == 10
    assert report.baseline.objective.expected_return == pytest.approx(-0.3)
    assert report.selected.objective.expected_return == pytest.approx(
        1.3792527607888254
    )

    for before, after in pairwise((report.baseline, *report.updates)):
        p = allocation(document, before.parameters)
        q = allocation(document, after.parameters)
        discount = document["discount"]
        masses = {
            "request": 1,
            "served": discount * p["request"],
            "waiting": discount * (1 - p["request"]),
        }
        independent_kl = math.fsum(
            masses[state]
            * (
                p[state] * math.log(p[state] / q[state])
                + (1 - p[state]) * math.log((1 - p[state]) / (1 - q[state]))
            )
            for state in p
        ) / (1 + discount)
        assert after.expected_kl == pytest.approx(independent_kl, abs=1e-15)
        assert 0 <= after.expected_kl <= plan["max_kl"]
        assert after.objective.expected_return > before.objective.expected_return

    # Solve the independent closed-form 2x2 damped Fisher system for iteration 1.
    a = 1 / 4 + plan["damping"]
    b = 7 / 36
    d = 5 / 12 + plan["damping"]
    g_bias, g_gain = (
        report.baseline.objective.gradients[name] for name in ("bias", "gain")
    )
    determinant = a * d - b * b
    h_bias = (d * g_bias - b * g_gain) / determinant
    h_gain = (a * g_gain - b * g_bias) / determinant
    scale = math.sqrt(2 * plan["max_kl"] / (g_bias * h_bias + g_gain * h_gain))
    assert report.updates[0].parameters == pytest.approx({
        "bias": h_bias * scale * report.updates[0].step_fraction,
        "gain": h_gain * scale * report.updates[0].step_fraction,
    })
    assert report.graph == with_parameters(graph, **report.selected.parameters)
    raw = report.to_dict()
    assert verify_trust_region(graph, environment, plan, raw).to_dict() == raw
    raw["updates"][0]["expected_kl"] = 0
    with pytest.raises(ReplayMismatch, match="differs from deterministic replay"):
        verify_trust_region(graph, environment, plan, raw)


def test_line_search_backtracks_when_projected_move_exceeds_actual_budget(service):
    graph, document, plan = service
    graph = with_parameters(graph, bias=6)
    plan.update(parameters=["bias"], iterations=2, damping=1e-5)
    environment = PolicyEnvironment.from_dict(document)
    first = optimize_trust_region(graph, environment, plan).updates[0]
    assert first.attempts == 2
    assert first.step_fraction == 0.5
    assert 0 < first.expected_kl <= plan["max_kl"]
    full_bias = 6 + 2 * (first.parameters["bias"] - 6)
    baseline = trained_policy(graph, document)
    full = trained_policy(with_parameters(graph, bias=full_bias), document)
    assert expected_policy_kl(baseline, full) > plan["max_kl"]

    no_support = trained_policy(with_parameters(graph, bias=-1000), document)
    assert expected_policy_kl(baseline, no_support) == math.inf
    reduced = optimize_trust_region(graph, environment, {**plan, "max_backtracks": 0})
    assert reduced.stop_reason == "no_acceptable_update"
    assert not reduced.updates
    assert reduced.graph == graph


def test_damping_handles_singular_fisher_and_a_zero_gradient(service):
    graph, document, plan = service
    for state in document["states"].values():
        state["inputs"]["load"] = 2
    fisher = policy_fisher(trained_policy(graph, document), ["bias", "gain"])
    assert fisher.matrix[0] == pytest.approx((0.25, 0.5))
    assert fisher.matrix[1] == pytest.approx((0.5, 1))
    result = optimize_trust_region(graph, PolicyEnvironment.from_dict(document), plan)
    assert result.updates
    assert (
        result.selected.objective.expected_return
        > result.baseline.objective.expected_return
    )

    for state in document["states"].values():
        for transition in state["actions"].values():
            transition["reward"] = 0
    constant = optimize_trust_region(graph, PolicyEnvironment.from_dict(document), plan)
    assert constant.stop_reason == "gradient_tolerance"
    assert not constant.updates
    assert constant.graph == graph


def test_nonfinite_fisher_preserves_original_graph(service):
    graph, document, plan = service
    states = document["states"]
    states["request"]["inputs"]["load"] = 1e308
    states["request"]["actions"]["allocate"]["reward"] = 1
    document["horizon"] = 1
    result = optimize_trust_region(graph, PolicyEnvironment.from_dict(document), plan)
    assert math.isfinite(result.baseline.objective.gradients["gain"])
    assert result.stop_reason == "invalid_geometry"
    assert result.diagnostic == "Fisher entry is not finite"
    assert not result.updates
    assert result.graph == graph


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"parameters": ["bias", "bias"]}, "unique"),
        ({"max_kl": 0}, "positive"),
        ({"max_kl": float("inf")}, "finite"),
        ({"damping": -0.25}, "positive"),
        ({"iterations": 257}, "iterations"),
    ],
)
def test_invalid_trust_region_settings(service, override, reason):
    graph, document, plan = service
    with pytest.raises(FormatError, match=reason):
        optimize_trust_region(
            graph, PolicyEnvironment.from_dict(document), {**plan, **override}
        )


def test_kl_requires_matching_environments(service):
    graph, document, _ = service
    before = trained_policy(graph, document)
    document["discount"] = 0
    with pytest.raises(FormatError, match="same policy environment"):
        expected_policy_kl(before, trained_policy(graph, document))
