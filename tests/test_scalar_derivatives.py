import json
import math
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from decisiongraph import DecisionGraph, EvaluationError, FormatError, PolicyEnvironment
from decisiongraph.composition import ModuleGraph
from decisiongraph.gradients import LiteralGradient, directional_derivatives
from decisiongraph.policy_optimizer import optimize_policy

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/smooth.modules.json"


def unary(operation, value):
    return {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "x", "op": "literal", "value": value},
            {"id": "result", "op": operation, "args": ["x"]},
        ],
        "outputs": {"value": "result"},
    }


def logistic(value):
    return 1 / (1 + math.exp(-value))


@pytest.mark.parametrize(
    ("operation", "value", "expected", "slope"),
    [
        ("exp", -0.7, math.exp(-0.7), math.exp(-0.7)),
        ("log", 2.5, math.log(2.5), 0.4),
        ("sigmoid", -1.3, logistic(-1.3), logistic(-1.3) * (1 - logistic(-1.3))),
        ("softplus", 0.4, math.log1p(math.exp(0.4)), logistic(0.4)),
        ("tanh", 0.7, math.tanh(0.7), 1 - math.tanh(0.7) ** 2),
        ("sqrt", 2.5, 2.5**0.5, 0.5 / 2.5**0.5),
    ],
)
def test_unary_values_and_both_derivative_directions_match_analytic_and_difference(
    operation, value, expected, slope
):
    graph = DecisionGraph.from_dict(unary(operation, value))
    evaluation = graph.evaluate({})
    gradient = LiteralGradient(graph, ["x"]).apply(evaluation, {"value": 1.0})["x"]
    direction = directional_derivatives(graph, {}, literal_directions={"x": -0.25})
    epsilon = 1e-5
    high = DecisionGraph.from_dict(unary(operation, value + epsilon)).evaluate({})
    low = DecisionGraph.from_dict(unary(operation, value - epsilon)).evaluate({})
    difference = (high.outputs["value"] - low.outputs["value"]) / (2 * epsilon)
    assert evaluation.outputs["value"] == pytest.approx(expected, rel=1e-14)
    assert gradient == pytest.approx(slope, rel=1e-14)
    assert gradient == pytest.approx(difference, rel=1e-9)
    assert direction["value"] == pytest.approx(-0.25 * slope, rel=1e-14)


@pytest.mark.parametrize(
    ("operation", "argument", "value", "factor"),
    [
        ("exp", -1000, 0, 1),
        ("sigmoid", 1000, 1, 1),
        ("sigmoid", -1000, 0, 1),
        ("softplus", -1000, 0, 1),
        ("tanh", 500, 1, 4),
    ],
)
def test_weighted_tail_derivatives_match_a_high_precision_oracle(
    operation, argument, value, factor
):
    graph = DecisionGraph.from_dict(unary(operation, argument))
    evaluation = graph.evaluate({})
    upstream = 1e300
    with localcontext() as context:
        context.prec = 100
        expected = float(Decimal("1e300") * Decimal(-1000).exp() * factor)
    reverse = LiteralGradient(graph, ["x"]).apply(evaluation, {"value": upstream})
    forward = directional_derivatives(graph, {}, literal_directions={"x": upstream})
    assert evaluation.outputs == {"value": value}
    assert reverse["x"] == pytest.approx(expected, abs=0, rel=3e-13)
    assert forward["value"] == pytest.approx(expected, abs=0, rel=3e-13)


def test_log_scaled_partial_avoids_premature_overflow():
    smallest = math.ulp(0.0)
    graph = DecisionGraph.from_dict(unary("log", smallest))
    evaluation = graph.evaluate({})
    gradient = LiteralGradient(graph, ["x"])
    assert gradient.apply(evaluation, {"value": smallest}) == {"x": 1.0}
    assert directional_derivatives(graph, {}, literal_directions={"x": smallest}) == {
        "value": 1.0
    }
    with pytest.raises(EvaluationError, match="non-finite gradient"):
        gradient.apply(evaluation, {"value": 1.0})
    with pytest.raises(EvaluationError, match="non-finite direction"):
        directional_derivatives(graph, {}, literal_directions={"x": 1.0})


@pytest.mark.parametrize(
    ("operation", "argument", "detail"),
    [
        ("log", 0, "log requires a positive input"),
        ("log", -1, "log requires a positive input"),
        ("sqrt", -1, "sqrt requires a nonnegative input"),
        ("exp", sys.float_info.max, "math range error"),
    ],
)
def test_unary_domains_and_overflow_report_the_node(operation, argument, detail):
    graph = DecisionGraph.from_dict(unary(operation, argument))
    with pytest.raises(EvaluationError, match=rf"node 'result' failed: {detail}"):
        graph.evaluate({})


def test_extreme_forward_values_and_sqrt_derivative_at_zero():
    extreme = sys.float_info.max
    for operation, argument, expected in [
        ("sigmoid", extreme, 1),
        ("sigmoid", -extreme, 0),
        ("softplus", extreme, extreme),
        ("softplus", -extreme, 0),
        ("tanh", extreme, 1),
    ]:
        assert DecisionGraph.from_dict(
            unary(operation, argument)
        ).evaluate({}).outputs == {"value": expected}
    graph = DecisionGraph.from_dict(unary("sqrt", 0))
    assert graph.evaluate({}).outputs == {"value": 0}
    assert directional_derivatives(graph, {}) == {"value": 0}
    with pytest.raises(EvaluationError, match="sqrt derivative is undefined at zero"):
        directional_derivatives(graph, {}, literal_directions={"x": 1})


def test_unary_types_and_direction_names_fail_before_propagation():
    bad = unary("tanh", value=True)
    with pytest.raises(FormatError, match="argument 1 expects number, got boolean"):
        DecisionGraph.from_dict(bad)
    bad["nodes"][1]["args"] = []
    with pytest.raises(FormatError, match="expects 1 arguments"):
        DecisionGraph.from_dict(bad)
    graph = DecisionGraph.from_dict(unary("tanh", 1))
    with pytest.raises(
        FormatError, match="direction input 'x' must name a numeric graph input"
    ):
        directional_derivatives(graph, {}, input_directions={"x": 1})
    with pytest.raises(FormatError, match="must be a numeric graph literal"):
        directional_derivatives(graph, {}, literal_directions={"result": 1})
    with pytest.raises(FormatError, match="direction output IDs must be unique"):
        directional_derivatives(graph, {}, outputs=["value", "value"])


def test_mixed_composed_direction_matches_an_independent_chain_rule():
    model = ModuleGraph.load(_EXAMPLE)
    inputs = {"left": 0.3, "right": -0.4}
    dx = {"left": 0.6, "right": -0.2}
    gain, bias, dg, db = 2, 0.3, 0.4, -0.1
    affine = [gain * value + bias for value in inputs.values()]
    total = sum(math.log1p(math.exp(value)) for value in affine)
    score = math.tanh(total)
    total_tangent = sum(
        logistic(value) * (gain * dx[port] + inputs[port] * dg + db)
        for port, value in zip(inputs, affine, strict=True)
    )
    actual = model.directional_derivatives(
        inputs,
        input_directions=dx,
        parameter_directions={"smooth.gain": dg, "smooth.bias": db},
    )
    assert actual == pytest.approx({
        "total": total_tangent,
        "score": (1 - score**2) * total_tangent,
    })
    reverse = model.gradients(inputs, {"score": 1})
    parameter_only = model.directional_derivatives(
        inputs,
        parameter_directions={"smooth.gain": dg, "smooth.bias": db},
        outputs=["score"],
    )
    assert parameter_only == pytest.approx({
        "score": reverse["smooth.gain"] * dg + reverse["smooth.bias"] * db
    })


def test_directional_requests_respect_discrete_branch_dependencies():
    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "x", "op": "input", "name": "x", "type": "number"},
            {"id": "zero", "op": "literal", "value": 0},
            {"id": "neg", "op": "less_than", "args": ["x", "zero"]},
            {"id": "stretch", "op": "exp", "args": ["x"]},
            {"id": "branch", "op": "select", "args": ["neg", "zero", "stretch"]},
        ],
        "outputs": {"smooth": "stretch", "gated": "branch", "flag": "neg"},
    })
    assert directional_derivatives(
        graph, {"x": 0}, input_directions={"x": 1}, outputs=["smooth"]
    ) == {"smooth": 1}
    with pytest.raises(FormatError, match="direction-dependent branch condition"):
        directional_derivatives(
            graph, {"x": 0}, input_directions={"x": 1}, outputs=["gated"]
        )
    with pytest.raises(FormatError, match="must name a numeric graph output"):
        directional_derivatives(graph, {"x": 0}, outputs=["flag"])


def test_existing_optimizer_improves_returns_with_a_shared_nonlinear_parameter():
    module = ModuleGraph.from_dict(json.loads(_EXAMPLE.read_text()))
    environment = PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "start",
        "horizon": 1,
        "discount": 0,
        "states": {
            "start": {
                "inputs": {"left": 0.3, "right": -0.4},
                "actions": {
                    "score": {"reward": 1, "next": None},
                    "total": {"reward": 0, "next": None},
                },
            },
        },
    })
    bias = module.parameters["smooth.bias"]
    result = optimize_policy(
        module.to_graph_dict(),
        environment,
        {
            "schema": "decisiongraph.policy-optimizer.v2",
            "parameters": [bias],
            "iterations": 12,
            "learning_rate": 1,
        },
    )
    baseline = module.evaluate({"left": 0.3, "right": -0.4}).outputs
    expected = logistic(baseline["score"] - baseline["total"])
    assert result.baseline.objective.expected_return == pytest.approx(expected)
    assert result.selected.objective.expected_return > expected
