"""Independent typed graph conformance over exact rational market quotes."""

import json
import math
from fractions import Fraction
from itertools import product

import pytest

from decisiongraph import (
    Case,
    DecisionGraph,
    EvaluationError,
    FormatError,
    ReplayMismatch,
    ReverseGradient,
    Trace,
    directional_derivatives,
    run_case,
    score_traces,
    verify_trace,
)


def _input(identifier, name, kind="number"):
    return {"id": identifier, "op": "input", "name": name, "type": kind}


def _literal(identifier, value):
    return {"id": identifier, "op": "literal", "value": value}


def _op(identifier, operation, *args):
    return {"id": identifier, "op": operation, "args": list(args)}


def _quote_spec(gain, bias, cap, *, frozen_routes=False):
    outputs = {
        "quote": "settled",
        "quote_copy": "settled",
        "base": "base",
        "ceiling": "cap",
        "rate": "scale",
        "eligible": "eligible",
        "label": "label",
        "wins_without_cap": "below_cap",
    }
    base_selector = "member_route" if frozen_routes else "eligible"
    quote_selector = "quote_route" if frozen_routes else "below_cap"
    spec = {
        "schema": "decisiongraph.graph.v2",
        "outputs": outputs,
        "nodes": [
            _op("settled", "select", quote_selector, "unbounded", "cap"),
            _op("label", "select", "below_cap", "quoted_label", "capped_label"),
            _op("unbounded", "multiply", "base", "scale"),
            _op("base", "select", base_selector, "member_value", "retail_value"),
            _op("eligible", "both", "member", "has_inventory"),
            _op("has_inventory", "at_least", "units", "one"),
            _op("member_value", "add", "member_product", "bias"),
            _op("member_product", "multiply", "units", "gain"),
            _op("retail_value", "divide", "stock_difference", "denom"),
            _op("stock_difference", "subtract", "units", "credit"),
            _op("denom", "add", "one", "gain_squared"),
            _op("gain_squared", "multiply", "gain", "gain"),
            _op("scale", "add", "bias", "one"),
            _op("below_cap", "less_than", "unbounded", "cap"),
            _input(
                "units", "gain"
            ),  # The external and literal namespaces share a name.
            _input("credit", "credit"),
            _input("member", "member", "boolean"),
            _literal("gain", gain),
            _literal("bias", bias),
            _literal("cap", cap),
            _literal("one", 1),
            _literal("quoted_label", "quoted"),
            _literal("capped_label", "capped"),
        ],
    }
    if frozen_routes:
        spec["nodes"].extend([
            _input("member_route", "member_route", "boolean"),
            _input("quote_route", "quote_route", "boolean"),
        ])
    return spec


def _bind_routes(inputs, outputs):
    return {
        **inputs,
        "member_route": outputs["eligible"],
        "quote_route": outputs["wins_without_cap"],
    }


def _reference(inputs, gain, bias, cap):
    # Keep formulas in rational arithmetic independently of the graph product rules.
    quantity, credit, gain, bias, cap = map(
        Fraction, (inputs["gain"], inputs["credit"], gain, bias, cap)
    )
    eligible = inputs["member"] and quantity >= 1
    scale = 1 + bias
    if eligible:
        base = quantity * gain + bias
        db = [gain, Fraction(0), quantity, Fraction(1), Fraction(0)]
    else:
        divisor = 1 + gain**2
        base = (quantity - credit) / divisor
        db = [
            1 / divisor,
            -1 / divisor,
            -2 * gain * base / divisor,
            Fraction(0),
            Fraction(0),
        ]
    tentative = scale * base
    below = tentative < cap
    dq = [scale * slope for slope in db] if below else [Fraction(0)] * 4 + [Fraction(1)]
    if below:
        dq[3] += base
    outputs = {
        "quote": float(min(tentative, cap)),
        "quote_copy": float(min(tentative, cap)),
        "base": float(base),
        "ceiling": float(cap),
        "rate": float(scale),
        "eligible": eligible,
        "label": "quoted" if below else "capped",
        "wins_without_cap": below,
    }
    return outputs, {
        "base": db,
        "quote": dq,
        "quote_copy": dq,
        "ceiling": [0, 0, 0, 0, 1],
        "rate": [0, 0, 0, 1, 0],
    }


def _ordered_adjoint(row):
    return [
        row.inputs["gain"],
        row.inputs["credit"],
        *(row.literals[name] for name in ("gain", "bias", "cap")),
    ]


def _coefficient_batch():
    return [
        {"quote": 2.0, "quote_copy": -2.0},
        {
            "quote": -0.75,
            "quote_copy": 0.5,
            "base": 0.25,
            "ceiling": 0.125,
            "rate": -2.0,
        },
        {"ceiling": 1.0, "rate": -1.0},
    ]


@pytest.mark.parametrize(
    ("gain", "bias", "cap"),
    tuple(product((-2.0, 0.0, 0.5, 2.0), (-1.0, 0.0, 0.5), (-0.5, 1.0))),
)
def test_exact_oracle_for_typed_shared_graph_and_cached_mixed_adjoints(gain, bias, cap):
    graph = DecisionGraph.from_dict(_quote_spec(gain, bias, cap))
    frozen = DecisionGraph.from_dict(_quote_spec(gain, bias, cap, frozen_routes=True))
    plan = ReverseGradient(
        frozen, inputs=["gain", "credit"], literals=["gain", "bias", "cap"]
    )
    for quantity, credit, member in product((-1, 1, 2), (0, 2), (False, True)):
        inputs = {"gain": quantity, "credit": credit, "member": member}
        outputs, rows = _reference(inputs, gain, bias, cap)
        evaluated = graph.evaluate(inputs)
        for name, expected in outputs.items():
            value = evaluated.outputs[name]
            assert type(value) is type(expected), (inputs, name)
            assert value == (
                pytest.approx(expected, abs=1e-15)
                if isinstance(expected, float)
                else expected
            ), (inputs, name)

        frozen_inputs = _bind_routes(inputs, outputs)
        assert frozen.evaluate(frozen_inputs).outputs == evaluated.outputs
        compiled = plan.evaluate(frozen_inputs)
        assert compiled.branches["settled"] == (
            "unbounded" if outputs["wins_without_cap"] else "cap"
        )
        assert compiled.branches["base"] == (
            "member_value" if outputs["eligible"] else "retail_value"
        )
        for name, row in compiled.jacobian().items():
            assert _ordered_adjoint(row) == pytest.approx(
                [float(slope) for slope in rows[name]], abs=2e-15
            ), (inputs, name)

        weights_batch = _coefficient_batch()
        jets = directional_derivatives(
            frozen,
            frozen_inputs,
            input_directions={"gain": -0.5, "credit": 2.0},
            literal_directions={"gain": 0.25, "bias": -0.75, "cap": 1.0},
        )
        for weights, returned in zip(
            weights_batch, compiled.pullbacks(weights_batch), strict=True
        ):
            expected = [
                sum(
                    Fraction(weight) * rows[name][i] for name, weight in weights.items()
                )
                for i in range(5)
            ]
            values = _ordered_adjoint(returned)
            assert values == pytest.approx(
                [float(slope) for slope in expected], abs=2e-14
            )
            lhs = math.fsum(weights[name] * jets[name] for name in weights)
            rhs = math.fsum(
                slope * direction
                for slope, direction in zip(
                    values, (-0.5, 2, 0.25, -0.75, 1), strict=True
                )
            )
            assert lhs == pytest.approx(rhs, abs=2e-14)


@pytest.mark.parametrize(
    ("inputs", "literals"),
    [
        ({"gain": 3.0, "credit": 1.0, "member": False}, (1.25, 0.25, 4.0)),
        ({"gain": 3.0, "credit": -1.0, "member": True}, (0.5, -0.25, 4.0)),
        ({"gain": 0.75, "credit": -1.0, "member": True}, (-1.0, 0.25, -1.0)),
        ({"gain": 3.0, "credit": 1.0, "member": True}, (-1.0, 0.25, -4.0)),
    ],
    ids=["retail-uncapped", "member-uncapped", "retail-capped", "member-capped"],
)
def test_asymmetric_weights_match_independent_finite_differences(inputs, literals):
    spec = _quote_spec(*literals, frozen_routes=True)
    graph = DecisionGraph.from_dict(spec)
    plan = ReverseGradient(
        graph, inputs=("gain", "credit"), literals=("gain", "bias", "cap")
    )
    weights = _coefficient_batch()[1]
    output, _ = _reference(inputs, *literals)
    adjoint = _ordered_adjoint(
        plan.evaluate(_bind_routes(inputs, output)).pullback(weights)
    )
    points = [inputs["gain"], inputs["credit"], *literals]

    def score(point):
        quantities = {"gain": point[0], "credit": point[1], "member": inputs["member"]}
        outputs, _ = _reference(quantities, *point[2:])
        return math.fsum(weights[key] * outputs[key] for key in weights)

    estimates = []
    epsilon = 1e-5
    for index in range(len(points)):
        low, high = points.copy(), points.copy()
        low[index] -= epsilon
        high[index] += epsilon
        estimates.append((score(high) - score(low)) / (2 * epsilon))
    assert adjoint == pytest.approx(estimates, abs=2e-10)


@pytest.mark.parametrize("member", [True, False])
def test_live_discrete_quote_blocks_only_its_dependent_derivatives(member):
    graph = DecisionGraph.from_dict(_quote_spec(0.5, 0.0, 1.0))
    inputs = {"gain": 2.0, "credit": 0.0, "member": member}
    plan = ReverseGradient(
        graph, inputs=("gain", "credit"), literals=("gain", "bias", "cap")
    )
    result = plan.evaluate(inputs)
    assert result.branches["settled"] == "cap"
    assert _ordered_adjoint(result.pullback({"ceiling": 2.0, "rate": -0.5})) == [
        0,
        0,
        0,
        -0.5,
        2,
    ]
    with pytest.raises(
        FormatError, match=r"gradient-dependent branch condition.*'quote'"
    ):
        result.pullback({"quote": 1.0})


@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("location", ["output", "step"])
def test_trace_replay_preserves_signed_zero_without_changing_numerical_scoring(
    negative, location
):
    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            _input("units", "quantity"),
            _literal("ratio", -1 if negative else 1),
            _op("order", "multiply", "units", "ratio"),
        ],
        "outputs": {"quote": "order"},
    })
    case = Case.from_dict({
        "id": "empty-order",
        "inputs": {"quantity": 0},
        "expected": {"quote": 0},
    })
    trace = run_case(graph, case)
    raw = json.loads(json.dumps(trace.to_dict()))
    verify_trace(graph, Trace.from_dict(raw))
    expected = -0.0 if negative else 0.0
    assert math.copysign(1, raw["outputs"]["quote"]) == math.copysign(1, expected)
    if location == "output":
        raw["outputs"]["quote"] = -expected
        message = "output 'quote' differs"
    else:
        raw["steps"][-1]["value"] = -expected
        message = "step 'order' differs"
    changed = Trace.from_dict(raw)
    assert score_traces([changed]).output_accuracy == 1.0
    with pytest.raises(ReplayMismatch, match=message):
        verify_trace(graph, changed)


def test_declared_numeric_failure_is_loud_even_when_selector_would_choose_other_value():
    raw = _quote_spec(1e200, 0.0, 1.0)
    graph = DecisionGraph.from_dict(raw)
    plan = ReverseGradient(
        graph, inputs=("gain",), literals=("cap",), outputs=("ceiling",)
    )
    inputs = {"gain": 3, "credit": 1, "member": True}
    with pytest.raises(
        EvaluationError, match=r"node 'gain_squared' failed.*finite number"
    ):
        graph.evaluate(inputs)
    with pytest.raises(
        EvaluationError, match=r"node 'gain_squared' failed.*finite number"
    ):
        plan.evaluate(inputs)
    with pytest.raises(FormatError, match="finite"):
        DecisionGraph.from_dict(_quote_spec(math.inf, 0.0, 1.0))
