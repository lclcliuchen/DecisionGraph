import json
import math
from copy import deepcopy
from pathlib import Path

import pytest

from decisiongraph import (
    DecisionGraph,
    EvaluationError,
    FormatError,
    GradientRequest,
    ReplayMismatch,
    ReverseGradient,
    directional_derivatives,
    evaluate_gradient,
    verify_gradient_report,
)
from decisiongraph.cli import main
from decisiongraph.composition import ModuleGraph
from decisiongraph.gradients import LiteralGradient

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ROUTING = EXAMPLES / "routing.gradient.graph.json"
REQUEST = EXAMPLES / "routing.gradient.request.json"


def _documents():
    return json.loads(ROUTING.read_text()), json.loads(REQUEST.read_text())


def _route_plan(graph):
    return ReverseGradient(
        graph, inputs=("queue", "load"), literals=("gain", "bias", "fallback")
    )


def _analytic(case):
    load = case["load"]
    queue = case["queue"]
    logistic = 1 / (1 + math.exp(-(1.5 * load + 0.25)))
    slope = logistic * (1 - logistic)
    confidence = {
        "inputs": {"load": 1.5 * slope, "queue": 0},
        "literals": {"bias": slope, "gain": load * slope, "fallback": 0},
    }
    priority = (
        {
            "inputs": {"load": 1.5 * logistic, "queue": 1},
            "literals": {"bias": logistic, "gain": load * logistic, "fallback": 0},
        }
        if case["urgent"]
        else {
            "inputs": {"load": 0, "queue": 0.75},
            "literals": {"bias": 0, "gain": 0, "fallback": queue},
        }
    )
    return {"confidence": confidence, "priority": priority}


def _weighted_score(graph, inputs, weights):
    evaluated = graph.evaluate(inputs).outputs
    return sum(weights[name] * evaluated[name] for name in weights)


@pytest.mark.parametrize("urgent", [True, False])
def test_mixed_vjp_jacobian_finite_difference_and_adjoint_identity(urgent):
    declaration, _ = _documents()
    graph = DecisionGraph.from_dict(declaration)
    case = {"load": 0.8, "queue": 0.2, "urgent": urgent}
    bound = _route_plan(graph).evaluate(case)
    analytic = _analytic(case)
    expected_branch = "immediate" if urgent else "deferred"
    assert bound.branches == {"selected": expected_branch}
    assert set(bound.outputs) == {"confidence", "priority"}
    for output, row in bound.jacobian().items():
        assert row.inputs == pytest.approx(analytic[output]["inputs"])
        assert row.literals == pytest.approx(analytic[output]["literals"])

    weights = {"priority": 0.5, "confidence": -2.0}
    directions = {"load": 0.3, "queue": -0.8}
    parameter_directions = {"gain": 0.2, "bias": -0.1, "fallback": 0.4}
    gradient, zero = bound.pullbacks([weights, {}])
    assert zero.inputs == {"load": 0, "queue": 0}
    assert zero.literals == {"bias": 0, "gain": 0, "fallback": 0}
    for index, values, expected in (
        ("inputs", directions, gradient.inputs),
        ("literals", parameter_directions, gradient.literals),
    ):
        assert expected == pytest.approx({
            name: sum(
                weights[output] * analytic[output][index][name] for output in weights
            )
            for name in values
        })

    forward = directional_derivatives(
        graph,
        case,
        input_directions=directions,
        literal_directions=parameter_directions,
    )
    dot_forward = sum(
        weights[name] * derivative for name, derivative in forward.items()
    )
    dot_reverse = sum(
        directions[name] * value for name, value in gradient.inputs.items()
    ) + sum(
        parameter_directions[name] * value for name, value in gradient.literals.items()
    )
    assert dot_forward == pytest.approx(dot_reverse, abs=1e-14)

    def perturbed(sign):
        perturbed_inputs = {
            **case,
            **{
                name: case[name] + sign * value * 1e-5
                for name, value in directions.items()
            },
        }
        adjusted = deepcopy(declaration)
        for node in adjusted["nodes"]:
            if node["id"] in parameter_directions:
                node["value"] += sign * parameter_directions[node["id"]] * 1e-5
        return _weighted_score(
            DecisionGraph.from_dict(adjusted), perturbed_inputs, weights
        )

    assert (perturbed(1) - perturbed(-1)) / 2e-5 == pytest.approx(
        dot_reverse, abs=2e-10
    )
    legacy = LiteralGradient(graph, parameter_directions).apply(
        graph.evaluate(case), weights
    )
    assert gradient.literals == legacy


def test_batched_report_evaluates_once_per_case(monkeypatch):
    declaration, raw_request = _documents()
    graph = DecisionGraph.from_dict(declaration)
    request = GradientRequest.from_dict(raw_request)
    old_evaluate = DecisionGraph.evaluate
    seen = []

    def observed(self, values):
        seen.append(values["urgent"])
        return old_evaluate(self, values)

    monkeypatch.setattr(DecisionGraph, "evaluate", observed)
    report = evaluate_gradient(graph, request)
    assert seen == [True, False]
    assert report.summary() == {"cases": 2, "weighted_pullbacks": 3, "jacobians": 2}
    assert [item.id for item in report.cases] == ["expedite", "defer"]
    assert verify_gradient_report(graph, request, report.to_dict()) == report
    assert seen == [True, False, True, False]


def test_compiled_plan_supports_shared_module_literals():
    module = ModuleGraph.load(EXAMPLES / "smooth.modules.json")
    inputs = {"left": 0.3, "right": -0.4}
    qualified = module.parameters
    plan = ReverseGradient(module.graph, inputs=inputs, literals=qualified.values())
    gradient = plan.apply(inputs, {"score": 0.6, "total": -0.1})
    legacy = module.gradients(inputs, {"score": 0.6, "total": -0.1})
    assert {
        name: gradient.literals[identifier] for name, identifier in qualified.items()
    } == legacy
    fingerprint = ReverseGradient(
        module.graph,
        inputs=reversed(tuple(inputs)),
        literals=reversed(tuple(qualified.values())),
    ).fingerprint
    assert fingerprint == plan.fingerprint


def _switch_graph():
    return DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "x", "op": "input", "name": "x", "type": "number"},
            {"id": "choose", "op": "input", "name": "choose", "type": "boolean"},
            {"id": "zero", "op": "literal", "value": 0},
            {"id": "threshold", "op": "at_least", "args": ["x", "zero"]},
            {"id": "dependent", "op": "select", "args": ["threshold", "x", "zero"]},
            {"id": "switch", "op": "select", "args": ["choose", "dependent", "x"]},
            {"id": "zeroed", "op": "multiply", "args": ["dependent", "zero"]},
        ],
        "outputs": {
            "plain": "x",
            "gated": "switch",
            "masked": "zeroed",
            "flag": "threshold",
        },
    })


def test_realized_branch_guard_skips_inactive_outputs_and_rejects_ties():
    graph = _switch_graph()
    plan = ReverseGradient(graph, inputs=["x"])
    inactive = plan.evaluate({"x": 0, "choose": False})
    assert inactive.outputs["gated"] == 0
    assert inactive.pullback({"gated": 1}).inputs == {"x": 1}
    tied = plan.evaluate({"x": 0, "choose": True})
    assert tied.branches == {"dependent": "x", "switch": "dependent"}
    assert tied.pullback({"gated": 0, "plain": 1}).inputs == {"x": 1}
    with pytest.raises(
        FormatError, match="gradient-dependent branch condition at node 'dependent'"
    ):
        tied.pullback({"gated": 1})
    with pytest.raises(FormatError, match="gradient-dependent branch condition"):
        tied.pullback({"masked": 1})
    with pytest.raises(FormatError, match="selected numeric graph output"):
        tied.pullback({"flag": 0})


def test_inactive_singular_arm_and_zero_weight_have_zero_gradient():
    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "x", "op": "input", "name": "coordinate", "type": "number"},
            {"id": "choose", "op": "input", "name": "choose", "type": "boolean"},
            {"id": "root", "op": "sqrt", "args": ["x"]},
            {"id": "choice", "op": "select", "args": ["choose", "root", "x"]},
        ],
        "outputs": {"choice": "choice"},
    })
    plan = ReverseGradient(graph, inputs=["coordinate"])
    assert plan.apply({"coordinate": 0, "choose": False}, {"choice": 1}).inputs == {
        "coordinate": 1
    }
    active = plan.evaluate({"coordinate": 0, "choose": True})
    assert active.pullback({"choice": 0}).inputs == {"coordinate": 0}
    with pytest.raises(EvaluationError, match="sqrt derivative is undefined at zero"):
        active.pullback({"choice": 1})


def test_alias_cotangents_accumulate_deterministically_and_reject_overflow():
    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "input", "op": "input", "name": "constant", "type": "number"},
            {"id": "constant", "op": "literal", "value": 3},
            {"id": "total", "op": "add", "args": ["input", "constant"]},
        ],
        "outputs": {"left": "total", "right": "total"},
    })
    bound = ReverseGradient(graph, inputs=["constant"], literals=["constant"]).evaluate({
        "constant": 2
    })
    assert bound.pullback({"right": -2, "left": 2}).to_dict() == {
        "inputs": {"constant": 0},
        "literals": {"constant": 0},
    }
    with pytest.raises(EvaluationError, match="non-finite gradient at node 'total'"):
        bound.pullback({"left": 1e308, "right": 1e308})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "3"])
def test_invalid_cotangent_values_are_rejected(value):
    graph = DecisionGraph.load(ROUTING)
    bound = _route_plan(graph).evaluate({"load": 1, "queue": 2, "urgent": True})
    with pytest.raises(FormatError, match=r"cotangent.*must be"):
        bound.pullback({"priority": value})


def test_invalid_axes_and_cotangent_shapes():
    graph = DecisionGraph.load(ROUTING)
    with pytest.raises(FormatError, match="must name a numeric graph input"):
        ReverseGradient(graph, inputs=["urgent"])
    with pytest.raises(FormatError, match="must be a numeric graph literal"):
        ReverseGradient(graph, literals=["normalized"])
    with pytest.raises(FormatError, match="must name a numeric graph output"):
        ReverseGradient(graph, outputs=["urgent"])
    with pytest.raises(FormatError, match="must be unique"):
        ReverseGradient(graph, inputs=["load", "load"])
    bound = _route_plan(graph).evaluate({"load": 1, "queue": 2, "urgent": False})
    with pytest.raises(FormatError, match="must be an object"):
        bound.pullback([("priority", 1)])
    with pytest.raises(FormatError, match="iterable of objects"):
        bound.pullbacks({"priority": 1})


def test_cli_report_replay_and_tamper(tmp_path, capsys):
    report = tmp_path / "reverse.json"
    arguments = tuple(map(str, (ROUTING, REQUEST, report)))
    assert main(("gradient", *arguments)) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["weighted_pullbacks"] == 3
    assert main(("replay-gradient", *arguments)) == 0
    assert json.loads(capsys.readouterr().out) == summary
    altered = json.loads(report.read_text())
    altered["cases"][0]["jacobian"]["priority"]["inputs"]["queue"] = 2
    report.write_text(json.dumps(altered))
    assert main(("replay-gradient", *arguments)) == 1
    assert "differs from deterministic replay" in capsys.readouterr().err


def test_gradient_request_rejects_duplicate_cases_and_oversize_work(monkeypatch):
    from decisiongraph import gradient_report

    declaration, raw = _documents()
    request = GradientRequest.from_dict(raw)
    raw["cases"][1]["id"] = raw["cases"][0]["id"]
    with pytest.raises(FormatError, match="case IDs must be unique"):
        GradientRequest.from_dict(raw)
    monkeypatch.setattr(gradient_report, "_MAX_GRADIENT_CELLS", 1)
    with pytest.raises(FormatError, match="exceeds 1 gradient cells"):
        evaluate_gradient(DecisionGraph.from_dict(declaration), request)


def test_report_is_bound_to_graph_and_case_weights():
    declaration, raw = _documents()
    graph = DecisionGraph.from_dict(declaration)
    request = GradientRequest.from_dict(raw)
    recorded = evaluate_gradient(graph, request).to_dict()
    raw["cases"][0]["cotangents"][0]["confidence"] = 0
    with pytest.raises(ReplayMismatch, match="differs from deterministic replay"):
        verify_gradient_report(graph, GradientRequest.from_dict(raw), recorded)
    for node in declaration["nodes"]:
        if node["id"] == "bias":
            node["value"] = 0.5
    with pytest.raises(ReplayMismatch, match="differs from deterministic replay"):
        verify_gradient_report(DecisionGraph.from_dict(declaration), request, recorded)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"schema": "wrong"}, "gradient request schema"),
        ({"inputs": "load"}, "must be an array"),
        ({"inputs": ["load", "load"]}, "must be unique"),
        ({"cases": []}, "needs 1 to"),
        ({"inputs": [], "literals": []}, "at least one differentiated"),
    ],
)
def test_gradient_report_request_validation(change, reason):
    _, raw = _documents()
    with pytest.raises(FormatError, match=reason):
        GradientRequest.from_dict({**raw, **change})


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"cotangents": {"priority": 1}}, "must be an array"),
        ({"cotangents": [[1]]}, "cotangent row must be an object"),
        ({"jacobian": 1}, "jacobian must be a boolean"),
        ({"jacobian": False, "cotangents": []}, "must request cotangents"),
    ],
)
def test_gradient_case_requires_well_formed_cotangents_or_jacobian(change, reason):
    _, raw = _documents()
    raw["cases"][0].update(change)
    with pytest.raises(FormatError, match=reason):
        GradientRequest.from_dict(raw)


def test_gradient_defaults_exclude_discrete_outputs_and_skip_unused_targets():
    declaration, raw = _documents()
    declaration["outputs"]["constant"] = "fallback"
    raw.pop("outputs")
    raw["literals"] = []
    raw["cases"] = [
        {**raw["cases"][0], "jacobian": False, "cotangents": [{"constant": 1}]}
    ]
    graph = DecisionGraph.from_dict(declaration)
    request = GradientRequest.from_dict(raw)
    report = evaluate_gradient(graph, request)
    assert "outputs" not in request.to_dict()
    assert set(report.cases[0].outputs) == {"confidence", "constant", "priority"}
    assert report.cases[0].pullbacks[0].inputs == {"load": 0, "queue": 0}
    assert report.cases[0].jacobian is None

    altered = report.to_dict()
    altered["cases"][0]["outputs"]["constant"] = float("nan")
    with pytest.raises(ReplayMismatch, match="not a finite JSON document"):
        verify_gradient_report(graph, request, altered)

    declaration["outputs"] = {"urgent": "urgent"}
    with pytest.raises(FormatError, match="numeric outputs"):
        evaluate_gradient(DecisionGraph.from_dict(declaration), request)


def test_gradient_apis_reject_strings_in_place_of_named_collections():
    graph = DecisionGraph.load(ROUTING)
    with pytest.raises(FormatError, match="iterable of names"):
        LiteralGradient(graph, "gain")
    with pytest.raises(FormatError, match="iterable of names"):
        ReverseGradient(graph, inputs="load")
    with pytest.raises(FormatError, match="iterable of names"):
        ReverseGradient(graph, outputs="priority")
    with pytest.raises(FormatError, match="directions must be objects"):
        directional_derivatives(
            graph, {"load": 0, "queue": 0, "urgent": True}, input_directions=["load"]
        )


def test_differentiated_axis_can_exist_only_in_the_inactive_arm():
    graph = DecisionGraph.load(ROUTING)
    plan = ReverseGradient(graph, inputs=["load"], outputs=["priority"])
    values = {"load": 0.8, "queue": 0.2, "urgent": False}
    assert plan.apply(values, {"priority": 1}).inputs == {"load": 0}
    assert plan.apply(
        {**values, "urgent": True}, {"priority": 1}
    ).inputs == pytest.approx({
        "load": 1.5 / (1 + math.exp(-1.45)),
    })
