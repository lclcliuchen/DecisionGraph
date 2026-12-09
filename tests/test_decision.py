import math
from dataclasses import replace
from functools import partial

import pytest

from decisiongraph import (
    DecisionGraph,
    EvaluationError,
    FormatError,
    Kind,
    ReverseGradient,
    decision,
    directional_derivatives,
)
from decisiongraph.formats import document_hash


def spec(nodes, output="result"):
    return {"schema": "decisiongraph.graph.v2", "nodes": nodes, "outputs": {"value": output}}


class TestDecisionGraph:
    def test_compile_forward_references_and_record_dependency_order(self):
        graph = DecisionGraph.from_dict(
            spec([
                {"id": "result", "op": "add", "args": ["number", "number"]},
                {"id": "number", "op": "input", "name": "x", "type": "number"},
            ])
        )
        assert graph.input_kinds == {"x": Kind.NUMBER}
        assert graph.output_kinds == {"value": Kind.NUMBER}
        evaluation = graph.evaluate({"x": 4})
        assert evaluation.outputs == {"value": 8.0}
        assert [(step.node, step.value) for step in evaluation.steps] == [
            ("number", 4.0),
            ("result", 8.0),
        ]

    def test_detects_unknown_nodes_and_cycles_before_evaluation(self, subtests):
        for dependency, message in (("missing", "unknown node"), ("result", "cycle")):
            with (
                subtests.test(dependency=dependency),
                pytest.raises(FormatError, match=message),
            ):
                DecisionGraph.from_dict(
                    spec([{"id": "result", "op": "negate", "args": [dependency]}])
                )

    def test_generic_operations_require_equal_branch_types(self):
        nodes = [
            {"id": "flag", "op": "literal", "value": True},
            {"id": "left", "op": "literal", "value": "label"},
            {"id": "right", "op": "literal", "value": 10},
            {"id": "result", "op": "select", "args": ["flag", "left", "right"]},
        ]
        with pytest.raises(FormatError, match="argument 3 expects label, got number"):
            DecisionGraph.from_dict(spec(nodes))

    def test_invalid_inputs_and_number_operations_report_the_cause(self, subtests):
        graph = DecisionGraph.from_dict(
            spec([
                {"id": "number", "op": "input", "name": "x", "type": "number"},
                {"id": "zero", "op": "literal", "value": 0},
                {"id": "result", "op": "divide", "args": ["number", "zero"]},
            ])
        )
        for case, message in (
            ({}, "missing inputs"),
            ({"x": 1, "other": 2}, "unknown inputs"),
            ({"x": True}, "expects number"),
            ({"x": 1}, "node 'result' failed"),
        ):
            with (
                subtests.test(case=case),
                pytest.raises(EvaluationError, match=message),
            ):
                graph.evaluate(case)
        with pytest.raises(FormatError, match="finite"):
            graph.evaluate({"x": math.inf})

    def test_instructions_can_only_name_pure_operations(self):
        with pytest.raises(FormatError, match="unknown operation"):
            DecisionGraph.from_dict(
                spec([{"id": "result", "op": "read_file", "args": []}])
            )

    def test_deep_graph_is_compiled_and_evaluated_iteratively(self):
        nodes = [{"id": "n0", "op": "literal", "value": False}]
        nodes.extend(
            {"id": f"n{index}", "op": "negate", "args": [f"n{index - 1}"]}
            for index in range(1, 2_001)
        )
        graph = DecisionGraph.from_dict(spec(list(reversed(nodes)), output="n2000"))
        result = graph.evaluate({})
        assert result.outputs["value"] is False
        assert len(result.steps) == 2_001


def test_shared_numeric_operations_preserve_the_trace_and_literal_gradients(
    monkeypatch,
):
    nodes = [
        {"id": "total", "op": "add", "args": ["left", "right"]},
        {"id": "input", "op": "input", "name": "x", "type": "number"},
        {"id": "gain", "op": "literal", "value": 1.5},
        {"id": "other_gain", "op": "literal", "value": 1.5},
        {"id": "first", "op": "exp", "args": ["input"]},
        {"id": "second", "op": "exp", "args": ["input"]},
        {"id": "left", "op": "multiply", "args": ["first", "gain"]},
        {"id": "right", "op": "multiply", "args": ["second", "gain"]},
        {"id": "independent", "op": "multiply", "args": ["first", "other_gain"]},
    ]
    declaration = {**spec(nodes), "outputs": {"total": "total", "other": "independent"}}
    graph = DecisionGraph.from_dict(declaration)
    used = []

    def record(operation, apply, *values):
        used.append(operation)
        return apply(*values)

    for operation in ("exp", "multiply"):
        original = decision._RULES[operation]
        monkeypatch.setitem(
            decision._RULES,
            operation,
            replace(original, apply=partial(record, operation, original.apply)),
        )

    case = {"x": 0}
    actual = graph.evaluate(case)
    assert graph.fingerprint == document_hash(declaration)
    assert actual.outputs == {"total": 3.0, "other": 1.5}
    assert [(step.node, step.value) for step in actual.steps] == [
        ("input", 0.0),
        ("gain", 1.5),
        ("other_gain", 1.5),
        ("first", 1.0),
        ("second", 1.0),
        ("left", 1.5),
        ("independent", 1.5),
        ("right", 1.5),
        ("total", 3.0),
    ]
    assert used == ["exp", "multiply", "multiply"]
    assert directional_derivatives(
        graph, case, literal_directions={"gain": 1, "other_gain": -1}
    ) == {"total": 2.0, "other": -1.0}
    reverse = ReverseGradient(graph, inputs=("x",), literals=("gain", "other_gain"))
    adjoints = reverse.evaluate(case).pullback({"total": 1, "other": -1})
    assert adjoints.inputs == {"x": 1.5}
    assert adjoints.literals == {"gain": 2.0, "other_gain": -1.0}


def test_repeated_expressions_keep_signed_zero_and_ordered_operands():
    nodes = [
        {"id": "negative_zero", "op": "literal", "value": -0.0},
        {"id": "positive_zero", "op": "literal", "value": 0.0},
        {"id": "unit", "op": "literal", "value": 1},
        {"id": "positive", "op": "multiply", "args": ["positive_zero", "unit"]},
        {"id": "negative", "op": "multiply", "args": ["negative_zero", "unit"]},
        {"id": "repeated", "op": "multiply", "args": ["negative_zero", "unit"]},
        {"id": "increment", "op": "subtract", "args": ["unit", "negative"]},
        {"id": "decrement", "op": "subtract", "args": ["negative", "unit"]},
    ]
    outputs = {
        name: name
        for name in ("positive", "negative", "repeated", "increment", "decrement")
    }
    actual = DecisionGraph.from_dict({**spec(nodes), "outputs": outputs}).evaluate({})
    assert math.copysign(1, actual.outputs["positive"]) == 1
    assert math.copysign(1, actual.outputs["negative"]) == -1
    assert math.copysign(1, actual.outputs["repeated"]) == -1
    assert actual.outputs["increment"] == 1
    assert actual.outputs["decrement"] == -1


@pytest.mark.parametrize(
    ("operation", "number", "message"),
    [
        ("multiply", 1e308, "result must be a finite number, boolean, or string"),
        ("divide", 0, "float division by zero"),
    ],
)
def test_duplicate_invalid_operation_keeps_the_first_node_error(
    operation, number, message
):
    args = ["x", "factor"] if operation == "multiply" else ["factor", "x"]
    graph = DecisionGraph.from_dict(
        spec([
            {"id": "x", "op": "input", "name": "x", "type": "number"},
            {"id": "factor", "op": "literal", "value": 2},
            {"id": "take_first", "op": "literal", "value": True},
            {"id": "first", "op": operation, "args": args},
            {"id": "second", "op": operation, "args": args},
            {
                "id": "result",
                "op": "select",
                "args": ["take_first", "factor", "second"],
            },
        ])
    )
    with pytest.raises(EvaluationError, match=f"node 'first' failed: .*{message}"):
        graph.evaluate({"x": number})
