import math

import pytest

from ldp import DecisionGraph, EvaluationError, FormatError, Kind


def spec(nodes, output="result"):
    return {"schema": "ldp.graph.v2", "nodes": nodes, "outputs": {"value": output}}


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
