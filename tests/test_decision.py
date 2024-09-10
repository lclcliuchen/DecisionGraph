import math
import unittest

from ldp import DecisionGraph, EvaluationError, FormatError, Kind


def spec(nodes, output="result"):
    return {"schema": "ldp.graph.v2", "nodes": nodes, "outputs": {"value": output}}


class DecisionGraphTests(unittest.TestCase):
    def test_compile_forward_references_and_record_dependency_order(self):
        graph = DecisionGraph.from_dict(
            spec([
                {"id": "result", "op": "add", "args": ["number", "number"]},
                {"id": "number", "op": "input", "name": "x", "type": "number"},
            ])
        )
        self.assertEqual(graph.input_kinds, {"x": Kind.NUMBER})
        self.assertEqual(graph.output_kinds, {"value": Kind.NUMBER})
        evaluation = graph.evaluate({"x": 4})
        self.assertEqual(evaluation.outputs, {"value": 8.0})
        self.assertEqual(
            [(step.node, step.value) for step in evaluation.steps],
            [
                ("number", 4.0),
                ("result", 8.0),
            ],
        )

    def test_detects_unknown_nodes_and_cycles_before_evaluation(self):
        for dependency, message in (("missing", "unknown node"), ("result", "cycle")):
            with self.subTest(dependency=dependency):
                with self.assertRaisesRegex(FormatError, message):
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
        with self.assertRaisesRegex(
            FormatError, "argument 3 expects label, got number"
        ):
            DecisionGraph.from_dict(spec(nodes))

    def test_invalid_inputs_and_number_operations_report_the_cause(self):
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
            with self.subTest(case=case):
                with self.assertRaisesRegex(EvaluationError, message):
                    graph.evaluate(case)
        with self.assertRaisesRegex(FormatError, "finite"):
            graph.evaluate({"x": math.inf})

    def test_instructions_can_only_name_pure_operations(self):
        with self.assertRaisesRegex(FormatError, "unknown operation"):
            DecisionGraph.from_dict(
                spec([{"id": "result", "op": "read_file", "args": []}])
            )

    def test_deep_graph_is_compiled_and_evaluated_iteratively(self):
        nodes = [{"id": "n0", "op": "literal", "value": False}]
        for index in range(1, 2_001):
            nodes.append({"id": f"n{index}", "op": "negate", "args": [f"n{index - 1}"]})
        graph = DecisionGraph.from_dict(spec(list(reversed(nodes)), output="n2000"))
        result = graph.evaluate({})
        self.assertIs(result.outputs["value"], False)
        self.assertEqual(len(result.steps), 2_001)
