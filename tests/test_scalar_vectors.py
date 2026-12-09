"""Check typed scalar operations through replay, scoring and differentiation."""

import json
from pathlib import Path

import pytest

from decisiongraph import (
    Case,
    DecisionGraph,
    ReverseGradient,
    Trace,
    directional_derivatives,
    run_case,
    score_traces,
    verify_trace,
)

DATA = Path(__file__).with_name("scalar_vectors.jsonl")
VECTORS = [json.loads(line) for line in DATA.read_text("utf-8").splitlines()]
KINDS = {float: "number", int: "number", str: "label", bool: "boolean"}


def build_case(row):
    inputs = {f"x{i}": arg for i, arg in enumerate(row["args"])}
    nodes = [
        {"id": name, "op": "input", "name": name, "type": KINDS[type(value)]}
        for name, value in inputs.items()
    ]
    nodes.append({"id": "result", "op": row["op"], "args": list(inputs)})
    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": nodes,
        "outputs": {"answer": "result"},
    })
    case = Case.from_dict({
        "id": row["id"],
        "inputs": inputs,
        "expected": {"answer": row["expected"]},
    })
    return graph, case


@pytest.mark.parametrize("row", VECTORS, ids=lambda row: row["id"])
def test_scalar_trace(row):
    graph, case = build_case(row)
    record = json.dumps(run_case(graph, case).to_dict(), allow_nan=False)
    trace = Trace.from_dict(json.loads(record))
    verify_trace(graph, trace)
    score = score_traces([trace], rel_tol=2e-14)
    assert score.compared_outputs == score.matched_outputs == 1
    assert score.case_accuracy == 1.0


@pytest.mark.parametrize(
    "row", [r for r in VECTORS if "partials" in r], ids=lambda row: row["id"]
)
def test_scalar_partials(row):
    graph, case = build_case(row)
    plan = ReverseGradient(graph, inputs=list(case.inputs), outputs=["answer"])
    backward = plan.evaluate(case.inputs).pullback({"answer": 1.0})
    for index, expected in enumerate(row["partials"]):
        name = f"x{index}"
        forward = directional_derivatives(
            graph, case.inputs, input_directions={name: 1.0}
        )
        # A zero absolute tolerance keeps the tiny nonzero tails meaningful.
        reference = pytest.approx(expected, rel=2e-14, abs=0.0)
        assert backward.inputs[name] == reference
        assert forward["answer"] == reference
