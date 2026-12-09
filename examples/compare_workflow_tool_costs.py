"""Choose a local stock lookup with a typed per-tool cost objective."""

from __future__ import annotations

from pathlib import Path

from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import decode, encode
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    optimize_tool_workflows,
    verify_tool_workflow_optimization,
)


def _episode() -> ToolEpisode:
    path = Path(__file__).resolve().with_name("inventory.workflow-episode.json")
    document = decode(path.read_bytes())
    stock = next(tool for tool in document["tools"] if tool["name"] == "stock")
    document["tools"].append({**stock, "name": "cached_stock"})
    return ToolEpisode.from_dict(document)


def _workflow(tool: str) -> ToolWorkflow:
    return ToolWorkflow.from_dict({
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "lookup",
        "inputs": {"product": "label"},
        "steps": [
            {
                "id": "lookup",
                "tool": tool,
                "arguments": {"key": {"input": "product"}},
                "next": "ready",
                "on_error": "unavailable",
            },
            {
                "id": "ready",
                "answer": ["Stock ready."],
                "outputs": {"stock": {"result": "lookup"}},
            },
            {"id": "unavailable", "answer": ["Stock is unavailable."]},
        ],
    })


def _suite(label: str, product: str, units: int) -> ToolWorkflowSuite:
    return ToolWorkflowSuite.from_dict({
        "schema": "decisiongraph.tool-workflow-suite.v2",
        "id": label,
        "cases": [
            {
                "id": product,
                "inputs": {"product": product},
                "expected_outputs": {"stock": units},
                "expected_calls": [{"tool": "stock"}],
            }
        ],
    })


def _objective() -> DecisionGraph:
    return DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {
                "id": "outcome",
                "op": "input",
                "type": "boolean",
                "name": "outcome_matched",
            },
            {
                "id": "direct",
                "op": "input",
                "type": "number",
                "name": "tool_stock_calls",
            },
            {
                "id": "cache",
                "op": "input",
                "type": "number",
                "name": "tool_cached_stock_calls",
            },
            {"id": "direct_price", "op": "literal", "value": -2},
            {"id": "cache_price", "op": "literal", "value": -0.25},
            {"id": "direct_cost", "op": "multiply", "args": ["direct", "direct_price"]},
            {"id": "cache_cost", "op": "multiply", "args": ["cache", "cache_price"]},
            {"id": "value", "op": "add", "args": ["direct_cost", "cache_cost"]},
        ],
        "outputs": {"utility": "value", "eligible": "outcome"},
    })


def main() -> None:
    graph = _objective()
    arguments = (
        _episode(),
        _workflow("stock"),
        (_workflow("cached_stock"),),
        _suite("training-stock", "starter", 12),
        _suite("holdout-stock", "sensor", 6),
    )
    result = optimize_tool_workflows(graph, *arguments)
    validated = verify_tool_workflow_optimization(graph, *arguments, result.to_dict())
    print(encode(validated.summary()))


if __name__ == "__main__":
    main()
