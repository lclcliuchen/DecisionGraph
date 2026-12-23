"""Summarize decision graph structure without evaluating it."""

from __future__ import annotations

from collections import Counter

from .decision import DecisionGraph


def summarize_graph(graph: DecisionGraph) -> dict[str, object]:
    """Return structural counts and input/output bindings for one graph."""
    if not isinstance(graph, DecisionGraph):
        raise TypeError("graph must be a DecisionGraph")
    operations = Counter(node.operation for node in graph._nodes)
    input_nodes = {
        node.input_name: node.name
        for node in graph._nodes
        if node.operation == "input"
    }
    return {
        "graph_sha256": graph.fingerprint,
        "nodes": len(graph._nodes),
        "operations": dict(sorted(operations.items())),
        "dependencies": sum(len(node.dependencies) for node in graph._nodes),
        "inputs": dict(graph.input_kinds),
        "input_nodes": dict(sorted(input_nodes.items())),
        "outputs": dict(graph.output_kinds),
        "output_nodes": dict(graph._outputs),
    }
