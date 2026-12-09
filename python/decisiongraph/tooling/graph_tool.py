"""Bind a portable scalar decision graph to a typed local tool."""

from __future__ import annotations

from dataclasses import dataclass

from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import decode, document_hash, encode, fields
from decisiongraph.values import FormatError, Kind, Value, identifier, kind_of, scalar_fields

from .protocol import bounded_text

_MAX_NODES = 128
_MAX_GRAPH_BYTES = 64 * 1024
_MAX_DESCRIPTION_BYTES = 1024
_INPUT_TYPES = {Kind.NUMBER: "number", Kind.BOOLEAN: "boolean", Kind.LABEL: "string"}


@dataclass(frozen=True, slots=True)
class GraphTool:
    graph: DecisionGraph
    output: str
    description: str
    source: bytes

    @classmethod
    def compile(cls, source: object, output: object, description: object) -> GraphTool:
        document = fields(source, "tool graph", required={"schema", "nodes", "outputs"})
        nodes = document["nodes"]
        if not isinstance(nodes, list) or not 1 <= len(nodes) <= _MAX_NODES:
            raise FormatError(f"tool graph must have 1 to {_MAX_NODES} nodes")
        selected = identifier(output, "tool graph output")
        summary = bounded_text(
            description, "tool graph description", _MAX_DESCRIPTION_BYTES, nonempty=True
        )
        graph = DecisionGraph.from_dict(document)
        if selected not in graph.output_kinds:
            raise FormatError(f"tool graph does not declare output {selected!r}")
        encoded = encode(document).encode("ascii")
        if len(encoded) > _MAX_GRAPH_BYTES:
            raise FormatError(f"tool graph exceeds {_MAX_GRAPH_BYTES:,} bytes")
        return cls(graph, selected, summary, encoded)

    @property
    def fingerprint(self) -> str:
        return document_hash({
            "graph_sha256": self.graph.fingerprint,
            "output": self.output,
        })

    def to_dict(self) -> dict[str, object]:
        return {
            "graph": decode(self.source),
            "output": self.output,
            "description": self.description,
        }

    def parameters(self) -> dict[str, dict[str, str]]:
        return {
            name: {"type": _INPUT_TYPES[kind]}
            for name, kind in self.graph.input_kinds.items()
        }

    def evaluate(self, raw: object) -> Value:
        values = scalar_fields(
            fields(raw, "tool graph arguments", required=set(self.graph.input_kinds)),
            "tool graph arguments",
        )
        for name, kind in self.graph.input_kinds.items():
            if kind_of(values[name]) is not kind:
                raise FormatError(f"tool graph argument {name!r} expects {kind}")
        return self.graph.evaluate(values).outputs[self.output]
