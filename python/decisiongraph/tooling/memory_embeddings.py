"""Fixed offline vectors and portable evidence for cosine memory retrieval."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from types import MappingProxyType

from decisiongraph.formats import document_hash, fields
from decisiongraph.values import FormatError, integer

from .protocol import (
    MAX_INITIAL_MESSAGES,
    MAX_MESSAGE_BYTES,
    bounded_text,
    digest,
    token,
)

_TABLE_SCHEMA = "decisiongraph.tool-memory-embeddings.v1"
_EVIDENCE_SCHEMA = "decisiongraph.tool-memory-embedding-evidence.v1"
_MAX_DIMENSIONS = 128
_MAX_COMPONENT = 32_767
_MAX_ROWS = 1024
MAX_COSINE_DENOMINATOR = (_MAX_DIMENSIONS * _MAX_COMPONENT**2) ** 2


def memory_input_fingerprint(inputs: Iterable[str]) -> str:
    """Bind a vector to the exact ordered user messages, excluding instructions."""
    if isinstance(inputs, str):
        raise FormatError("memory input fingerprint requires an array of user messages")
    messages = [
        bounded_text(item, "embedded user message", MAX_MESSAGE_BYTES, nonempty=True)
        for item in islice(inputs, MAX_INITIAL_MESSAGES + 1)
    ]
    if not 1 <= len(messages) <= MAX_INITIAL_MESSAGES:
        raise FormatError(
            f"embedded input must contain 1 to {MAX_INITIAL_MESSAGES} user messages"
        )
    return document_hash(messages)


@dataclass(frozen=True, slots=True)
class MemoryVector:
    input_fingerprint: str
    components: tuple[int, ...]

    @classmethod
    def from_dict(
        cls, raw: object, dimensions: int, *, evidence: bool = False
    ) -> MemoryVector:
        required = {"input_sha256", "vector"}
        if evidence:
            required.add("sha256")
        value = fields(raw, "memory vector", required=required)
        vector = value["vector"]
        if not isinstance(vector, list) or len(vector) != dimensions:
            raise FormatError("memory vector does not match encoder dimensions")
        result = cls(
            digest(value["input_sha256"], "memory vector input SHA-256"),
            tuple(
                integer(
                    item, "memory vector component", -_MAX_COMPONENT, _MAX_COMPONENT
                )
                for item in vector
            ),
        )
        if not any(result.components):
            raise FormatError("memory vectors must have nonzero norm")
        if (
            evidence
            and digest(value["sha256"], "memory vector SHA-256") != result.fingerprint
        ):
            raise FormatError("memory vector checksum differs")
        return result

    def positive_squared_cosine(self, other: MemoryVector) -> Fraction | None:
        dot = sum(
            left * right
            for left, right in zip(self.components, other.components, strict=True)
        )
        if dot <= 0:
            return None
        left_norm = sum(value * value for value in self.components)
        right_norm = sum(value * value for value in other.components)
        return Fraction(dot * dot, left_norm * right_norm)

    def to_dict(self) -> dict[str, object]:
        return {"input_sha256": self.input_fingerprint, "vector": list(self.components)}

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())

    def evidence(self) -> dict[str, object]:
        return {**self.to_dict(), "sha256": self.fingerprint}


def _vectors(
    raw: object, dimensions: int, maximum: int, *, evidence: bool = False
) -> Mapping[str, MemoryVector]:
    if not isinstance(raw, list) or len(raw) > maximum or (not evidence and not raw):
        raise FormatError(f"memory vectors must be an array of up to {maximum} entries")
    vectors: dict[str, MemoryVector] = {}
    for value in raw:
        vector = MemoryVector.from_dict(value, dimensions, evidence=evidence)
        if vector.input_fingerprint in vectors:
            raise FormatError("memory vector input hashes must be unique")
        vectors[vector.input_fingerprint] = vector
    return MappingProxyType(dict(sorted(vectors.items())))


@dataclass(frozen=True, slots=True)
class MemoryEmbeddingTable:
    """Bounded, content-addressed output of one caller-chosen fixed encoder."""

    model: str
    dimensions: int
    vectors: Mapping[str, MemoryVector]

    @classmethod
    def from_dict(cls, raw: object) -> MemoryEmbeddingTable:
        data = fields(
            raw,
            "memory embedding table",
            required={"schema", "model", "dimensions", "vectors"},
        )
        if data["schema"] != _TABLE_SCHEMA:
            raise FormatError(
                f"memory embedding table schema must be {_TABLE_SCHEMA!r}"
            )
        dimensions = integer(
            data["dimensions"], "memory encoder dimensions", 1, _MAX_DIMENSIONS
        )
        return cls(
            token(data["model"], "memory encoder identity"),
            dimensions,
            _vectors(data["vectors"], dimensions, _MAX_ROWS),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _TABLE_SCHEMA,
            "model": self.model,
            "dimensions": self.dimensions,
            "vectors": [vector.to_dict() for vector in self.vectors.values()],
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class MemoryEmbeddingEvidence:
    model: str
    dimensions: int
    table_fingerprint: str
    query: MemoryVector
    vectors: Mapping[str, MemoryVector]

    @classmethod
    def from_dict(cls, raw: object, maximum: int) -> MemoryEmbeddingEvidence:
        value = fields(
            raw,
            "memory embedding evidence",
            required={
                "schema",
                "model",
                "dimensions",
                "table_sha256",
                "query",
                "vectors",
            },
        )
        if value["schema"] != _EVIDENCE_SCHEMA:
            raise FormatError(
                f"memory embedding evidence schema must be {_EVIDENCE_SCHEMA!r}"
            )
        dimensions = integer(
            value["dimensions"], "memory encoder dimensions", 1, _MAX_DIMENSIONS
        )
        return cls(
            token(value["model"], "memory encoder identity"),
            dimensions,
            digest(value["table_sha256"], "memory embedding table SHA-256"),
            MemoryVector.from_dict(value["query"], dimensions, evidence=True),
            _vectors(value["vectors"], dimensions, maximum, evidence=True),
        )

    @classmethod
    def capture(
        cls, table: MemoryEmbeddingTable, query: MemoryVector, selected: Iterable[str]
    ) -> MemoryEmbeddingEvidence:
        return cls(
            table.model,
            table.dimensions,
            table.fingerprint,
            query,
            MappingProxyType({
                key: table.vectors[key] for key in sorted(set(selected))
            }),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _EVIDENCE_SCHEMA,
            "model": self.model,
            "dimensions": self.dimensions,
            "table_sha256": self.table_fingerprint,
            "query": self.query.evidence(),
            "vectors": [vector.evidence() for vector in self.vectors.values()],
        }
