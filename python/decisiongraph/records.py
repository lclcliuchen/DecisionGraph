"""Local experiment inputs and replay records."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol, TypeVar

from .decision import Evaluation, Step
from .formats import decode, encode, fields
from .values import (
    FormatError,
    Value,
    _is_name,
    identifier,
    kind_of,
    scalar,
    scalar_fields,
)

TRACE_SCHEMA = "decisiongraph.trace.v2"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CASE_FIELDS = frozenset({"id", "inputs"})
_CASE_OPTIONAL = frozenset({"expected"})
_CASE_KEYS = _CASE_FIELDS | _CASE_OPTIONAL
_TRACE_FIELDS = frozenset(
    {"schema", "graph_sha256", "case", "steps", "outputs"}
)
_STEP_FIELDS = frozenset({"node", "value"})


def record_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FormatError("id must be a nonempty string")
    return value


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    inputs: Mapping[str, Value]
    expected: Mapping[str, Value]

    @classmethod
    def from_dict(cls, value: object) -> Case:
        if not isinstance(value, dict) or not (
            "id" in value
            and "inputs" in value
            and (
                len(value) == 2
                or (len(value) == 3 and "expected" in value)
            )
        ):
            value = fields(
                value,
                "case",
                required=_CASE_FIELDS,
                optional=_CASE_OPTIONAL,
            )
        return cls(
            record_id(value["id"]),
            scalar_fields(value["inputs"], "inputs"),
            scalar_fields(value.get("expected", {}), "expected"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "inputs": dict(self.inputs),
            "expected": dict(self.expected),
        }


@dataclass(frozen=True, slots=True)
class Trace:
    graph_fingerprint: str
    case: Case
    evaluation: Evaluation

    @property
    def id(self) -> str:
        return self.case.id

    @classmethod
    def from_dict(cls, value: object) -> Trace:
        if not isinstance(value, dict) or value.keys() != _TRACE_FIELDS:
            value = fields(value, "trace", required=_TRACE_FIELDS)
        row = value
        if row["schema"] != TRACE_SCHEMA:
            raise FormatError(f"trace schema must be {TRACE_SCHEMA!r}")
        digest = row["graph_sha256"]
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise FormatError("graph_sha256 must be a lowercase SHA-256 digest")
        if not isinstance(row["steps"], list) or not row["steps"]:
            raise FormatError("steps must be a nonempty array")
        names: set[str] = set()
        steps: list[Step] = []
        append = steps.append
        add = names.add
        is_name = _is_name
        validate_name = identifier
        convert = scalar
        step_type = Step
        finite = math.isfinite
        for step in row["steps"]:
            if (
                not isinstance(step, dict)
                or len(step) != 2
                or "node" not in step
                or "value" not in step
            ):
                step = fields(step, "step", required=_STEP_FIELDS)
            raw_name = step["node"]
            if type(raw_name) is str and is_name(raw_name):
                name = raw_name
            else:
                name = validate_name(raw_name, "step.node")
            if name in names:
                raise FormatError(f"duplicate trace node {name!r}")
            add(name)
            value = step["value"]
            kind = type(value)
            if kind is float:
                if not finite(value):
                    value = convert(value, f"step.{name}")
            elif kind is int:
                try:
                    number = float(value)
                except OverflowError:
                    value = convert(value, f"step.{name}")
                else:
                    value = (
                        number
                        if finite(number)
                        else convert(value, f"step.{name}")
                    )
            elif kind is not bool and kind is not str:
                value = convert(value, f"step.{name}")
            append(step_type(name, value))
        outputs = scalar_fields(row["outputs"], "outputs")
        if not outputs:
            raise FormatError("outputs must be a nonempty object")
        case = Case.from_dict(row["case"])
        validate_expectations(case, outputs)
        return cls(digest, case, Evaluation(outputs, tuple(steps)))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": TRACE_SCHEMA,
            "graph_sha256": self.graph_fingerprint,
            "case": self.case.to_dict(),
            "outputs": dict(self.evaluation.outputs),
            "steps": [
                {"node": step.node, "value": step.value}
                for step in self.evaluation.steps
            ],
        }


def validate_expectations(case: Case, outputs: Mapping[str, Value]) -> None:
    for name, expected in case.expected.items():
        if name not in outputs:
            raise FormatError(f"expected output {name!r} is not present")
        actual = outputs[name]
        if type(actual) is not type(expected):
            kind = kind_of(actual)
            if kind != kind_of(expected):
                raise FormatError(
                    f"expected output {name!r} must have type {kind}"
                )


class _RecordIdentity(Protocol):
    @property
    def id(self) -> str: ...


class _TraceDocument(Protocol):
    def to_dict(self) -> dict[str, object]: ...


_Record = TypeVar("_Record", bound=_RecordIdentity)


def read_records(
    path: str | Path, parser: Callable[[object], _Record], *, id_label: str = "case"
) -> Iterator[tuple[int, _Record]]:
    identities: set[str] = set()
    with Path(path).open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = parser(decode(line))
                identity = row.id
            except FormatError as error:
                raise FormatError(f"{path}:{line_number}: {error}") from error
            if identity in identities:
                raise FormatError(
                    f"{path}:{line_number}: duplicate {id_label} ID {identity!r}"
                )
            identities.add(identity)
            yield line_number, row


def write_traces(path: str | Path, records: Iterable[_TraceDocument]) -> int:
    return _write_documents(path, (record.to_dict() for record in records))


def write_document(path: str | Path, document: dict[str, object]) -> None:
    """Atomically write a single JSON document."""
    _write_documents(path, (document,))


def _write_documents(path: str | Path, documents: Iterable[dict[str, object]]) -> int:
    destination = Path(path)
    temporary: Path | None = None
    count = 0
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=".decisiongraph-trace-",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            for document in documents:
                output.write(encode(document) + "\n")
                count += 1
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count
