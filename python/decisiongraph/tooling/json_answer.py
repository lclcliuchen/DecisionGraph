"""Check a native episode's final JSON answer against typed values."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from decisiongraph.experiment import _matches_expected
from decisiongraph.formats import _decode_json
from decisiongraph.values import FormatError, Value, kind_of, scalar_fields

from .output_expectations import EXACT_OUTPUT, OutputTolerance, parse_output_tolerances
from .protocol import MAX_MESSAGE_BYTES, bounded_text

_MAX_FIELDS = 32


class JsonAnswerIssue(StrEnum):
    MISSING_ANSWER = "missing_answer"
    INVALID_JSON = "invalid_json"
    INVALID_FIELDS = "invalid_fields"
    MISSING_FIELD = "missing_field"
    UNEXPECTED_FIELD = "unexpected_field"
    FIELD_TYPE = "field_type"
    FIELD_VALUE = "field_value"


@dataclass(frozen=True, slots=True)
class JsonAnswerMismatch:
    issue: JsonAnswerIssue
    field: str | None = None
    expected: Value | None = None
    observed: Value | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "issue": self.issue,
            "field": self.field,
            "expected": self.expected,
            "observed": self.observed,
        }


def _answer_fields(raw: object, label: str) -> Mapping[str, Value]:
    if not isinstance(raw, dict) or len(raw) > _MAX_FIELDS:
        raise FormatError(
            f"{label} must be an object with at most {_MAX_FIELDS} named scalar fields"
        )
    return scalar_fields(raw, label)


@dataclass(frozen=True, slots=True)
class JsonAnswerContract:
    """The required fields of a final JSON object and their numeric tolerances."""

    expected: Mapping[str, Value]
    tolerances: Mapping[str, OutputTolerance]
    allow_extra_fields: bool = False

    @classmethod
    def from_dict(
        cls, raw: object, tolerances: object, *, allow_extra_fields: object = False
    ) -> JsonAnswerContract:
        if not isinstance(allow_extra_fields, bool):
            raise FormatError("allow_extra_json_fields must be boolean")
        fields = _answer_fields(raw, "expected JSON answer")
        compact = json.dumps(dict(fields), ensure_ascii=False, separators=(",", ":"))
        bounded_text(compact, "expected JSON answer", MAX_MESSAGE_BYTES)
        return cls(
            fields,
            parse_output_tolerances(tolerances, fields, scope="JSON answer"),
            allow_extra_fields,
        )

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {"expected_json": dict(self.expected)}
        if self.tolerances:
            document["output_tolerances"] = {
                name: rule.to_dict() for name, rule in self.tolerances.items()
            }
        if self.allow_extra_fields:
            document["allow_extra_json_fields"] = True
        return document

    def first_mismatch(self, answer: str | None) -> JsonAnswerMismatch | None:
        if answer is None:
            return JsonAnswerMismatch(JsonAnswerIssue.MISSING_ANSWER)
        try:
            # Classify numeric range violations after checking JSON syntax and keys.
            value = _decode_json(answer.encode("utf-8"), parse_float=float)
        except (FormatError, UnicodeEncodeError):
            return JsonAnswerMismatch(JsonAnswerIssue.INVALID_JSON)
        try:
            actual = _answer_fields(value, "observed JSON answer")
        except FormatError:
            return JsonAnswerMismatch(JsonAnswerIssue.INVALID_FIELDS)
        return self._compare_fields(actual)

    def _compare_fields(self, actual: Mapping[str, Value]) -> JsonAnswerMismatch | None:
        expected_names = self.expected.keys()
        names = (
            expected_names
            if self.allow_extra_fields
            else expected_names | actual.keys()
        )
        for name in sorted(names):
            expected = self.expected.get(name)
            observed = actual.get(name)
            if expected is None:
                return JsonAnswerMismatch(
                    JsonAnswerIssue.UNEXPECTED_FIELD, name, None, observed
                )
            if observed is None:
                return JsonAnswerMismatch(JsonAnswerIssue.MISSING_FIELD, name, expected)
            if kind_of(expected) is not kind_of(observed):
                return JsonAnswerMismatch(
                    JsonAnswerIssue.FIELD_TYPE, name, expected, observed
                )
            tolerance = self.tolerances.get(name, EXACT_OUTPUT)
            if not _matches_expected(
                observed, expected, abs_tol=tolerance.abs_tol, rel_tol=tolerance.rel_tol
            ):
                return JsonAnswerMismatch(
                    JsonAnswerIssue.FIELD_VALUE, name, expected, observed
                )
        return None
