import math
import sys
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.formats import decode, encode, fields
from decisiongraph.tooling.json_answer import JsonAnswerContract, JsonAnswerIssue
from decisiongraph.values import FormatError, number

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("raw", [b"1e999", b"-1e999", b'{"outer":[{"value":1e400}]}'])
def test_decode_rejects_numbers_outside_binary64_range(raw):
    with pytest.raises(FormatError, match="finite binary64 range"):
        decode(raw)


def test_finite_numbers_keep_normal_integer_subnormal_and_signed_zero_semantics():
    raw = b"[1.7976931348623157e308,4.9406564584124654e-324,1e-999,-1e-999]"
    values = decode(raw)
    assert values[0] == sys.float_info.max
    assert values[1] == math.ulp(0.0)
    assert values[2:] == [0.0, 0.0]
    assert math.copysign(1.0, values[2]) == 1.0
    assert math.copysign(1.0, values[3]) == -1.0
    assert encode(values) == "[1.7976931348623157e+308,5e-324,0.0,-0.0]"

    integer = 10**400
    assert decode(str(integer).encode("ascii")) == integer
    with pytest.raises(FormatError, match="value must be a finite number"):
        number(float("inf"), "value")


@pytest.mark.parametrize("raw", [b"NaN", b"Infinity", b"-Infinity"])
def test_decode_still_checks_non_json_constants(raw):
    with pytest.raises(FormatError, match="invalid JSON number"):
        decode(raw)


def test_decode_still_checks_duplicate_keys_with_finite_values():
    with pytest.raises(FormatError, match="duplicate JSON field 'value'"):
        decode(b'{"value":0.125,"value":0.25}')


def test_json_answer_diagnostics_keep_their_syntax_and_field_distinction():
    contract = JsonAnswerContract.from_dict({"value": 1}, {})
    out_of_range = contract.first_mismatch('{"value":1e999}')
    duplicate = contract.first_mismatch('{"value":1e999,"value":0}')
    assert out_of_range is not None
    assert out_of_range.issue is JsonAnswerIssue.INVALID_FIELDS
    assert duplicate is not None
    assert duplicate.issue is JsonAnswerIssue.INVALID_JSON
    with pytest.raises(FormatError, match="must be a finite number"):
        JsonAnswerContract.from_dict({"value": float("inf")}, {})


def test_policy_solve_keeps_existing_report_when_a_settings_exponent_overflows(
    tmp_path, capsys
):
    settings, report = tmp_path / "settings.json", tmp_path / "report.json"
    settings.write_bytes(b'{"schema":"decisiongraph.adaptive-policy.v2","max_depth":1e999}')
    report.write_bytes(b"previously published result\n")
    assert (
        main((
            "policy-solve",
            str(_EXAMPLES / "service.neural.uncertain.json"),
            str(settings),
            str(report),
        ))
        == 1
    )
    rejected = capsys.readouterr()
    assert "settings.json" in rejected.err
    assert "finite binary64 range" in rejected.err
    assert not rejected.out
    assert report.read_bytes() == b"previously published result\n"
    assert not list(tmp_path.glob(".decisiongraph-trace-*"))


def test_fields_fast_paths_keep_validation_messages():
    required = frozenset({"a", "b"})
    row = {"a": 1, "b": 2}
    assert fields(row, "row", required=required) is row
    with pytest.raises(FormatError, match="missing fields: b"):
        fields({"a": 1}, "row", required=required)
    with pytest.raises(FormatError, match="unknown fields: c"):
        fields({"a": 1, "b": 2, "c": 3}, "row", required=required)
    with pytest.raises(FormatError, match="unknown fields: c"):
        fields(
            {"a": 1, "c": 3},
            "row",
            required=frozenset({"a"}),
            optional=("b",),
        )
    with pytest.raises(FormatError, match="must be an object"):
        fields({1: 2}, "row", required=required)
