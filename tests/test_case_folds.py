import copy
import json

import pytest

from decisiongraph import (
    Case,
    CaseFoldSettings,
    FormatError,
    ReplayMismatchError,
    partition_case_folds,
    verify_case_folds,
)
from decisiongraph.cli import main


def _settings(*group_by, folds=3, seed=0):
    return {
        "schema": "decisiongraph.case-fold-settings.v2",
        "group_by": list(group_by),
        "folds": folds,
        "seed": seed,
    }


def _case(identity, product, **labels):
    return Case.from_dict({
        "id": identity,
        "inputs": {"product": product},
        "expected": labels,
    })


def test_grouped_folds_are_disjoint_balanced_and_preserve_source_order():
    cases = [
        _case("a1", "starter", stock=12, available=True),
        _case("b1", "sensor", stock=6),
        _case("a2", "starter", available=False),
        _case("c1", "retired", stock=0),
        _case("b2", "sensor", available=True),
        _case("a3", "starter", stock=12),
        _case("d1", "missing", available=False),
    ]
    config = _settings("product", seed=11)
    folded = partition_case_folds(cases, config)
    assert sorted(folded.summary()["fold_cases"]) == [2, 2, 3]
    assert sorted(folded.summary()["fold_groups"]) == [1, 1, 2]
    seen = set()
    for index, fold in enumerate(folded.folds):
        train, validation = folded.split(index)
        assert validation == fold.cases
        validation_ids = {case.id for case in validation}
        assert not seen.intersection(validation_ids)
        assert {case.inputs["product"] for case in train}.isdisjoint(
            case.inputs["product"] for case in validation
        )
        assert validation == tuple(case for case in cases if case.id in validation_ids)
        assert train == tuple(case for case in cases if case.id not in validation_ids)
        assert set(fold.label_counts) == {"available", "stock"}
        seen.update(validation_ids)
    assert seen == {case.id for case in cases}
    assert verify_case_folds(iter(cases), config, folded.to_dict()) == folded

    reversed_data = partition_case_folds(reversed(cases), config)
    assert [row.group_fingerprints for row in reversed_data.folds] == [
        row.group_fingerprints for row in folded.folds
    ]
    assert reversed_data.summary()["source_sha256"] != folded.summary()["source_sha256"]


def test_group_types_are_distinct_and_both_numeric_zeros_share_a_fold():
    cases = [
        _case("zero-positive", 0.0, grade=True),
        _case("zero-negative", -0.0, grade=False),
        _case("one", 1, grade=True),
        _case("true", product=True, grade=False),
        _case("text-one", "1", grade=True),
    ]
    folded = partition_case_folds(cases, _settings("product", folds=4))
    assert all(len(fold.group_fingerprints) == 1 for fold in folded.folds)
    zero = next(fold for fold in folded.folds if len(fold.cases) == 2)
    assert [case.id for case in zero.cases] == ["zero-positive", "zero-negative"]


def test_fold_receipt_reports_an_output_with_zero_labels_and_binds_membership():
    cases = [
        _case("labeled", "known", stock=10, available=True),
        _case("unknown", "unrated", available=False),
    ]
    config = _settings("product", folds=2)
    partition = partition_case_folds(cases, config)
    unknown = next(fold for fold in partition.folds if fold.cases[0].id == "unknown")
    assert unknown.label_counts == {"available": 1, "stock": 0}
    document = partition.to_dict()
    forged = copy.deepcopy(document)
    forged["folds"][0]["case_ids"], forged["folds"][1]["case_ids"] = (
        forged["folds"][1]["case_ids"],
        forged["folds"][0]["case_ids"],
    )
    with pytest.raises(
        ReplayMismatchError, match="differs from deterministic partition"
    ):
        verify_case_folds(cases, config, forged)
    changed_source = [_case("labeled", "known", stock=11, available=True), cases[1]]
    with pytest.raises(ReplayMismatchError, match="source differs"):
        verify_case_folds(changed_source, config, document)
    with pytest.raises(FormatError, match="validation fold index"):
        partition.split(2)


def test_seed_changes_hashed_ties_without_affecting_group_integrity():
    cases = [_case(str(index), f"product-{index}", score=1) for index in range(9)]
    settings = _settings("product", folds=3, seed=3)
    first = partition_case_folds(cases, settings)
    second = partition_case_folds(cases, {**settings, "seed": 4})
    assert first.summary()["fold_cases"] == second.summary()["fold_cases"] == [3, 3, 3]
    assert [row.group_fingerprints for row in first.folds] != [
        row.group_fingerprints for row in second.folds
    ]
    assert CaseFoldSettings.from_dict(first.settings.to_dict()) == first.settings


@pytest.mark.parametrize(
    ("cases", "config", "message"),
    [
        (
            [_case("same", "a"), _case("same", "b")],
            _settings("product"),
            "duplicate case IDs",
        ),
        (
            [_case("first", "a"), _case("second", "a")],
            _settings("product"),
            "distinct input groups",
        ),
        (
            [_case("first", "a"), _case("second", "b")],
            _settings("account"),
            "lacks grouping input",
        ),
        (
            [_case("first", "a"), _case("second", "b")],
            _settings("product", "product"),
            "fields must be unique",
        ),
    ],
)
def test_bad_fold_structure_is_rejected(cases, config, message):
    with pytest.raises(FormatError, match=message):
        partition_case_folds(cases, config)


def test_case_fold_input_iterator_is_bounded():
    reads = 0

    def more_cases():
        nonlocal reads
        for index in range(1000):
            reads += 1
            yield _case(str(index), str(index))

    with pytest.raises(FormatError, match="case folds exceed 128 cases"):
        partition_case_folds(more_cases(), _settings("product"))
    assert reads == 129


def test_case_fold_cli_exports_ordered_native_cohorts_and_protects_their_source(
    tmp_path, capsys
):
    dataset, settings, report, training, validation = (
        tmp_path / name
        for name in (
            "cases.jsonl",
            "settings.json",
            "report.json",
            "train.jsonl",
            "validation.jsonl",
        )
    )
    rows = [
        _case("a1", "starter", target=1),
        _case("b1", "sensor", target=2),
        _case("a2", "starter", target=3),
        _case("c1", "missing", target=4),
    ]
    dataset.write_text(
        "".join(json.dumps(case.to_dict()) + "\n" for case in rows), encoding="utf-8"
    )
    settings.write_text(json.dumps(_settings("product", folds=2)), encoding="utf-8")
    originals = list(map(str, (dataset, settings, report)))
    assert main(["case-folds", *originals]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert main(["replay-case-folds", *originals]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 2, **summary}

    export = ["case-fold-export", *originals, "0"]
    alias = tmp_path / "alias.jsonl"
    alias.hardlink_to(dataset)
    assert main([*export, "training", str(alias)]) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert main([*export, "training", str(training)]) == 0
    assert main([*export, "validation", str(validation)]) == 0
    train_rows, valid_rows = (
        [json.loads(line) for line in path.read_bytes().splitlines()]
        for path in (training, validation)
    )
    assert {row["inputs"]["product"] for row in train_rows}.isdisjoint(
        row["inputs"]["product"] for row in valid_rows
    )
    assert len(train_rows) + len(valid_rows) == len(rows)
    original = validation.read_bytes()
    dataset.write_bytes(
        dataset.read_bytes().replace(b'"target": 4.0', b'"target": 5.0')
    )
    assert main([*export, "validation", str(validation)]) == 1
    assert "case fold source differs" in capsys.readouterr().err
    assert validation.read_bytes() == original
