import copy
import json
import math
from fractions import Fraction

import pytest

from decisiongraph import (
    Case,
    DecisionGraph,
    EvaluationError,
    FormatError,
    ReplayMismatchError,
    select_literal_fit,
    verify_literal_fit_selection,
)
from decisiongraph.cli import main


def _constant():
    return {
        "schema": "decisiongraph.graph.v2",
        "nodes": [{"id": "gain", "op": "literal", "value": 0}],
        "outputs": {"prediction": "gain"},
    }


def _logarithm():
    return {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "gain", "op": "literal", "value": 0},
            {"id": "x", "op": "input", "name": "x", "type": "number"},
            {"id": "sum", "op": "add", "args": ["gain", "x"]},
            {"id": "log", "op": "log", "args": ["sum"]},
        ],
        "outputs": {"prediction": "log"},
    }


def _settings(*, iterations=4, learning_rate=0.25):
    return {
        "schema": "decisiongraph.literal-fit.v2",
        "bounds": {"gain": {"lower": -16, "upper": 16}},
        "iterations": iterations,
        "learning_rate": learning_rate,
    }


def _case(identity, expected, **inputs):
    return Case.from_dict({
        "id": identity,
        "inputs": inputs,
        "expected": {"prediction": expected},
    })


def _mse(prediction, targets):
    return sum((prediction - Fraction(target)) ** 2 for target in targets) / len(
        targets
    )


def test_validation_selects_a_frozen_checkpoint_before_training_loss_bottoms_out():
    training = [_case("train-a", 7), _case("train-b", 9)]
    validation = [_case("valid-a", 3), _case("valid-b", 5)]
    holdout = [_case("test-a", 3.75), _case("test-b", 4.75)]
    args = _constant(), training, validation, _settings()
    fit = select_literal_fit(*args, holdout=holdout)
    steps = [8 * (1 - Fraction(1, 2**step)) for step in range(5)]
    assert [point.training.parameters["gain"] for point in fit.points] == steps
    assert [point.training.loss for point in fit.points] == [
        _mse(weight, (7, 9)) for weight in steps
    ]
    assert [point.validation.loss for point in fit.points] == [
        _mse(weight, (3, 5)) for weight in steps
    ]
    assert fit.selected_index == 1
    assert DecisionGraph.from_dict(fit.graph).evaluate({}).outputs == {"prediction": 4}
    assert fit.holdout.baseline.loss == _mse(steps[0], (3.75, 4.75))
    assert fit.holdout.training_final.loss == _mse(steps[-1], (3.75, 4.75))
    assert fit.holdout.selected.loss == _mse(steps[1], (3.75, 4.75))
    assert fit.holdout.selected.loss == 0.3125
    assert fit.summary()["metric"] == "mean_squared_error"
    assert verify_literal_fit_selection(*args, fit.to_dict(), holdout=holdout) == fit

    changed_holdout = [_case("test-a", 7), _case("test-b", 8)]
    changed = select_literal_fit(*args, holdout=changed_holdout)
    assert changed.points == fit.points
    assert changed.graph == fit.graph
    assert changed.holdout.training_final.loss < changed.holdout.selected.loss
    with pytest.raises(ReplayMismatchError, match="inputs differ"):
        verify_literal_fit_selection(*args, fit.to_dict(), holdout=changed_holdout)


def test_initial_checkpoint_wins_an_exact_validation_tie():
    graph = _constant()
    fit = select_literal_fit(
        graph, [_case("train", 8)], [_case("valid", 2)], _settings(iterations=2)
    )
    assert [point.validation.loss for point in fit.points] == [4, 4, 16]
    assert fit.selected_index == 0
    assert fit.graph == graph
    assert "holdout" not in fit.to_dict()
    assert "holdout" not in fit.summary()
    with_holdout = select_literal_fit(
        graph,
        [_case("train", 8)],
        [_case("valid", 2)],
        _settings(iterations=2),
        holdout=[_case("test", 1)],
    )
    assert with_holdout.holdout.selected.loss == with_holdout.holdout.baseline.loss == 1


def test_validation_patience_preserves_the_chosen_point_and_stops_training_work():
    args = (
        _constant(),
        [_case("train", 8)],
        [_case("validation", 4)],
        _settings(iterations=12),
    )
    holdout = [_case("test", 4.25)]
    complete = select_literal_fit(*args, holdout=holdout)
    early = select_literal_fit(*args, holdout=holdout, patience=1)
    assert early.stop_reason == "validation_patience"
    assert early.summary()["updates"] == 2 < complete.summary()["updates"]
    assert early.points == complete.points[:3]
    assert early.selected_index == complete.selected_index == 1
    assert early.graph == complete.graph
    assert early.holdout.selected == complete.holdout.selected
    assert early.summary()["validation_patience"] == 1
    saved = early.to_dict()
    assert (
        verify_literal_fit_selection(*args, saved, holdout=holdout, patience=1) == early
    )
    with pytest.raises(ReplayMismatchError, match="inputs differ"):
        verify_literal_fit_selection(*args, saved, holdout=holdout)


def test_validation_patience_waits_until_the_first_feasible_point():
    fit = select_literal_fit(
        _logarithm(),
        [_case("train", math.log(10), x=1)],
        [_case("validation", math.log(0.25), x=-0.5)],
        _settings(iterations=12, learning_rate=0.1),
        patience=1,
    )
    assert [point.validation.loss for point in fit.points[:2]] == [None, None]
    assert fit.selected_index == 2
    assert fit.selected.validation.loss < 0.02
    assert len(fit.points) == 4
    assert fit.stop_reason == "validation_patience"


def test_optimizer_completion_at_the_patience_boundary_keeps_its_stop_reason():
    fit = select_literal_fit(
        _constant(),
        [_case("train", 8)],
        [_case("validation", 4)],
        _settings(iterations=2),
        patience=1,
    )
    assert fit.selected_index == 1
    assert fit.stop_reason == "iteration_limit"


@pytest.mark.parametrize("value", [False, 0, 129, 1.5])
def test_patience_requires_a_supported_positive_update_count(value):
    with pytest.raises(FormatError, match="validation patience must be an integer"):
        select_literal_fit(
            _constant(),
            [_case("train", 4)],
            [_case("validation", 2)],
            _settings(),
            patience=value,
        )


def test_validation_omits_infeasible_points_and_keeps_holdout_errors_visible():
    graph = _logarithm()
    training = [_case("train", math.log(2), x=1)]
    validation = [_case("valid", math.log(0.5), x=-1)]
    holdout = [_case("test", 0, x=-16)]
    settings = _settings(iterations=3, learning_rate=1)
    fit = select_literal_fit(graph, training, validation, settings, holdout=holdout)
    assert fit.points[0].validation.loss is None
    assert "positive input" in fit.points[0].validation.error
    assert fit.selected_index > 0
    assert fit.selected.validation.loss is not None
    for result in (
        fit.holdout.baseline,
        fit.holdout.training_final,
        fit.holdout.selected,
    ):
        assert result.loss is None
        assert "positive input" in result.error
    assert (
        fit.to_dict()["points"][0]["validation"]["error"]
        == fit.points[0].validation.error
    )
    assert (
        verify_literal_fit_selection(
            graph, training, validation, settings, fit.to_dict(), holdout=holdout
        )
        == fit
    )
    with pytest.raises(EvaluationError, match="all literal fits failed validation"):
        select_literal_fit(graph, training, holdout, settings)


@pytest.mark.parametrize(
    ("train", "valid", "held", "name"),
    [
        ("same", "same", "held", "validation"),
        ("same", "valid", "same", "holdout"),
        ("train", "same", "same", "holdout"),
    ],
)
def test_fit_validation_rejects_overlap_between_any_two_cohorts(
    train, valid, held, name
):
    training = [_case(train, 8)]
    validation = [_case(valid, 4)]
    holdout = [_case(held, 4)]
    with pytest.raises(FormatError, match=rf"{name} overlaps"):
        select_literal_fit(
            _constant(), training, validation, _settings(), holdout=holdout
        )


def test_fit_validation_checks_data_shape_before_the_optimizer():
    invalid_training = [_case("train", 1, x="wrong type")]
    invalid_validation = [_case("valid", 0)]
    with pytest.raises(
        FormatError, match=r"validation case 'valid': missing inputs: x"
    ):
        select_literal_fit(
            _logarithm(), invalid_training, invalid_validation, _settings()
        )


def test_selection_replay_rejects_a_forged_score_and_nonfinite_wire_values():
    args = _constant(), [_case("train", 4)], [_case("valid", 2)], _settings()
    original = select_literal_fit(*args).to_dict()
    with pytest.raises(FormatError, match="literal fit selection schema"):
        verify_literal_fit_selection(*args, {**original, "schema": "legacy"})
    changed = copy.deepcopy(original)
    changed["points"][1]["validation"]["loss"] = 0.02
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        verify_literal_fit_selection(*args, changed)
    changed["points"][1]["validation"]["loss"] = math.nan
    with pytest.raises(ReplayMismatchError, match="not finite JSON"):
        verify_literal_fit_selection(*args, changed)


def test_cli_validation_replays_export_and_protects_all_cohorts(tmp_path, capsys):
    graph, train, validation, settings, report, holdout, fitted = (
        tmp_path / name
        for name in (
            "graph.json",
            "train.jsonl",
            "validation.jsonl",
            "settings.json",
            "report.json",
            "holdout.jsonl",
            "fitted.graph.json",
        )
    )
    graph.write_text(json.dumps(_constant()), encoding="utf-8")
    settings.write_text(json.dumps(_settings()), encoding="utf-8")
    for path, name, label in (
        (train, "train", 8),
        (validation, "valid", 4),
        (holdout, "holdout", 4.25),
    ):
        path.write_text(
            json.dumps(_case(name, label).to_dict()) + "\n", encoding="utf-8"
        )
    sources = [*map(str, (graph, train, validation, settings))]
    args = [*sources, str(report), "--holdout", str(holdout)]
    assert main(["fit-literals-select", *args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["selected_index"] == 1
    assert summary["holdout"]["selected"]["loss"] == 0.0625

    replay = ["replay-literal-fit-selection", *args, "--graph-out"]
    original = validation.read_bytes()
    assert main([*replay, str(validation)]) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert validation.read_bytes() == original
    assert main([*replay, str(fitted)]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 5, **summary}
    assert DecisionGraph.load(fitted).evaluate({}).outputs == {"prediction": 4}

    sealed = fitted.read_bytes()
    holdout.write_text(
        json.dumps(_case("holdout", 8).to_dict()) + "\n", encoding="utf-8"
    )
    assert main([*replay, str(fitted)]) == 1
    assert "inputs differ" in capsys.readouterr().err
    assert fitted.read_bytes() == sealed


def test_cli_patience_changes_the_receipt_and_replays_its_own_boundary(
    tmp_path, capsys
):
    graph, train, validation, settings, report = (
        tmp_path / name
        for name in (
            "graph.json",
            "train.jsonl",
            "validation.jsonl",
            "settings.json",
            "report.json",
        )
    )
    graph.write_text(json.dumps(_constant()), encoding="utf-8")
    settings.write_text(json.dumps(_settings()), encoding="utf-8")
    train.write_text(json.dumps(_case("train", 8).to_dict()) + "\n", encoding="utf-8")
    validation.write_text(
        json.dumps(_case("validation", 4).to_dict()) + "\n", encoding="utf-8"
    )
    args = list(map(str, (graph, train, validation, settings, report)))
    assert main(["fit-literals-select", *args, "--patience", "1"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["training_stop_reason"] == "validation_patience"
    assert summary["updates"] == 2
    original = report.read_bytes()
    assert main(["replay-literal-fit-selection", *args]) == 1
    assert "inputs differ" in capsys.readouterr().err
    replay = ["replay-literal-fit-selection", *args, "--patience", "1"]
    assert main(replay) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 3, **summary}
    assert report.read_bytes() == original
