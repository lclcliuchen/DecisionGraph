import json
import math
from pathlib import Path

import pytest

from decisiongraph import (
    Case,
    DecisionGraph,
    EvaluationError,
    FormatError,
    ReplayMismatchError,
    search_literal_fits,
    verify_literal_fit_search,
)
from decisiongraph.cli import main

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _settings(*names):
    return {
        "schema": "decisiongraph.literal-fit.v2",
        "bounds": {name: {"lower": -10, "upper": 10} for name in names},
        "iterations": 8,
        "learning_rate": 0.5,
    }


def _sweep(**axes):
    return {"schema": "decisiongraph.sweep.v2", "literals": axes}


def _graph():
    return {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "input", "op": "input", "name": "x", "type": "number"},
            {"id": "linear", "op": "literal", "value": False},
            {"id": "gain", "op": "literal", "value": 1},
            {"id": "bias", "op": "literal", "value": 0},
            {"id": "square", "op": "multiply", "args": ["input", "input"]},
            {"id": "feature", "op": "select", "args": ["linear", "input", "square"]},
            {"id": "scale", "op": "multiply", "args": ["feature", "gain"]},
            {"id": "estimate", "op": "add", "args": ["scale", "bias"]},
        ],
        "outputs": {"estimate": "estimate"},
    }


def _case(name, expected, x=None):
    return Case.from_dict({
        "id": name,
        "inputs": {} if x is None else {"x": x},
        "expected": {"estimate": expected},
    })


def test_hybrid_fit_selects_a_regime_by_training_and_scores_frozen_holdout():
    training = [_case("train-left", -1, -1), _case("train-right", 5, 1)]
    holdout = [_case("held-left", -4, -2), _case("held-right", 8, 2)]
    args = _graph(), training, _settings("gain", "bias"), _sweep(linear=[True, False])
    report = search_literal_fits(*args, holdout=holdout)
    assert report.selected_index == 1
    baseline, selected = report.trials
    assert baseline.fixed == {"linear": False}
    assert selected.fixed == {"linear": True}
    assert [baseline.loss, selected.loss] == [9, 0]
    assert report.selected.selected.parameters == {"bias": 2, "gain": 3}
    assert report.holdout.baseline_loss == 56.25
    assert report.holdout.selected_loss == 0
    assert DecisionGraph.from_dict(report.selected.graph).evaluate({
        "x": 3
    }).outputs == {
        "estimate": 11,
    }
    assert verify_literal_fit_search(*args, report.to_dict(), holdout=holdout) == report

    reversed_holdout = [_case("held-left", 6.5, -2), _case("held-right", 6.5, 2)]
    different = search_literal_fits(*args, holdout=reversed_holdout)
    assert different.trials == report.trials
    assert different.selected.graph == report.selected.graph
    assert different.holdout.baseline_loss == 0
    assert different.holdout.selected_loss == 56.25
    with pytest.raises(ReplayMismatchError, match="inputs differ"):
        verify_literal_fit_search(*args, report.to_dict(), holdout=reversed_holdout)

    altered = report.to_dict()
    altered["selected_index"] = 0
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        verify_literal_fit_search(*args, altered, holdout=holdout)


def test_invalid_numeric_regime_is_reported_and_a_valid_alternative_can_win():
    graph = {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "domain", "op": "literal", "value": -1},
            {"id": "gain", "op": "literal", "value": 0},
            {"id": "log", "op": "log", "args": ["domain"]},
            {"id": "estimate", "op": "add", "args": ["gain", "log"]},
        ],
        "outputs": {"estimate": "estimate"},
    }
    training = [_case("train", 3)]
    holdout = [_case("held", 3)]
    report = search_literal_fits(
        graph, training, _settings("gain"), _sweep(domain=[1]), holdout=holdout
    )
    failed, selected = report.trials
    assert "log requires a positive input" in failed.error
    assert failed.loss is None
    assert selected.loss == 0
    assert report.holdout.baseline_loss is None
    assert report.holdout.selected_loss == 0
    with pytest.raises(EvaluationError, match="all literal fit variants failed"):
        search_literal_fits(graph, training, _settings("gain"), _sweep(domain=[-2]))


def test_search_rejects_overlap_and_excess_variants_and_keeps_the_baseline_on_ties():
    training = [_case("origin", 2, 0), _case("one", 5, 1)]
    graph = _graph()
    tied = search_literal_fits(
        graph, training, _settings("gain", "bias"), _sweep(linear=[True])
    )
    assert tied.trials[0].loss == tied.trials[1].loss
    assert tied.selected_index == 0
    with pytest.raises(FormatError, match="also appears in the fixed sweep"):
        search_literal_fits(graph, training, _settings("gain"), _sweep(gain=[2]))
    with pytest.raises(FormatError, match="exceeds 16 variants"):
        search_literal_fits(
            graph, training, _settings("gain"), _sweep(bias=list(range(17)))
        )


@pytest.mark.parametrize("selected_domain", [1, 3])
def test_holdout_domain_failure_keeps_the_frozen_choice(selected_domain):
    baseline_domain = 4 - selected_domain
    graph = {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "input", "op": "input", "name": "x", "type": "number"},
            {"id": "domain", "op": "literal", "value": baseline_domain},
            {"id": "gain", "op": "literal", "value": 0},
            {"id": "shift", "op": "add", "args": ["input", "domain"]},
            {"id": "log", "op": "log", "args": ["shift"]},
            {"id": "estimate", "op": "add", "args": ["gain", "log"]},
        ],
        "outputs": {"estimate": "estimate"},
    }
    training = [_case(f"train-{x}", math.log(x + selected_domain), x) for x in (0, 1)]
    args = graph, training, _settings("gain"), _sweep(domain=[selected_domain])
    heldout = [_case("held-below", 0, -2)]
    report = search_literal_fits(*args, holdout=heldout)
    assert report.selected_index == 1
    assert report.selected.selected.loss == 0
    if selected_domain == 1:
        assert report.holdout.selected_loss is None
        assert "positive input" in report.holdout.selected_error
        assert report.holdout.baseline_loss is not None
    else:
        assert report.holdout.baseline_loss is None
        assert "positive input" in report.holdout.baseline_error
        assert report.holdout.selected_loss == 0
    assert verify_literal_fit_search(*args, report.to_dict(), holdout=heldout) == report


def test_cli_exports_a_verified_fitted_regime_and_protects_sources(tmp_path, capsys):
    prefix = "calibration-regime"
    inputs = [
        _EXAMPLES / f"{prefix}{suffix}"
        for suffix in (
            ".graph.json",
            ".training.jsonl",
            ".literal-fit.json",
            ".sweep.json",
        )
    ]
    report = tmp_path / "search.json"
    selected = tmp_path / "selected.graph.json"
    holdout = _EXAMPLES / f"{prefix}.holdout.jsonl"
    args = [*map(str, (*inputs, report)), "--holdout", str(holdout)]
    assert main(["fit-literals-search", *args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["baseline_fitted_training_loss"] == 9
    assert summary["selected_fitted_training_loss"] == 0
    replay = ["replay-literal-fit-search", *args, "--graph-out"]
    original = inputs[0].read_bytes()
    assert main([*replay, str(inputs[0])]) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert inputs[0].read_bytes() == original
    assert main([*replay, str(selected)]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 2, **summary}
    assert DecisionGraph.load(selected).evaluate({"load_offset": 2}).outputs == {
        "latency_delta": 8,
    }
    original_report = json.loads(report.read_bytes())
    original_report["trials"][0]["training_loss"] = 0
    report.write_text(json.dumps(original_report), encoding="utf-8")
    fitted = selected.read_bytes()
    assert main([*replay, str(selected)]) == 1
    assert "differs from deterministic replay" in capsys.readouterr().err
    assert selected.read_bytes() == fitted
