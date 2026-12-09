import math
from fractions import Fraction

import pytest

from decisiongraph import (
    Case,
    FormatError,
    LiteralFitCheckpoint,
    complete_literal_fit,
    fit_literals,
    iter_literal_fit,
    search_literal_fits,
    select_literal_fit,
    verify_literal_fit,
    verify_literal_fit_search,
    verify_literal_fit_selection,
)


def _graph(*, direction=1):
    return {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "offset", "op": "literal", "value": 0},
            {"id": "direction", "op": "literal", "value": direction},
            {"id": "signed", "op": "multiply", "args": ["offset", "direction"]},
        ],
        "outputs": {"cost": "offset", "success": "signed", "extra": "offset"},
    }


def _settings(cost_weight=2, success_weight=1, *, cost_kind="mean_squared_error"):
    cost = {"kind": cost_kind}
    if cost_kind == "huber":
        cost["delta"] = 1
    return {
        "schema": "decisiongraph.literal-fit.v2",
        "bounds": {"offset": {"lower": -8, "upper": 8}},
        "iterations": 4,
        "learning_rate": 0.25,
        "loss": {
            "kind": "weighted_outputs",
            "outputs": {
                "cost": {"loss": cost, "weight": cost_weight},
                "success": {
                    "loss": {"kind": "binary_log_loss"},
                    "weight": success_weight,
                },
            },
        },
    }


def _case(case_id, **targets):
    return Case.from_dict({"id": case_id, "inputs": {}, "expected": targets})


def _training():
    return [
        _case("a", cost=4, success=True),
        _case("b", cost=0),
        _case("c", cost=1),
    ]


def _oracle(cases, offset):
    cost = [row.expected["cost"] for row in cases if "cost" in row.expected]
    success = [row.expected["success"] for row in cases if "success" in row.expected]
    squared_loss = math.fsum((offset - label) ** 2 for label in cost) / len(cost)
    probability = 1 / (1 + math.exp(-offset))
    binary_loss = -math.fsum(
        label * math.log(probability) + (1 - label) * math.log1p(-probability)
        for label in success
    ) / len(success)
    squared_gradient = 2 * (offset - math.fsum(cost) / len(cost))
    binary_gradient = probability - math.fsum(success) / len(success)
    return (2 * squared_loss + binary_loss) / 3, (
        2 * squared_gradient + binary_gradient
    ) / 3


def test_weighted_fit_uses_per_output_normalization_across_partial_labels():
    training = _training()
    holdout = [_case("held-cost", cost=1), _case("held-success", success=False)]
    args = _graph(), training, _settings()
    fitted = fit_literals(*args, holdout=holdout)
    table = fitted.baseline.to_dict()["output_losses"]
    assert fitted.training_labels == 4
    assert table["cost"] == {
        "metric": "mean_squared_error",
        "labels": 3,
        "mean_loss": 17 / 3,
        "weight": 2.0,
        "normalized_weight": {"numerator": 2, "denominator": 3},
        "weighted_loss": pytest.approx(Fraction(34, 9)),
    }
    assert table["success"]["labels"] == 1
    assert table["success"]["normalized_weight"] == {"numerator": 1, "denominator": 3}
    assert fitted.baseline.gradient["offset"] == pytest.approx(Fraction(-43, 18))
    assert fitted.baseline.loss == pytest.approx((34 / 3 + math.log(2)) / 3)
    for point in (fitted.baseline, *fitted.updates):
        loss, gradient = _oracle(training, point.parameters["offset"])
        assert point.loss == pytest.approx(loss, abs=1e-14)
        assert point.gradient["offset"] == pytest.approx(gradient, abs=1e-14)
    assert fitted.selected.loss < fitted.baseline.loss
    held = fitted.holdout.to_dict()
    assert held["output_losses"]["cost"]["labels"] == 1
    assert held["output_losses"]["success"]["labels"] == 1
    loss, _gradient = _oracle(holdout, fitted.selected.parameters["offset"])
    assert fitted.holdout.selected_loss == pytest.approx(loss, abs=1e-14)
    assert verify_literal_fit(*args, fitted.to_dict(), holdout=holdout) == fitted


def test_weight_extremes_keep_exact_ratios_and_finite_combined_losses():
    data = [_case("mixed", cost=1e150, success=0.5)]
    equal = fit_literals(_graph(), data, _settings(1e308, 1e308))
    details = equal.baseline.to_dict()["output_losses"]
    assert details["cost"]["normalized_weight"] == {"numerator": 1, "denominator": 2}
    assert equal.baseline.loss == pytest.approx(5e299, rel=1e-14)

    graph = _graph()
    graph["nodes"].append({"id": "certain", "op": "literal", "value": 1000})
    graph["outputs"]["success"] = "certain"
    tiny = fit_literals(
        graph, [_case("certain", cost=1e150, success=True)], _settings(1e-300, 1e200)
    )
    table = tiny.baseline.to_dict()["output_losses"]
    ratio = Fraction(**table["cost"]["normalized_weight"])
    assert ratio > 0
    assert float(ratio) == 0
    assert tiny.baseline.loss == pytest.approx(1e-200, rel=1e-14, abs=0)
    assert tiny.baseline.loss == table["cost"]["weighted_loss"]


def test_tiny_weighted_seed_keeps_representable_graph_gradient_and_update():
    graph = _graph()
    graph["nodes"].extend([
        {"id": "scale", "op": "literal", "value": 1e308},
        {"id": "scaled", "op": "multiply", "args": ["offset", "scale"]},
        {"id": "certain", "op": "literal", "value": 1000},
    ])
    graph["outputs"].update(cost="scaled", success="certain")
    config = _settings(1e-300, 1e200)
    config["learning_rate"] = 5e-117
    data = [_case("weighted", cost=1e150, success=True)]
    fitted = fit_literals(graph, data, config)
    ratio = Fraction(1e-300) / (Fraction(1e-300) + Fraction(1e200))
    seed = -2 * Fraction(1e150) * ratio
    assert float(seed) == 0
    gradient = float(seed * Fraction(1e308))
    assert fitted.baseline.gradient["offset"] == pytest.approx(
        gradient, rel=1e-14, abs=0
    )
    assert fitted.updates
    assert fitted.selected.parameters["offset"] == pytest.approx(
        1e-158, rel=1e-14, abs=0
    )
    assert fitted.selected.loss < 1e-224
    assert verify_literal_fit(graph, data, config, fitted.to_dict()) == fitted


def test_selection_and_resume_measure_the_same_weighted_objective():
    graph, training, config = _graph(), _training(), _settings()
    validation = [
        _case("validation", cost=1, success=True),
        _case("another-grade", success=0.75),
    ]
    holdout = [_case("held-cost", cost=1), _case("held-grade", success=True)]
    validated = select_literal_fit(graph, training, validation, config, holdout=holdout)
    for row in validated.points:
        loss, _gradient = _oracle(validation, row.training.parameters["offset"])
        assert row.validation.loss == pytest.approx(loss, abs=1e-14)
        assert row.validation.outputs["cost"].count == 1
        assert row.validation.outputs["success"].count == 2
    validate_receipt = verify_literal_fit_selection(
        graph, training, validation, config, validated.to_dict(), holdout=holdout
    )
    assert validate_receipt == validated
    assert validated.holdout.selected.outputs["success"].count == 1

    prefix = list(iter_literal_fit(graph, training, config, max_new_updates=2))[-1]
    assert prefix.metric == "weighted_output_loss"
    restored = LiteralFitCheckpoint.from_dict(prefix.to_dict())
    resumed = list(
        iter_literal_fit(graph, training, config, resume=restored, max_new_updates=2)
    )[-1]
    final = complete_literal_fit(graph, training, config, resumed, holdout=holdout)
    assert final == fit_literals(graph, training, config, holdout=holdout)
    assert final.selected == validated.points[-1].training


def test_fixed_regime_search_reuses_weighted_training_and_holdout_metrics():
    graph = _graph(direction=-1)
    training = _training()
    holdout = [_case("held", cost=2, success=True)]
    settings = _settings(cost_kind="huber")
    sweep = {"schema": "decisiongraph.sweep.v2", "literals": {"direction": [1]}}
    args = graph, training, settings, sweep
    fitted = search_literal_fits(*args, holdout=holdout)
    assert fitted.selected_index == 1
    assert fitted.trials[1].loss < fitted.trials[0].loss
    assert fitted.trials[1].output_losses["cost"].output.loss.metric == "huber_loss"
    breakdown = fitted.holdout.to_dict()["output_losses"]
    assert breakdown["success"]["labels"] == 1
    assert fitted.holdout.selected_loss < fitted.holdout.baseline_loss
    assert verify_literal_fit_search(*args, fitted.to_dict(), holdout=holdout) == fitted


@pytest.mark.parametrize("weight", [0, -1, False, math.inf])
def test_weighted_fit_rejects_invalid_weights(weight):
    with pytest.raises(FormatError, match="fit weight for 'cost'"):
        fit_literals(_graph(), _training(), _settings(weight, 1))


def test_weighted_fit_requires_distinct_declared_output_labels_in_each_cohort():
    graph, config = _graph(), _settings()
    with pytest.raises(
        FormatError, match="training requires labels for weighted output 'success'"
    ):
        fit_literals(graph, [_case("incomplete-training", cost=1)], config)
    with pytest.raises(
        FormatError, match="target 'extra' has no configured fit objective"
    ):
        fit_literals(
            graph, [_case("extra-training", cost=2, extra=0, success=True)], config
        )
    with pytest.raises(
        FormatError, match="validation requires labels for weighted output 'cost'"
    ):
        select_literal_fit(
            graph, _training(), [_case("incomplete-validation", success=True)], config
        )
    with pytest.raises(
        FormatError, match="holdout requires labels for weighted output 'success'"
    ):
        fit_literals(
            graph, _training(), config, holdout=[_case("incomplete-holdout", cost=1)]
        )
