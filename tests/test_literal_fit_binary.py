import math
from decimal import Decimal, localcontext

import pytest

from decisiongraph import (
    LiteralFitCheckpoint,
    complete_literal_fit,
    fit_literals,
    iter_literal_fit,
    verify_literal_fit,
)
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.records import Case
from decisiongraph.values import FormatError


def _graph(gain=0, bias=0):
    return {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "x", "op": "input", "name": "x", "type": "number"},
            {"id": "gain", "op": "literal", "value": gain},
            {"id": "bias", "op": "literal", "value": bias},
            {"id": "scaled", "op": "multiply", "args": ["gain", "x"]},
            {"id": "logit", "op": "add", "args": ["scaled", "bias"]},
        ],
        "outputs": {"logit": "logit", "intercept": "bias"},
    }


def _settings(bounds=None, iterations=8, learning_rate=1):
    if bounds is None:
        bounds = {"gain": (-4, 4), "bias": (-4, 4)}
    return {
        "schema": "decisiongraph.literal-fit.v2",
        "bounds": {key: {"lower": lo, "upper": hi} for key, (lo, hi) in bounds.items()},
        "iterations": iterations,
        "learning_rate": learning_rate,
        "loss": {"kind": "binary_log_loss"},
    }


def _case(case_id, feature, *, target, **more):
    return Case.from_dict({
        "id": case_id,
        "inputs": {"x": feature},
        "expected": {"logit": target, **more},
    })


def _reference(gain, bias, cases):
    with localcontext() as context:
        context.prec = 96
        losses = []
        bias_gradient = Decimal(0)
        gain_gradient = Decimal(0)
        for case in cases:
            for output, label in case.expected.items():
                feature = Decimal(case.inputs["x"]) if output == "logit" else Decimal(0)
                logit = Decimal(gain) * feature + Decimal(bias)
                target = (
                    Decimal(int(label)) if isinstance(label, bool) else Decimal(label)
                )
                term = logit.exp()
                losses.append((1 + term).ln() - target * logit)
                residual = term / (1 + term) - target
                bias_gradient += residual
                gain_gradient += feature * residual
        return float(sum(losses) / len(losses)), {
            "gain": float(gain_gradient / len(losses)),
            "bias": float(bias_gradient / len(losses)),
        }


def test_binary_fit_baseline_and_updates_match_high_precision_multilabel_reference():
    training = [
        _case("low", -1.25, target=False, intercept=0.25),
        _case("high", 2, target=True),
    ]
    graph, config = _graph(0.125, -0.5), _settings()
    fitted = fit_literals(graph, training, config)
    assert fitted.training_labels == 3
    assert fitted.baseline.metric == fitted.selected.metric == "binary_log_loss"
    assert 1 < len(fitted.updates) <= 8
    for point in (fitted.baseline, *fitted.updates):
        loss, gradient = _reference(
            point.parameters["gain"], point.parameters["bias"], training
        )
        assert point.loss == pytest.approx(loss, rel=1e-14)
        assert dict(point.gradient) == pytest.approx(gradient, rel=1e-14, abs=1e-15)
    assert fitted.selected.loss < fitted.baseline.loss
    assert verify_literal_fit(graph, training, config, fitted.to_dict()) == fitted


@pytest.mark.parametrize(
    ("logit", "target", "sign"), [(80.0, True, -1), (-80.0, False, 1)]
)
def test_binary_loss_preserves_representable_saturated_gradient(logit, target, sign):
    data = [_case("certain", 0, target=target)]
    fitted = fit_literals(
        _graph(bias=logit),
        data,
        _settings({"bias": (logit, logit)}),
    )
    expected = math.exp(-80)
    assert fitted.baseline.loss == pytest.approx(expected, rel=1e-14, abs=0)
    assert fitted.baseline.gradient["bias"] == pytest.approx(
        sign * expected, rel=1e-14, abs=0
    )


def test_binary_loss_averages_finite_extreme_terms_without_sum_overflow():
    data = [_case("first", 0, target=False), _case("second", 0, target=0)]
    report = fit_literals(
        _graph(bias=1e308),
        data,
        _settings({"bias": (1e308, 1e308)}),
    )
    assert report.baseline.loss == 1e308
    assert report.baseline.gradient == {"bias": 1.0}
    assert not report.updates


def test_binary_soft_labels_estimate_the_empirical_log_odds():
    data = [_case("soft-target", 0, target=0.25)]
    report = fit_literals(
        _graph(), data, _settings({"bias": (-8, 8)}, iterations=32, learning_rate=4)
    )
    optimum = -math.log(3)
    entropy = -0.25 * math.log(0.25) - 0.75 * math.log(0.75)
    assert report.selected.parameters["bias"] == pytest.approx(optimum, abs=1e-6)
    assert report.selected.loss == pytest.approx(entropy, rel=1e-14)


@pytest.mark.parametrize(
    ("loss", "target", "message"),
    [
        ({"kind": "binary_log_loss", "delta": 1}, True, "unknown fields: delta"),
        ({"kind": "binary_log_loss"}, -0.01, r"must be in \[0, 1\]"),
        ({"kind": "binary_log_loss"}, 1.01, r"must be in \[0, 1\]"),
        ({"kind": "binary_log_loss"}, "yes", "must be a number"),
    ],
)
def test_binary_fit_validates_configuration_and_holdout_before_training(
    loss, target, message
):
    invalid_inputs = Case.from_dict({
        "id": "train",
        "inputs": {},
        "expected": {"logit": True},
    })
    heldout = [_case("holdout", 1, target=target)]
    with pytest.raises(FormatError, match=message):
        fit_literals(
            _graph(), [invalid_inputs], {**_settings(), "loss": loss}, holdout=heldout
        )


def test_binary_checkpoint_resume_and_holdout_produce_the_direct_fit():
    training = [_case("low", -2, target=False), _case("high", 2, target=True)]
    holdout = [_case("held-low", -1, target=False), _case("held-high", 1, target=True)]
    graph, config = _graph(), _settings()
    prefix = list(iter_literal_fit(graph, training, config, max_new_updates=2))[-1]
    restored = LiteralFitCheckpoint.from_dict(prefix.to_dict())
    assert restored == prefix
    assert restored.metric == "binary_log_loss"
    assert not restored.complete
    resumed = list(
        iter_literal_fit(graph, training, config, resume=restored, max_new_updates=8)
    )[-1]
    fitted = complete_literal_fit(graph, training, config, resumed, holdout=holdout)
    assert fitted == fit_literals(graph, training, config, holdout=holdout)
    assert fitted.holdout.baseline_loss == math.log(2)
    measured, _gradient = _reference(
        fitted.selected.parameters["gain"], fitted.selected.parameters["bias"], holdout
    )
    assert fitted.holdout.selected_loss < 0.16
    assert fitted.holdout.selected_loss == pytest.approx(measured, rel=1e-14)
    forged = LiteralFitCheckpoint.from_dict({
        **prefix.to_dict(),
        "metric": "huber_loss",
    })
    with pytest.raises(ReplayMismatchError, match="checkpoint progress differs"):
        list(iter_literal_fit(graph, training, config, resume=forged))
