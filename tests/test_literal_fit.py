import json
from fractions import Fraction

import pytest

from decisiongraph import (
    Case,
    DecisionGraph,
    EvaluationError,
    FormatError,
    LiteralFitCheckpoint,
    LiteralFitStop,
    ReplayMismatchError,
    complete_literal_fit,
    fit_literals,
    iter_literal_fit,
    verify_literal_fit,
)
from decisiongraph.cli import main


def _linear():
    return {
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {"id": "input", "op": "input", "name": "activity", "type": "number"},
            {"id": "gain", "op": "literal", "value": 1},
            {"id": "base", "op": "literal", "value": 0},
            {"id": "scaled", "op": "multiply", "args": ["input", "gain"]},
            {"id": "result", "op": "add", "args": ["scaled", "base"]},
        ],
        "outputs": {"estimate": "result"},
    }


def _constant(value=0):
    return {
        "schema": "decisiongraph.graph.v2",
        "nodes": [{"id": "gain", "op": "literal", "value": value}],
        "outputs": {"estimate": "gain"},
    }


def _settings(bounds, *, rate=0.5):
    return {
        "schema": "decisiongraph.literal-fit.v2",
        "iterations": 8,
        "learning_rate": rate,
        "bounds": {
            name: {"lower": lower, "upper": upper}
            for name, (lower, upper) in bounds.items()
        },
    }


def _case(name, expected, activity=None):
    return Case.from_dict({
        "id": name,
        "inputs": {} if activity is None else {"activity": activity},
        "expected": {"estimate": expected},
    })


def _mean_square(values):
    return sum(value * value for value in values) / len(values)


def test_projected_fit_reaches_the_analytic_constrained_minimum():
    training = [_case(f"train-{x}", 2 + 3 * x, x) for x in (-1, 0, 1)]
    heldout = [_case(f"held-{x}", 2 + 3 * x, x) for x in (-2, 2)]
    settings = _settings({"base": (-4, 4), "gain": (-4, 2)})
    graph = _linear()
    report = fit_literals(graph, training, settings, holdout=heldout)
    assert report.stop is LiteralFitStop.PROJECTED_STATIONARY
    assert len(report.updates) == 1
    assert report.selected.parameters == {"base": 2, "gain": 2}
    assert report.baseline.gradient == {"base": -4, "gain": -8 / 3}
    assert report.selected.gradient == {"base": 0, "gain": -4 / 3}
    assert report.baseline.loss == float(
        _mean_square([Fraction(0), Fraction(-2), Fraction(-4)])
    )
    assert report.selected.loss == float(
        _mean_square([Fraction(1), Fraction(0), Fraction(-1)])
    )
    assert report.holdout.baseline_loss == 20
    assert report.holdout.selected_loss == 4
    assert (
        DecisionGraph.from_dict(report.graph).fingerprint
        == report.selected.graph_fingerprint
    )
    assert graph["nodes"][1]["value"] == 1
    assert (
        verify_literal_fit(graph, training, settings, report.to_dict(), holdout=heldout)
        == report
    )

    changed = [_case("held-negative", -100, -2), _case("held-positive", 100, 2)]
    reassessed = fit_literals(graph, training, settings, holdout=changed)
    assert reassessed.updates == report.updates
    assert reassessed.graph == report.graph
    assert reassessed.holdout.selected_loss > report.holdout.selected_loss
    with pytest.raises(ReplayMismatchError, match="holdout inputs differ"):
        verify_literal_fit(graph, training, settings, report.to_dict(), holdout=changed)


def test_backtracking_halves_until_loss_actually_decreases():
    graph = _constant()
    settings = _settings({"gain": (-100, 100)}, rate=8)
    report = fit_literals(graph, [_case("target", 3)], settings)
    [point] = report.updates
    assert report.baseline.loss == 9
    assert point.step_size == 0.5
    assert point.loss == 0
    assert point.parameters == {"gain": 3}
    assert report.stop is LiteralFitStop.PROJECTED_STATIONARY


def test_backtracking_rejects_invalid_graph_domains():
    graph = _constant(1)
    graph["nodes"].append({"id": "log", "op": "log", "args": ["gain"]})
    graph["outputs"]["estimate"] = "log"
    settings = _settings({"gain": (-10, 10)}, rate=2)
    settings["iterations"] = 1
    report = fit_literals(graph, [_case("log-target", -1)], settings)
    assert report.stop is LiteralFitStop.ITERATION_LIMIT
    [point] = report.updates
    assert point.step_size == 0.25
    assert point.parameters == {"gain": 0.5}
    assert point.loss < report.baseline.loss


def test_sparse_numeric_outputs_use_one_global_label_denominator():
    graph = _constant(1)
    graph["nodes"].append({"id": "double", "op": "add", "args": ["gain", "gain"]})
    graph["outputs"]["double"] = "double"
    training = [
        Case.from_dict({
            "id": "both",
            "inputs": {},
            "expected": {"estimate": 2, "double": 5},
        }),
        _case("one", -1),
    ]
    settings = _settings({"gain": (-10, 10)}, rate=0.25)
    settings["iterations"] = 1
    report = fit_literals(graph, training, settings)
    assert report.training_labels == 3
    assert report.baseline.loss == float(Fraction(14, 3))
    assert report.baseline.gradient["gain"] == pytest.approx(float(Fraction(-10, 3)))
    assert report.selected.parameters["gain"] == pytest.approx(float(Fraction(11, 6)))
    assert report.selected.loss == pytest.approx(float(Fraction(59, 18)))


def test_nonfinite_unprojected_loss_is_rejected_and_representable_mean_is_retained():
    graph = _constant()
    settings = _settings({"gain": (-1e308, 1e308)})
    report = fit_literals(
        graph, [_case("positive", 1e154), _case("negative", -1e154)], settings
    )
    assert report.baseline.loss == pytest.approx(1e308)
    assert report.stop is LiteralFitStop.PROJECTED_STATIONARY
    assert report.graph == graph
    assert (
        DecisionGraph.from_dict(report.graph).fingerprint
        == report.selected.graph_fingerprint
    )
    with pytest.raises(EvaluationError, match="residual is nonfinite"):
        fit_literals(_constant(-1e308), [_case("unbounded", 1e308)], settings)


def test_huber_fit_matches_the_clipped_gradient_and_resists_an_outlying_label():
    graph = _constant()
    training = [
        _case(f"train-{index}", target) for index, target in enumerate((0, 0, 0, 100))
    ]
    holdout = [_case("holdout-zero", 0)]
    squared = fit_literals(
        graph, training, _settings({"gain": (-100, 100)}), holdout=holdout
    )
    settings = _settings({"gain": (-100, 100)}, rate=4 / 3)
    settings["loss"] = {"kind": "huber", "delta": 1}
    robust = fit_literals(graph, training, settings, holdout=holdout)

    assert squared.selected.parameters["gain"] == 25
    assert squared.holdout.selected_loss == 625
    assert robust.baseline.gradient == {"gain": -0.25}
    assert robust.baseline.loss == 24.875
    assert robust.selected.parameters["gain"] == pytest.approx(float(Fraction(1, 3)))
    assert robust.selected.loss == pytest.approx(float(Fraction(149, 6)))
    assert robust.holdout.selected_loss == pytest.approx(float(Fraction(1, 18)))
    assert robust.summary()["huber_loss"] == robust.selected.loss
    assert robust.summary()["holdout"]["huber_loss"] == robust.holdout.selected_loss
    assert (
        verify_literal_fit(graph, training, settings, robust.to_dict(), holdout=holdout)
        == robust
    )
    altered = {**settings, "loss": {"kind": "huber", "delta": 2}}
    with pytest.raises(ReplayMismatchError, match="training inputs differ"):
        verify_literal_fit(graph, training, altered, robust.to_dict(), holdout=holdout)


def test_huber_loss_copes_with_an_overflowing_residual_and_refuses_overflowing_loss():
    graph = _constant(1e308)
    training = [_case("extreme", -1e308)]
    settings = _settings({"gain": (1e308, 1e308)})
    settings["loss"] = {"kind": "huber", "delta": 0.25}
    report = fit_literals(graph, training, settings)
    assert report.stop is LiteralFitStop.PROJECTED_STATIONARY
    assert report.baseline.gradient == {"gain": 0.25}
    assert report.baseline.loss == pytest.approx(5e307)
    with pytest.raises(EvaluationError, match="training loss is nonfinite"):
        fit_literals(
            graph, training, {**settings, "loss": {"kind": "huber", "delta": 1e308}}
        )


@pytest.mark.parametrize(
    ("loss", "message"),
    [
        ({"kind": "absolute", "delta": 1}, "loss kind"),
        ({"kind": "huber", "delta": 0}, "delta must be positive"),
        ({"kind": "huber"}, "missing fields"),
    ],
)
def test_loss_is_validated_before_training(loss, message):
    settings = _settings({"gain": (-10, 10)})
    settings["loss"] = loss
    with pytest.raises(FormatError, match=message):
        fit_literals(_constant(), [_case("valid", 2)], settings)


def test_extreme_gradient_cancellation_and_unrepresentable_gradient():
    graph = _linear()
    graph["nodes"][1]["value"] = 0
    settings = _settings({"gain": (-10, 10)})
    opposite = [
        _case(f"load-{index}", -2, x)
        for index, x in enumerate((1e308, 1e308, -1e308, -1e308))
    ]
    report = fit_literals(graph, opposite, settings)
    assert report.baseline.loss == 4
    assert report.baseline.gradient == {"gain": 0}
    assert report.stop is LiteralFitStop.PROJECTED_STATIONARY
    positive = [_case(f"increase-{index}", -2, 1e308) for index in range(4)]
    with pytest.raises(EvaluationError, match="fit gradient for 'gain' is nonfinite"):
        fit_literals(graph, positive, settings)


def test_parameter_dependent_branch_and_unrepresentable_step():
    graph = _constant(1)
    graph["nodes"].extend([
        {"id": "threshold", "op": "literal", "value": 2},
        {"id": "route", "op": "less_than", "args": ["gain", "threshold"]},
        {"id": "result", "op": "select", "args": ["route", "gain", "threshold"]},
    ])
    graph["outputs"]["estimate"] = "result"
    training = [_case("target", 2)]
    with pytest.raises(EvaluationError, match="gradient-dependent branch condition"):
        fit_literals(graph, training, _settings({"gain": (-3, 3)}))
    report = fit_literals(
        _constant(1), training, _settings({"gain": (-3, 3)}, rate=5e-324)
    )
    assert report.stop is LiteralFitStop.NO_IMPROVEMENT
    assert report.updates == ()
    assert report.selected.parameters["gain"] == 1


def test_oversized_training_iterator_stops_at_its_first_excess_case():
    consumed = []

    def training():
        for index in range(256):
            consumed.append(index)
            yield _case(f"case-{index}", 2)

    with pytest.raises(FormatError, match="training exceeds 128 cases"):
        fit_literals(_constant(), training(), _settings({"gain": (-3, 3)}))
    assert consumed == list(range(129))
    with pytest.raises(FormatError, match="requires numeric targets"):
        fit_literals(
            _constant(),
            [_case("valid", 2), Case.from_dict({"id": "unlabeled", "inputs": {}})],
            _settings({"gain": (-3, 3)}),
        )


def test_dataset_validation_and_forged_report_refusal():
    graph = _constant()
    settings = _settings({"gain": (-10, 10)})
    training = [_case("one", 4)]
    report = fit_literals(graph, training, settings)
    raw = report.to_dict()
    raw["updates"][0]["gradient"]["gain"] = -5
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        verify_literal_fit(graph, training, settings, raw)
    raw["updates"][0]["gradient"]["gain"] = float("inf")
    with pytest.raises(ReplayMismatchError, match="not finite JSON"):
        verify_literal_fit(graph, training, settings, raw)
    with pytest.raises(FormatError, match="overlap on case ID"):
        fit_literals(graph, training, settings, holdout=[_case("one", 0)])
    with pytest.raises(FormatError, match="must be a number"):
        fit_literals(graph, [_case("bool", expected=True)], settings)
    with pytest.raises(FormatError, match="numeric graph output"):
        fit_literals(
            graph,
            [Case.from_dict({"id": "two", "inputs": {}, "expected": {"other": 1}})],
            settings,
        )
    with pytest.raises(FormatError, match="outside its bounds"):
        fit_literals(graph, training, _settings({"gain": (1, 2)}))


def test_cli_fits_replays_and_protects_a_verified_graph(tmp_path, capsys):
    graph, training, settings, report, holdout, selected = (
        tmp_path / name
        for name in (
            "graph.json",
            "train.jsonl",
            "settings.json",
            "fit.json",
            "held.jsonl",
            "fit.graph.json",
        )
    )
    graph.write_text(json.dumps(_linear()), encoding="utf-8")
    settings.write_text(
        json.dumps(_settings({"base": (-4, 4), "gain": (-4, 2)})), encoding="utf-8"
    )
    training.write_text(
        "".join(
            json.dumps(_case(f"train-{x}", 2 + 3 * x, x).to_dict()) + "\n"
            for x in (-1, 0, 1)
        ),
        encoding="utf-8",
    )
    holdout.write_text(
        json.dumps(_case("holdout", 8, 2).to_dict()) + "\n", encoding="utf-8"
    )
    source = graph.read_bytes()
    args = [*map(str, (graph, training, settings, report)), "--holdout", str(holdout)]

    assert main(["fit-literals", *args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["parameters"] == {"base": 2, "gain": 2}
    assert summary["holdout"]["mean_squared_error"] == 4
    replay = ["replay-literal-fit", *args, "--graph-out"]
    assert main([*replay, str(graph)]) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert source == graph.read_bytes()
    assert main([*replay, str(selected)]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 2, **summary}
    assert (
        DecisionGraph.load(selected).evaluate({"activity": 2}).outputs["estimate"] == 6
    )
    fitted = selected.read_bytes()
    altered = json.loads(report.read_bytes())
    altered["updates"][0]["parameters"]["gain"] = 1
    report.write_text(json.dumps(altered), encoding="utf-8")
    assert main([*replay, str(selected)]) == 1
    assert "differs from deterministic replay" in capsys.readouterr().err
    assert selected.read_bytes() == fitted


def test_literal_fit_checkpoint_freezes_training_and_rebuilds_the_exact_report():
    graph = _constant()
    training = [_case("train", 3)]
    holdout = [_case("held", 7)]
    settings = _settings({"gain": (-10, 10)}, rate=0.125)
    settings["iterations"] = 4
    arguments = graph, training, settings

    first, second = iter_literal_fit(*arguments, max_new_updates=2)
    assert first.selected_loss < 9
    assert second.selected_loss < first.selected_loss
    assert len(second.update_fingerprints) == 2
    assert not second.complete
    restored = LiteralFitCheckpoint.from_dict(second.to_dict())
    assert (
        next(iter_literal_fit(*arguments, resume=restored, max_new_updates=0)) == second
    )
    with pytest.raises(FormatError, match="checkpoint is incomplete"):
        complete_literal_fit(*arguments, restored, holdout=holdout)
    third, final = iter_literal_fit(*arguments, resume=restored, max_new_updates=2)
    assert third.selected_loss < second.selected_loss
    assert final.stop is LiteralFitStop.ITERATION_LIMIT
    assert complete_literal_fit(*arguments, final, holdout=holdout).to_dict() == (
        fit_literals(*arguments, holdout=holdout).to_dict()
    )


def test_literal_fit_checkpoint_rejects_forged_training_evidence_and_termination():
    graph = _constant()
    training = [_case("train", 3)]
    settings = _settings({"gain": (-10, 10)}, rate=0.125)
    arguments = graph, training, settings
    prefix = next(iter_literal_fit(*arguments))
    document = prefix.to_dict()
    document["updates"][0] = "0" * 64
    forged = LiteralFitCheckpoint.from_dict(document)
    with pytest.raises(ReplayMismatchError, match="checkpoint update differs"):
        next(iter_literal_fit(*arguments, resume=forged))
    early = LiteralFitCheckpoint.from_dict({
        **prefix.to_dict(),
        "stop_reason": "no_improvement",
    })
    with pytest.raises(ReplayMismatchError, match="checkpoint progress differs"):
        complete_literal_fit(*arguments, early)
    with pytest.raises(ReplayMismatchError, match="checkpoint inputs differ"):
        next(iter_literal_fit(graph, [_case("train", 4)], settings, resume=prefix))

    tiny = _settings({"gain": (-10, 10)}, rate=5e-324)
    stalled = next(iter_literal_fit(_constant(1), training, tiny))
    assert stalled.stop is LiteralFitStop.NO_IMPROVEMENT
    assert complete_literal_fit(_constant(1), training, tiny, stalled) == (
        fit_literals(_constant(1), training, tiny)
    )


def test_cli_resumes_huber_training_and_exports_the_same_report(tmp_path, capsys):
    graph = tmp_path / "graph.json"
    training = tmp_path / "training.jsonl"
    settings = tmp_path / "settings.json"
    holdout = tmp_path / "holdout.jsonl"
    checkpoint = tmp_path / "checkpoint.json"
    restored = tmp_path / "restored.json"
    direct = tmp_path / "fit.json"
    graph.write_text(json.dumps(_constant()), encoding="utf-8")
    training.write_text(
        json.dumps(_case("train", 3).to_dict()) + "\n", encoding="utf-8"
    )
    holdout.write_text(json.dumps(_case("held", 5).to_dict()) + "\n", encoding="utf-8")
    optimizer = _settings({"gain": (-10, 10)})
    optimizer["iterations"] = 4
    optimizer["loss"] = {"kind": "huber", "delta": 1}
    settings.write_text(json.dumps(optimizer), encoding="utf-8")
    common = list(map(str, (graph, training, settings)))
    stage = ["fit-literals-stage", *common, str(checkpoint)]
    replay = ["replay-literal-fit-stage", *common, str(checkpoint)]

    assert main(stage) == 0
    progress = json.loads(capsys.readouterr().out)
    assert progress["completed_updates"] == 1
    assert progress["complete"] is False
    assert main(replay) == 0
    assert json.loads(capsys.readouterr().out) == progress
    export = [*replay, "--holdout", str(holdout), "--report-out", str(restored)]
    assert main(export) == 1
    assert "checkpoint is incomplete" in capsys.readouterr().err
    assert not restored.exists()

    saved = checkpoint.read_bytes()
    settings.write_text(
        json.dumps({**optimizer, "learning_rate": 0.1}), encoding="utf-8"
    )
    assert main([*stage, "--resume"]) == 1
    assert "checkpoint inputs differ" in capsys.readouterr().err
    assert checkpoint.read_bytes() == saved
    settings.write_text(json.dumps(optimizer), encoding="utf-8")
    assert main([*stage, "--resume", "--max-new-updates", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"] is True
    assert main(export) == 0
    assert main(["fit-literals", *common, str(direct), "--holdout", str(holdout)]) == 0
    assert restored.read_bytes() == direct.read_bytes()
