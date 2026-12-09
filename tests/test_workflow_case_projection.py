import json
from pathlib import Path

import pytest

from decisiongraph import DecisionGraph, fit_literals
from decisiongraph.cli import main
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    evaluate_tool_workflow,
)
from decisiongraph.tooling.workflow_case_projection import (
    WorkflowCaseProjection,
    project_tool_workflow_cases,
    verify_projected_workflow_cases,
)
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_SCHEMA = "decisiongraph.tool-workflow-case-projection.v2"


def _load(name):
    return json.loads((_EXAMPLES / name).read_bytes())


def _projection(features, targets):
    return {
        "schema": _SCHEMA,
        "features": {
            alias: {"source": source, "name": name}
            for alias, (source, name) in features.items()
        },
        "targets": {
            alias: {"source": source, "name": name}
            for alias, (source, name) in targets.items()
        },
    }


@pytest.fixture
def delivery():
    return (
        ToolEpisode.from_dict(_load("delivery.workflow-episode.json")),
        ToolWorkflow.from_dict(_load("delivery.graph-fee.tool-workflow.json")),
        ToolWorkflowSuite.from_dict(
            _load("delivery.graph-fee.tool-workflow-suite.json")
        ),
    )


def test_verified_workflow_cost_cases_fit_and_hold_out_a_decision_graph(delivery):
    projection = WorkflowCaseProjection.from_dict(
        _load("delivery.attempts.workflow-case-projection.json")
    )
    result = evaluate_tool_workflow(*delivery)
    projected = project_tool_workflow_cases(*delivery, projection, result.to_dict())
    assert [case.expected["attempts"] for case in projected.cases] == [2, 1, 1]
    assert [case.id for case in projected.cases] == [
        row.id for row in delivery[2].cases
    ]
    assert WorkflowCaseProjection.from_dict(projection.to_dict()) == projection

    held = ToolWorkflowSuite.from_dict(
        _load("delivery.graph-fee.holdout.tool-workflow-suite.json")
    )
    episode, workflow, _suite = delivery
    observed = evaluate_tool_workflow(episode, workflow, held)
    heldout = project_tool_workflow_cases(
        episode, workflow, held, projection, observed.to_dict()
    )
    fitted = fit_literals(
        _load("delivery.attempts.graph.json"),
        projected.cases,
        _load("delivery.attempts.literal-fit.json"),
        holdout=heldout.cases,
    )
    assert fitted.selected.parameters == {"extra": 1}
    assert fitted.selected.loss == 0
    assert fitted.holdout.baseline_loss == 0.5
    assert fitted.holdout.selected_loss == 0


def test_projection_preserves_expected_labels_and_observed_values_when_grade_fails(
    delivery,
):
    episode, workflow, _suite = delivery
    raw = _load("delivery.graph-fee.tool-workflow-suite.json")
    raw["cases"][0]["expected_outputs"]["total"] = 100
    suite = ToolWorkflowSuite.from_dict(raw)
    source = evaluate_tool_workflow(episode, workflow, suite)
    assert not source.results[0].matched
    projection = WorkflowCaseProjection.from_dict(
        _projection(
            {"actual": ("output", "total"), "delivery": ("output", "delivery")},
            {"label": ("expected_output", "total"), "calls": ("metric", "tool_calls")},
        )
    )
    args = episode, workflow, suite, projection, source.to_dict()
    data = project_tool_workflow_cases(*args)
    first = data.cases[0]
    assert first.inputs == {"actual": 41.0, "delivery": True}
    assert first.expected == {"label": 100.0, "calls": 1.0}
    assert verify_projected_workflow_cases(*args, iter(data.cases)) == data
    with pytest.raises(ReplayMismatchError, match="projected cases differ"):
        verify_projected_workflow_cases(*args, reversed(data.cases))

    forged = source.to_dict()
    forged["cases"][0]["matched"] = True
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        project_tool_workflow_cases(episode, workflow, suite, projection, forged)


@pytest.mark.parametrize(
    ("features", "targets", "message"),
    [
        (
            {"leak": ("expected_output", "total")},
            {"cost": ("metric", "tool_calls")},
            "features require observed",
        ),
        (
            {"leak": ("grade", "matched")},
            {"cost": ("metric", "tool_calls")},
            "features require observed",
        ),
        (
            {"value": ("metric", "currency")},
            {"cost": ("metric", "tool_calls")},
            "unknown workflow case metric",
        ),
        ({}, {"answer": ("grade", "valid")}, "unknown workflow case grade"),
        ({}, {}, "targets must be a bounded object"),
    ],
)
def test_projection_rejects_unavailable_sources(features, targets, message):
    with pytest.raises(FormatError, match=message):
        WorkflowCaseProjection.from_dict(_projection(features, targets))


def test_projection_checks_each_case_has_the_requested_typed_value(delivery):
    raw = _load("delivery.graph-fee.tool-workflow-suite.json")
    del raw["cases"][0]["expected_outputs"]["total"]
    episode, workflow, _suite = delivery
    suite = ToolWorkflowSuite.from_dict(raw)
    report = evaluate_tool_workflow(episode, workflow, suite)
    request = WorkflowCaseProjection.from_dict(
        _projection({}, {"outcome": ("expected_output", "total")})
    )
    with pytest.raises(FormatError, match=r"courier.*expected_output 'total'"):
        project_tool_workflow_cases(episode, workflow, suite, request, report.to_dict())
    unbound = WorkflowCaseProjection.from_dict(
        _projection(
            {"input": ("input", "unknown")}, {"calls": ("metric", "tool_calls")}
        )
    )
    with pytest.raises(FormatError, match="undeclared workflow input"):
        project_tool_workflow_cases(episode, workflow, suite, unbound, report.to_dict())


def test_verified_grades_preserve_independent_answer_and_tool_failures(delivery):
    episode, _workflow, _suite = delivery
    baseline = ToolWorkflow.from_dict(_load("delivery.optional-fee.tool-workflow.json"))
    raw = _load("delivery.graph-fee.tool-workflow-suite.json")
    raw["cases"][0]["expected_outputs"]["total"] = 128
    suite = ToolWorkflowSuite.from_dict(raw)
    report = evaluate_tool_workflow(episode, baseline, suite)
    request = WorkflowCaseProjection.from_dict(
        _projection(
            {"fee": ("input", "fee")},
            {
                "task": ("grade", "matched"),
                "answer": ("grade", "outcome_matched"),
                "calls": ("grade", "calls_matched"),
            },
        )
    )
    args = episode, baseline, suite, request, report.to_dict()
    projected = project_tool_workflow_cases(*args)
    assert [dict(case.expected) for case in projected.cases] == [
        {"task": False, "answer": False, "calls": True},
        {"task": True, "answer": True, "calls": True},
        {"task": False, "answer": True, "calls": False},
    ]
    assert verify_projected_workflow_cases(*args, projected.cases) == projected


def test_real_workflow_grades_train_a_binary_decision_graph(delivery):
    episode, _workflow, training = delivery
    baseline = ToolWorkflow.from_dict(_load("delivery.optional-fee.tool-workflow.json"))
    projection = WorkflowCaseProjection.from_dict(
        _load("delivery.success.workflow-case-projection.json")
    )
    holdout = ToolWorkflowSuite.from_dict(
        _load("delivery.graph-fee.holdout.tool-workflow-suite.json")
    )

    def project(suite):
        native = evaluate_tool_workflow(episode, baseline, suite)
        return project_tool_workflow_cases(
            episode, baseline, suite, projection, native.to_dict()
        ).cases

    training_cases, held_cases = project(training), project(holdout)
    assert [case.expected["success_logit"] for case in training_cases] == [
        True,
        True,
        False,
    ]
    assert [case.expected["success_logit"] for case in held_cases] == [True, False]
    report = fit_literals(
        _load("delivery.success.graph.json"),
        training_cases,
        _load("delivery.success.literal-fit.json"),
        holdout=held_cases,
    )
    assert report.holdout.selected_loss < 0.13 < report.holdout.baseline_loss
    selected = DecisionGraph.from_dict(report.graph)
    probabilities = [
        selected.evaluate(case.inputs).outputs["success_probability"]
        for case in held_cases
    ]
    assert probabilities[1] < 0.5 < probabilities[0]
    assert sum(probabilities) == pytest.approx(1)


@pytest.mark.parametrize("source", ["output", "expected_output"])
def test_projection_omits_only_absent_optional_targets_from_real_inventory_cases(
    source,
):
    episode = ToolEpisode.from_dict(_load("inventory.workflow-episode.json"))
    workflow = ToolWorkflow.from_dict(
        _load("inventory.availability-json.tool-workflow.json")
    )
    suite = ToolWorkflowSuite.from_dict(
        _load("inventory.availability-json.tool-workflow-suite.json")
    )
    grade = evaluate_tool_workflow(episode, workflow, suite)
    source_config = _projection(
        {"product": ("input", "product")},
        {"stock": (source, "stock"), "availability": (source, "available")},
    )
    strict = WorkflowCaseProjection.from_dict(source_config)
    with pytest.raises(FormatError, match=r"unknown-two.*stock"):
        project_tool_workflow_cases(episode, workflow, suite, strict, grade.to_dict())

    source_config["targets"]["stock"]["on_missing"] = "omit"
    request = WorkflowCaseProjection.from_dict(source_config)
    assert request.fingerprint != strict.fingerprint
    assert WorkflowCaseProjection.from_dict(request.to_dict()) == request
    args = episode, workflow, suite, request, grade.to_dict()
    projected = project_tool_workflow_cases(*args)
    assert [item.id for item in projected.cases] == [case.id for case in suite.cases]
    assert projected.cases[0].expected["stock"] == pytest.approx(12)
    assert projected.cases[0].expected["availability"] is True
    assert projected.cases[1].expected == {"stock": 6.0, "availability": False}
    assert projected.cases[2].expected == {"availability": False}
    assert verify_projected_workflow_cases(*args, iter(projected.cases)) == projected


def test_missing_target_policy_needs_a_retained_label_and_valid_column_shape():
    episode = ToolEpisode.from_dict(_load("inventory.workflow-episode.json"))
    workflow = ToolWorkflow.from_dict(
        _load("inventory.availability-json.tool-workflow.json")
    )
    suite = ToolWorkflowSuite.from_dict(
        _load("inventory.availability-json.tool-workflow-suite.json")
    )
    source = evaluate_tool_workflow(episode, workflow, suite).to_dict()
    raw = _projection({"product": ("input", "product")}, {"stock": ("output", "stock")})
    raw["targets"]["stock"]["on_missing"] = "skip"
    with pytest.raises(FormatError, match="on_missing must be 'omit'"):
        WorkflowCaseProjection.from_dict(raw)
    raw["targets"]["stock"]["on_missing"] = "omit"
    request = WorkflowCaseProjection.from_dict(raw)
    with pytest.raises(FormatError, match=r"unknown-two.*no projected targets"):
        project_tool_workflow_cases(episode, workflow, suite, request, source)
    raw["features"]["product"]["on_missing"] = "omit"
    with pytest.raises(FormatError, match="only valid on projected targets"):
        WorkflowCaseProjection.from_dict(raw)


def test_projection_cli_exports_replayable_cases_and_preserves_inputs(tmp_path, capsys):
    inputs = [
        str(_EXAMPLES / file)
        for file in (
            "delivery.workflow-episode.json",
            "delivery.graph-fee.tool-workflow.json",
            "delivery.graph-fee.tool-workflow-suite.json",
        )
    ]
    report = tmp_path / "report.json"
    projection = tmp_path / "projection.json"
    cases = tmp_path / "cases.jsonl"
    projection.write_text(
        json.dumps(
            _projection({"fee": ("input", "fee")}, {"cost": ("metric", "model_turns")})
        ),
        encoding="utf-8",
    )
    assert main(["tool-workflow-evaluate", *inputs, str(report)]) == 0
    capsys.readouterr()
    sources = [*inputs, str(report), str(projection)]
    export = ["tool-workflow-project-cases", *sources]
    replay = ["replay-tool-workflow-projected-cases", *sources, str(cases)]
    alias = tmp_path / "aliased-cases.jsonl"
    alias.hardlink_to(report)
    original = report.read_bytes()
    assert main([*export, str(alias)]) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert report.read_bytes() == original

    assert main([*export, str(cases)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["cases"] == 3
    assert main(replay) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 3, **summary}
    records = [json.loads(line) for line in cases.read_bytes().splitlines()]
    assert [row["expected"]["cost"] for row in records] == [2, 1, 1]

    records[0]["expected"]["cost"] = 1
    cases.write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    assert main(replay) == 1
    assert "projected cases differ" in capsys.readouterr().err
