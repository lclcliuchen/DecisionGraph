import json
from pathlib import Path

import pytest

from ldp import fit_literals
from ldp.cli import main
from ldp.experiment import ReplayMismatchError
from ldp.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    evaluate_tool_workflow,
)
from ldp.tooling.workflow_case_projection import (
    WorkflowCaseProjection,
    project_tool_workflow_cases,
    verify_projected_workflow_cases,
)
from ldp.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_SCHEMA = "ldp.tool-workflow-case-projection.v2"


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
        _projection(
            {"delivery": ("input", "delivery"), "fee": ("input", "fee")},
            {"attempts": ("metric", "model_turns")},
        )
    )
    result = evaluate_tool_workflow(*delivery)
    projected = project_tool_workflow_cases(*delivery, projection, result.to_dict())
    assert [case.expected["attempts"] for case in projected.cases] == [2, 1, 1]
    assert [case.id for case in projected.cases] == [
        row.id for row in delivery[2].cases
    ]
    assert WorkflowCaseProjection.from_dict(projection.to_dict()) == projection

    graph = {
        "schema": "ldp.graph.v2",
        "nodes": [
            {"id": "delivery", "op": "input", "name": "delivery", "type": "boolean"},
            {"id": "fee", "op": "input", "name": "fee", "type": "number"},
            {"id": "zero", "op": "literal", "value": 0},
            {"id": "base", "op": "literal", "value": 1},
            {"id": "extra", "op": "literal", "value": 0},
            {"id": "waived", "op": "equals", "args": ["fee", "zero"]},
            {"id": "due", "op": "negate", "args": ["waived"]},
            {"id": "charge", "op": "both", "args": ["delivery", "due"]},
            {"id": "plus", "op": "add", "args": ["base", "extra"]},
            {"id": "attempts", "op": "select", "args": ["charge", "plus", "base"]},
        ],
        "outputs": {"attempts": "attempts"},
    }
    held = ToolWorkflowSuite.from_dict({
        "schema": "ldp.tool-workflow-suite.v2",
        "id": "delivery-held",
        "cases": [
            {
                "id": "new-courier",
                "inputs": {"delivery": True, "price": 20, "fee": 4},
                "expected_outputs": {"delivery": True, "total": 24},
                "expected_calls": [{"tool": "add", "value": 24}],
            },
            {
                "id": "freight-included",
                "inputs": {"delivery": True, "price": 26, "fee": 0},
                "expected_outputs": {"delivery": True, "total": 26},
                "expected_calls": [],
            },
        ],
    })
    episode, workflow, _suite = delivery
    observed = evaluate_tool_workflow(episode, workflow, held)
    heldout = project_tool_workflow_cases(
        episode, workflow, held, projection, observed.to_dict()
    )
    fitted = fit_literals(
        graph,
        projected.cases,
        {
            "schema": "ldp.literal-fit.v2",
            "bounds": {"extra": {"lower": 0, "upper": 3}},
            "iterations": 4,
            "learning_rate": 1.5,
        },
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
            {"value": ("metric", "currency")},
            {"cost": ("metric", "tool_calls")},
            "unknown workflow case metric",
        ),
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
