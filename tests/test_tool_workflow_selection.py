import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph import FormatError, ReplayMismatchError
from decisiongraph.cli import main
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSelectionCheckpoint,
    ToolWorkflowSuite,
    WorkflowSelectionLimits,
    complete_tool_workflow_selection,
    iter_tool_workflow_selection,
    select_tool_workflow,
    verify_tool_workflow_selection,
)
from decisiongraph.tooling import workflow_comparison as comparison_runner
from decisiongraph.tooling import workflow_selection as selection_runner
from decisiongraph.tooling import workflow_selection_progress as staged_selection

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _suite(name, orders, *, require_text=False):
    cases = []
    for product, quantity, zone, total in orders:
        case = {
            "id": f"{product}-{quantity}-{zone}",
            "inputs": {"product": product, "quantity": quantity, "zone": zone},
            "expected_outputs": {"total": total},
            "expected_calls": [
                {"tool": tool}
                for tool in ("unit_price", "delivery_fee", "multiply", "add")
            ],
        }
        if require_text:
            case["expected_final"] = f"Delivered total: {total}."
        cases.append(case)
    return ToolWorkflowSuite.from_dict({
        "schema": "decisiongraph.tool-workflow-suite.v2",
        "id": name,
        "cases": cases,
    })


@pytest.fixture
def programs():
    grouped = _read("delivery.batch.tool-workflow.json")
    answer = next(step for step in grouped["steps"] if step["id"] == "quote")
    answer["outputs"] = {"total": {"result": "total"}}
    group, *rest = grouped["steps"]
    [first, second] = group["calls"]
    serial = {
        **grouped,
        "start": first["id"],
        "steps": [
            {**first, "next": second["id"], "on_error": group["on_error"]},
            {**second, "next": group["next"], "on_error": group["on_error"]},
            *rest,
        ],
    }
    return serial, grouped


@pytest.fixture
def inputs(programs):
    episode = ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))
    baseline, candidate = map(ToolWorkflow.from_dict, programs)
    training = _suite(
        "train-delivery", [("starter", 6, "remote", 79.0), ("sensor", 2, "local", 22.0)]
    )
    holdout = _suite(
        "check-delivery",
        [("starter", 1, "local", 15.0), ("sensor", 3, "remote", 35.5)],
        require_text=True,
    )
    return episode, baseline, (candidate,), training, holdout


@pytest.mark.parametrize(("reserve", "planned"), [(40, False), (36, True)])
def test_workflow_selection_prefers_fewer_turns_at_equal_task_quality(
    inputs, reserve, planned
):
    limits = WorkflowSelectionLimits(
        model_turns=reserve, tool_calls=32, plan_resources=planned
    )
    report = select_tool_workflow(*inputs, limits=limits)
    assert report.selected_index == 1
    assert [row.metrics.matches for row in report.training] == [2, 2]
    assert [row.metrics.model_turns for row in report.training] == [10, 8]
    assert report.holdout.candidate.metrics().matches == 2
    assert report.holdout.summary()["resource_delta"]["model_turns"] == -2
    assert report.summary()["model_turns"] == 36
    assert report.summary()["tool_calls"] == 32
    assert report.summary()["reserved_model_turns"] == reserve
    assert (
        verify_tool_workflow_selection(*inputs, report.to_dict(), limits=limits)
        == report
    )


def test_planned_reservation_is_replayed_and_rejects_an_underfunded_campaign(
    inputs, monkeypatch
):
    planned = WorkflowSelectionLimits(40, 32, plan_resources=True)
    saved = next(iter_tool_workflow_selection(*inputs, limits=planned))
    completed = list(
        iter_tool_workflow_selection(
            *inputs, limits=planned, resume=saved, max_new_trials=3
        )
    )[-1]
    replayed = complete_tool_workflow_selection(*inputs, completed, limits=planned)
    direct = select_tool_workflow(*inputs, limits=planned)
    assert replayed.to_dict() == direct.to_dict()
    assert replayed.reserved_turns == 36
    assert direct.to_dict()["limits"]["plan_resources"] is True
    with pytest.raises(ReplayMismatchError, match="checkpoint inputs differ"):
        next(
            iter_tool_workflow_selection(
                *inputs, limits=WorkflowSelectionLimits(40, 32), resume=saved
            )
        )
    with pytest.raises(ReplayMismatchError, match="selection inputs differ"):
        verify_tool_workflow_selection(
            *inputs, direct.to_dict(), limits=WorkflowSelectionLimits(40, 32)
        )

    def fail(*_args):
        pytest.fail("training started with insufficient planned budget")

    monkeypatch.setattr(selection_runner, "evaluate_tool_workflow", fail)
    for short in (
        WorkflowSelectionLimits(35, 32, plan_resources=True),
        WorkflowSelectionLimits(36, 31, plan_resources=True),
    ):
        with pytest.raises(FormatError, match="reserves 36 turns and 32 tool calls"):
            select_tool_workflow(*inputs, limits=short)
    with pytest.raises(FormatError, match="planning flag must be a boolean"):
        WorkflowSelectionLimits(40, 32, plan_resources=1)


def test_holdout_cannot_replace_locked_training_choice(inputs, programs, monkeypatch):
    episode, baseline, _, training, holdout = inputs
    grouped = programs[1]
    quote = next(step for step in grouped["steps"] if step["id"] == "quote")
    quote["answer"] = ["Quote ready."]
    quick = ToolWorkflow.from_dict(grouped)
    quote["outputs"] = {"total": 0}
    invalid = ToolWorkflow.from_dict(grouped)
    visited = []
    observed = selection_runner.evaluate_tool_workflow

    def observe(episode, workflow, suite):
        visited.append((workflow.fingerprint, suite.id))
        return observed(episode, workflow, suite)

    monkeypatch.setattr(selection_runner, "evaluate_tool_workflow", observe)
    monkeypatch.setattr(comparison_runner, "evaluate_tool_workflow", observe)
    report = select_tool_workflow(
        episode, baseline, (quick, invalid), training, holdout
    )
    assert report.selected_index == 1
    assert report.holdout.summary()["task_matches"] == {
        "improved": 0,
        "regressed": 2,
        "unchanged": 0,
    }
    assert visited == [
        (baseline.fingerprint, training.id),
        (quick.fingerprint, training.id),
        (invalid.fingerprint, training.id),
        (baseline.fingerprint, holdout.id),
        (quick.fingerprint, holdout.id),
    ]


def test_ties_keep_baseline_and_evaluate_one_holdout_program(inputs, programs):
    episode, _, (fast,), training, holdout = inputs
    grouped = programs[1]
    quote = next(step for step in grouped["steps"] if step["id"] == "quote")
    quote["answer"] = ["A different wording."]
    alternate = ToolWorkflow.from_dict(grouped)
    report = select_tool_workflow(episode, fast, (alternate,), training, holdout)
    assert report.selected_index == 0
    assert report.holdout.baseline is report.holdout.candidate
    assert report.summary()["model_turns"] == report.summary()["tool_calls"] == 24


@pytest.mark.parametrize(
    "limits", [WorkflowSelectionLimits(39, 32), WorkflowSelectionLimits(40, 31)]
)
def test_select_reserves_the_entire_training_and_holdout_budget_first(
    inputs, limits, monkeypatch
):
    def unexpectedly_called(*_args):
        pytest.fail("scoring started after the budget was exhausted")

    monkeypatch.setattr(selection_runner, "evaluate_tool_workflow", unexpectedly_called)
    with pytest.raises(FormatError, match="reserves 40 turns and 32 tool calls"):
        select_tool_workflow(*inputs, limits=limits)


@pytest.mark.parametrize("same", ["id", "inputs"])
def test_workflow_selection_rejects_training_holdout_overlap(inputs, same):
    episode, baseline, candidates, training, holdout = inputs
    duplicate = (
        replace(holdout.cases[0], id=training.cases[0].id)
        if same == "id"
        else replace(holdout.cases[0], inputs=training.cases[0].inputs)
    )
    with pytest.raises(FormatError, match="distinct case IDs and typed inputs"):
        select_tool_workflow(
            episode,
            baseline,
            candidates,
            training,
            replace(holdout, cases=(duplicate,)),
        )


def test_workflow_selection_rejects_duplicate_programs_and_forged_winner(inputs):
    episode, baseline, _, training, holdout = inputs
    with pytest.raises(FormatError, match="requires distinct programs"):
        select_tool_workflow(episode, baseline, (baseline,), training, holdout)
    report = select_tool_workflow(*inputs).to_dict()
    report["summary"]["selected_index"] = 0
    with pytest.raises(
        ReplayMismatchError, match="selection differs from deterministic replay"
    ):
        verify_tool_workflow_selection(*inputs, report)


def _selection_arguments(output, *, planned=False):
    sources = [
        str(_EXAMPLES / name)
        for name in (
            "delivery.workflow-episode.json",
            "delivery.sequential.tool-workflow.json",
            "delivery.selection-training.tool-workflow-suite.json",
            "delivery.selection-holdout.tool-workflow-suite.json",
        )
    ]
    args = [
        *sources,
        str(output),
        "--candidate",
        str(_EXAMPLES / "delivery.batch.tool-workflow.json"),
        "--model-turn-budget",
        "36" if planned else "40",
        "--tool-call-budget",
        "32",
    ]
    if planned:
        args.append("--plan-resources")
    return args


def test_cli_verifies_selection_before_exporting_the_selected_workflow(
    tmp_path, capsys
):
    report = tmp_path / "delivery-selection.json"
    selected = tmp_path / "selected.workflow.json"
    candidate = _EXAMPLES / "delivery.batch.tool-workflow.json"
    args = _selection_arguments(report)
    assert main(["tool-workflow-select", *args]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selected_index"] == 1
    assert result["holdout"]["candidate"]["matches"] == 2
    replay = ["replay-tool-workflow-selection", *args, "--selected-out", str(selected)]
    assert main(replay) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 2, **result}
    expected = ToolWorkflow.from_dict(_read(candidate.name))
    exported = ToolWorkflow.from_dict(json.loads(selected.read_bytes()))
    assert exported.fingerprint == expected.fingerprint
    assert (
        main([
            "replay-tool-workflow-selection",
            *args,
            "--selected-out",
            str(candidate),
        ])
        == 1
    )
    assert "overwrite input" in capsys.readouterr().err

    document = json.loads(report.read_bytes())
    document["summary"]["selected_index"] = 0
    report.write_text(json.dumps(document), encoding="utf-8")
    saved = selected.read_bytes()
    assert main(replay) == 1
    assert "differs from deterministic replay" in capsys.readouterr().err
    assert selected.read_bytes() == saved


def test_selection_checkpoint_locks_winner_before_any_holdout_trial(inputs):
    limits = WorkflowSelectionLimits(40, 32)
    first, locked = iter_tool_workflow_selection(
        *inputs, limits=limits, max_new_trials=2
    )
    assert first.selected_index is None
    assert not first.holdout_reports
    assert locked.selected_index == 1
    assert locked.summary()["completed_holdout_trials"] == 0
    saved = ToolWorkflowSelectionCheckpoint.from_dict(
        json.loads(json.dumps(locked.to_dict()))
    )
    [verified] = iter_tool_workflow_selection(
        *inputs, limits=limits, resume=saved, max_new_trials=0
    )
    assert verified == saved
    with pytest.raises(FormatError, match="selection checkpoint is incomplete"):
        complete_tool_workflow_selection(*inputs, saved, limits=limits)

    baseline, final = iter_tool_workflow_selection(
        *inputs, limits=limits, resume=saved, max_new_trials=2
    )
    assert baseline.selected_index == final.selected_index == 1
    assert baseline.summary()["completed_holdout_trials"] == 1
    assert final.complete
    report = complete_tool_workflow_selection(*inputs, final, limits=limits)
    assert report.to_dict() == select_tool_workflow(*inputs, limits=limits).to_dict()


def test_selection_checkpoint_recovers_after_a_later_training_trial_is_interrupted(
    inputs, monkeypatch
):
    original = staged_selection._training_trial
    recorded = []

    def interrupt(episode, program, training):
        if recorded:
            raise RuntimeError("interrupted a later workflow trial")
        recorded.append(program.fingerprint)
        return original(episode, program, training)

    with monkeypatch.context() as scoped:
        scoped.setattr(staged_selection, "_training_trial", interrupt)
        trials = iter_tool_workflow_selection(*inputs, max_new_trials=4)
        saved = next(trials)
        with pytest.raises(RuntimeError, match="interrupted a later workflow trial"):
            next(trials)
    assert saved.summary()["completed_training_trials"] == 1
    resumed = list(
        iter_tool_workflow_selection(*inputs, resume=saved, max_new_trials=3)
    )[-1]
    assert resumed.complete
    assert (
        complete_tool_workflow_selection(*inputs, resumed).to_dict()
        == select_tool_workflow(*inputs).to_dict()
    )


@pytest.mark.parametrize(
    ("mutation", "description"),
    [
        ("binding", "inputs differ"),
        ("training", "training report differs"),
        ("winner", "winner differs"),
        ("holdout", "holdout report differs"),
    ],
)
def test_selection_checkpoint_rejects_modified_trial_evidence(
    inputs, mutation, description
):
    saved = list(iter_tool_workflow_selection(*inputs, max_new_trials=3))[-1].to_dict()
    if mutation == "binding":
        saved["binding_sha256"] = "a" * 64
    elif mutation == "training":
        saved["training_reports"][0] = "a" * 64
    elif mutation == "winner":
        saved["selected_index"] = 0
    else:
        saved["holdout_reports"][0] = "a" * 64
    checkpoint = ToolWorkflowSelectionCheckpoint.from_dict(saved)
    with pytest.raises(ReplayMismatchError, match=description):
        next(iter_tool_workflow_selection(*inputs, resume=checkpoint, max_new_trials=0))


@pytest.mark.parametrize("planned", [False, True])
def test_cli_recovers_a_workflow_selection_after_trial_interruption(
    tmp_path,
    capsys,
    monkeypatch,
    planned,
):
    checkpoint = tmp_path / "selection.checkpoint.json"
    recovered = tmp_path / "recovered.json"
    direct = tmp_path / "direct.json"
    args = _selection_arguments(checkpoint, planned=planned)
    stage = ["tool-workflow-select-stage", *args]
    replay = ["replay-tool-workflow-selection-stage", *args]
    trial = staged_selection._training_trial
    called = 0

    def interrupt(episode, workflow, suite):
        nonlocal called
        called += 1
        if called == 2:
            raise RuntimeError("interrupted the second training trial")
        return trial(episode, workflow, suite)

    with monkeypatch.context() as scoped:
        scoped.setattr(staged_selection, "_training_trial", interrupt)
        with pytest.raises(RuntimeError, match="interrupted the second training trial"):
            main([*stage, "--max-new-trials", "4"])

    assert main(replay) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["completed_training_trials"] == 1
    assert summary["selected_index"] is None
    assert main([*replay, "--report-out", str(recovered)]) == 1
    assert "checkpoint is incomplete" in capsys.readouterr().err
    assert not recovered.exists()

    assert main([*stage, "--resume"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["selected_index"] == 1
    assert summary["completed_holdout_trials"] == 0
    assert main([*stage, "--resume", "--max-new-trials", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"] is True
    assert main([*replay, "--report-out", str(recovered)]) == 0
    assert (
        main(["tool-workflow-select", *_selection_arguments(direct, planned=planned)])
        == 0
    )
    assert recovered.read_bytes() == direct.read_bytes()
