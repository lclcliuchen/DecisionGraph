import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatchError, verify_trace
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSelectionCheckpoint,
    ToolWorkflowSuite,
    WorkflowSelectionLimits,
    complete_tool_workflow_optimization,
    complete_tool_workflow_selection,
    iter_tool_workflow_selection,
    optimize_tool_workflows,
    verify_tool_workflow_optimization,
)
from decisiongraph.tooling import workflow_comparison as comparison_runner
from decisiongraph.tooling import workflow_objective as objective_runner
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _graph(*, turn_charge=0.125, eligible=True):
    document = _read("delivery.workflow-utility.graph.json")
    next(node for node in document["nodes"] if node["id"] == "turn_charge")["value"] = (
        turn_charge
    )
    if not eligible:
        del document["outputs"]["eligible"]
    return DecisionGraph.from_dict(document)


def _workflow(name, *, text=None, output=None):
    document = _read(f"delivery.{name}.tool-workflow.json")
    quote = next(step for step in document["steps"] if step["id"] == "quote")
    quote["outputs"] = {"total": {"result": "total"} if output is None else output}
    if text is not None:
        quote["answer"] = [text]
    return ToolWorkflow.from_dict(document)


def _suite(split, totals):
    document = _read(f"delivery.selection-{split}.tool-workflow-suite.json")
    for case, total in zip(document["cases"], totals, strict=True):
        case["expected_outputs"] = {"total": total}
    return ToolWorkflowSuite.from_dict(document)


def _shortcut():
    document = _read("delivery.batch.tool-workflow.json")
    document["steps"] = [{"id": "ready", "answer": ["Quote ready."]}]
    document["start"] = "ready"
    return ToolWorkflow.from_dict(document)


@pytest.fixture
def inputs():
    return (
        ToolEpisode.from_dict(_read("delivery.workflow-episode.json")),
        _workflow("sequential"),
        (_workflow("batch"),),
        _suite("training", (79.0, 22.0)),
        _suite("holdout", (15.0, 35.5)),
    )


@pytest.mark.parametrize(("reserve", "planned"), [(40, False), (36, True)])
def test_objective_verifies_typed_outcomes_cost_and_each_score_trace(
    inputs, reserve, planned
):
    graph = _graph()
    limits = WorkflowSelectionLimits(
        model_turns=reserve, tool_calls=32, plan_resources=planned
    )
    result = optimize_tool_workflows(graph, *inputs, limits=limits)
    assert result.selection.selected_index == 1
    assert [score.utility for score in result.training] == [
        Fraction(9, 8),
        Fraction(5, 4),
    ]
    assert result.holdout[1].utility == Fraction(5, 4)
    assert result.summary()["model_turns"] == 36
    assert result.summary()["tool_calls"] == 32
    assert result.summary()["reserved_model_turns"] == reserve
    for trial, turns in zip(result.training, (5, 4), strict=True):
        assert trial.eligible
        for trace in trial.traces:
            verify_trace(graph, trace)
            assert trace.case.inputs == {
                "outcome_matched": True,
                "calls_matched": True,
                "model_turns": turns,
                "tool_calls": 4,
            }
            assert Fraction(trace.evaluation.outputs["utility"]) == (
                2 - Fraction(turns, 8) - Fraction(4, 16)
            )
    raw = json.loads(encode(result.to_dict()))
    replayed = verify_tool_workflow_optimization(graph, *inputs, raw, limits=limits)
    assert replayed == result
    raw["training_utility"][1]["cases"][0]["case"]["inputs"]["model_turns"] = 3
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        verify_tool_workflow_optimization(graph, *inputs, raw, limits=limits)


def test_ineligible_higher_utility_cannot_select_a_shortcut(inputs):
    episode, baseline, (batch,), training, holdout = inputs
    programs = (batch, _shortcut())
    rejected = optimize_tool_workflows(
        _graph(turn_charge=1), episode, baseline, programs, training, holdout
    )
    assert [trial.utility for trial in rejected.training] == [
        Fraction(-13, 4),
        Fraction(-9, 4),
        -1,
    ]
    assert [trial.eligible for trial in rejected.training] == [True, True, False]
    assert rejected.selection.selected_index == 1
    admitted = optimize_tool_workflows(
        _graph(turn_charge=1, eligible=False),
        episode,
        baseline,
        programs,
        training,
        holdout,
    )
    assert admitted.selection.selected_index == 2
    assert admitted.selection.holdout.summary()["task_matches"]["regressed"] == 2


def test_holdout_eligibility_and_regression_leave_the_training_choice_fixed(inputs):
    episode, baseline, _, training, holdout = inputs
    candidate = _workflow("batch", text="The total is in the output.")
    training = replace(
        training,
        cases=tuple(replace(case, expected_final=None) for case in training.cases),
    )
    first, second = holdout.cases
    holdout = replace(holdout, cases=(replace(first, expected_final=None), second))
    report = optimize_tool_workflows(
        _graph(), episode, baseline, (candidate,), training, holdout
    )
    assert report.selection.selected_index == 1
    assert [trial.utility for trial in report.holdout] == [
        Fraction(9, 8),
        Fraction(1, 4),
    ]
    assert [trial.eligible for trial in report.holdout] == [True, False]
    assert report.selection.holdout.summary()["task_matches"]["regressed"] == 1


def test_selection_uses_exact_mean_before_float_serialization(inputs):
    episode, _, candidates, training, holdout = inputs
    baseline = _workflow("sequential", output=0)
    first, second = training.cases
    training = replace(
        training, cases=(first, replace(second, expected_outputs={"total": -1}))
    )
    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {
                "id": "outcome",
                "op": "input",
                "type": "boolean",
                "name": "outcome_matched",
            },
            {"id": "ok", "op": "literal", "value": 1.0000000000000002},
            {"id": "failure", "op": "literal", "value": 1},
            {"id": "score", "op": "select", "args": ["outcome", "ok", "failure"]},
        ],
        "outputs": {"utility": "score"},
    })
    result = optimize_tool_workflows(
        graph, episode, baseline, candidates, training, holdout
    )
    assert [float(trial.utility) for trial in result.training] == [1.0, 1.0]
    assert result.training[1].utility - result.training[0].utility == Fraction(1, 2**53)
    assert result.selection.selected_index == 1


def test_all_ineligible_stops_before_any_holdout_cases(inputs, monkeypatch):
    def unexpected_holdout(*_args):
        pytest.fail("eligibility rejected every program before holdout")

    monkeypatch.setattr(objective_runner, "compare_tool_workflows", unexpected_holdout)
    document = _read("delivery.workflow-utility.graph.json")
    document["nodes"].append({"id": "reject", "op": "literal", "value": False})
    document["outputs"]["eligible"] = "reject"
    with pytest.raises(FormatError, match="excluded every training program"):
        optimize_tool_workflows(DecisionGraph.from_dict(document), *inputs)


def test_exact_tie_uses_only_one_holdout_evaluation(inputs, monkeypatch):
    visited = []
    run = comparison_runner.evaluate_tool_workflow

    def observe(episode, workflow, suite):
        visited.append(workflow.fingerprint)
        return run(episode, workflow, suite)

    monkeypatch.setattr(comparison_runner, "evaluate_tool_workflow", observe)
    result = optimize_tool_workflows(_graph(turn_charge=0), *inputs)
    assert result.selection.selected_index == 0
    assert visited == [inputs[1].fingerprint]
    assert len(result.holdout) == 1


@pytest.mark.parametrize(
    "problem", ["budget", "graph-input", "graph-replay", "nonfinite"]
)
def test_invalid_objective_inputs_reject_before_running_training(
    inputs, monkeypatch, problem
):
    graph = _graph()
    report = optimize_tool_workflows(graph, *inputs).to_dict()

    def unexpected_training(*_args):
        pytest.fail("training ran before the inputs were verified")

    monkeypatch.setattr(objective_runner, "evaluate_tool_workflow", unexpected_training)
    if problem == "budget":
        with pytest.raises(FormatError, match="reserves 40 turns and 32 tool calls"):
            optimize_tool_workflows(
                graph, *inputs, limits=WorkflowSelectionLimits(39, 32)
            )
    elif problem == "graph-input":
        document = _read("delivery.workflow-utility.graph.json")
        document["nodes"][0]["name"] = "missing"
        with pytest.raises(FormatError, match="workflow objective input"):
            optimize_tool_workflows(DecisionGraph.from_dict(document), *inputs)
    elif problem == "graph-replay":
        with pytest.raises(ReplayMismatchError, match="graph identity differs"):
            verify_tool_workflow_optimization(_graph(turn_charge=2), *inputs, report)
    else:
        report["holdout_utility"][0]["mean_utility"] = float("nan")
        with pytest.raises(ReplayMismatchError, match="not finite JSON"):
            verify_tool_workflow_optimization(graph, *inputs, report)


@pytest.mark.parametrize("planned", [False, True])
def test_graph_checkpoint_locks_utility_winner_before_holdout_and_replays_exactly(
    inputs,
    planned,
):
    graph = _graph(turn_charge=1, eligible=False)
    limits = WorkflowSelectionLimits(plan_resources=planned)
    episode, baseline, (batch,), training, holdout = inputs
    arguments = (episode, baseline, (batch, _shortcut()), training, holdout)
    first = next(
        iter_tool_workflow_selection(*arguments, objective=graph, limits=limits)
    )
    assert first.selected_index is None
    assert first.holdout_reports == ()
    baseline_grade = next(iter_tool_workflow_selection(*arguments, limits=limits))
    assert first.training_reports != baseline_grade.training_reports
    frozen = list(
        iter_tool_workflow_selection(
            *arguments, objective=graph, limits=limits, resume=first, max_new_trials=2
        )
    )[-1]
    assert frozen.selected_index == 2
    assert frozen.holdout_reports == ()
    serialized = json.loads(encode(frozen.to_dict()))
    assert serialized["schema"] == "decisiongraph.tool-workflow-optimization-checkpoint.v2"
    assert serialized["graph_sha256"] == graph.fingerprint
    saved = ToolWorkflowSelectionCheckpoint.from_dict(serialized)
    assert saved == frozen
    with pytest.raises(FormatError, match="checkpoint is incomplete"):
        complete_tool_workflow_optimization(graph, *arguments, saved, limits=limits)
    baseline_holdout, final = iter_tool_workflow_selection(
        *arguments, objective=graph, limits=limits, resume=saved, max_new_trials=2
    )
    assert len(baseline_holdout.holdout_reports) == 1
    assert final.complete
    report = complete_tool_workflow_optimization(
        graph, *arguments, final, limits=limits
    )
    direct = optimize_tool_workflows(graph, *arguments, limits=limits)
    assert encode(report.to_dict()) == encode(direct.to_dict())
    assert report.selection.holdout.summary()["task_matches"]["regressed"] == 2


def test_checkpoint_rejects_graph_substitution_and_plain_rank_replay(inputs):
    graph = _graph()
    ordinary = next(iter_tool_workflow_selection(*inputs))
    assert "graph_sha256" not in ordinary.to_dict()
    saved = next(iter_tool_workflow_selection(*inputs, objective=graph))
    with pytest.raises(ReplayMismatchError, match="checkpoint inputs differ"):
        next(iter_tool_workflow_selection(*inputs, objective=graph, resume=ordinary))
    with pytest.raises(ReplayMismatchError, match="checkpoint inputs differ"):
        next(
            iter_tool_workflow_selection(
                *inputs, objective=_graph(turn_charge=2), resume=saved
            )
        )
    with pytest.raises(ReplayMismatchError, match="checkpoint inputs differ"):
        complete_tool_workflow_selection(*inputs, saved)
    value = saved.to_dict()
    value.pop("graph_sha256")
    with pytest.raises(FormatError, match="workflow objective graph SHA-256"):
        ToolWorkflowSelectionCheckpoint.from_dict(value)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("training_reports", "training report differs"),
        ("selected_index", "winner differs"),
        ("holdout_reports", "holdout report differs"),
    ],
)
def test_objective_checkpoint_detects_modified_trial_and_choice_evidence(
    inputs, mutation, message
):
    graph = _graph()
    checkpoint = list(
        iter_tool_workflow_selection(*inputs, objective=graph, max_new_trials=3)
    )[-1].to_dict()
    if mutation == "selected_index":
        checkpoint[mutation] = 0
    else:
        checkpoint[mutation][0] = "f" * 64
    saved = ToolWorkflowSelectionCheckpoint.from_dict(checkpoint)
    with pytest.raises(ReplayMismatchError, match=message):
        next(
            iter_tool_workflow_selection(
                *inputs, objective=graph, resume=saved, max_new_trials=0
            )
        )


def test_checkpoint_baseline_tie_completes_with_one_holdout_trial(inputs):
    graph = _graph(turn_charge=0)
    saved = list(
        iter_tool_workflow_selection(*inputs, objective=graph, max_new_trials=3)
    )[-1]
    assert saved.selected_index == 0
    assert saved.complete
    assert len(saved.holdout_reports) == 1
    replayed = complete_tool_workflow_optimization(graph, *inputs, saved)
    assert replayed.to_dict() == optimize_tool_workflows(graph, *inputs).to_dict()


def _cli_arguments(graph, report):
    return [
        str(graph),
        *(
            str(_EXAMPLES / name)
            for name in (
                "delivery.workflow-episode.json",
                "delivery.sequential.tool-workflow.json",
                "delivery.selection-training.tool-workflow-suite.json",
                "delivery.selection-holdout.tool-workflow-suite.json",
            )
        ),
        str(report),
        "--candidate",
        str(_EXAMPLES / "delivery.batch.tool-workflow.json"),
        "--model-turn-budget",
        "40",
        "--tool-call-budget",
        "32",
    ]


def test_cli_round_trips_graph_objective_and_exports_only_verified_workflows(
    tmp_path, capsys
):
    graph = _EXAMPLES / "delivery.workflow-utility.graph.json"
    candidate = _EXAMPLES / "delivery.batch.tool-workflow.json"
    source_bytes = graph.read_bytes()
    report = tmp_path / "delivery-optimization.json"
    winner = tmp_path / "selected.workflow.json"
    args = _cli_arguments(graph, report)
    assert main(["tool-workflow-optimize", *args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["selected_index"] == 1
    replay = ["replay-tool-workflow-optimization", *args, "--selected-out"]
    assert main([*replay, str(winner)]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 2, **summary}
    assert json.loads(winner.read_bytes()) == json.loads(candidate.read_bytes())
    assert main([*replay, str(graph)]) == 1
    assert graph.read_bytes() == source_bytes
    forged = json.loads(report.read_bytes())
    forged["training_utility"][1]["mean_utility"] = 0
    report.write_text(encode(forged), encoding="utf-8")
    winner.unlink()
    assert main([*replay, str(winner)]) == 1
    assert not winner.exists()


def test_cli_recovers_graph_optimization_and_protects_the_objective_file(
    tmp_path, capsys
):
    graph = _EXAMPLES / "delivery.workflow-utility.graph.json"
    source_bytes = graph.read_bytes()
    checkpoint = tmp_path / "delivery-checkpoint.json"
    report = tmp_path / "recovered-optimization.json"
    direct = tmp_path / "direct-optimization.json"
    args = _cli_arguments(graph, checkpoint)
    stage = ["tool-workflow-optimize-stage", *args]
    replay = ["replay-tool-workflow-optimization-stage", *args]
    assert main([*stage, "--max-new-trials", "2"]) == 0
    observed = json.loads(capsys.readouterr().out)
    assert observed["selected_index"] == 1
    assert observed["completed_training_trials"] == 2
    assert observed["completed_holdout_trials"] == 0
    assert main([*replay, "--report-out", str(report)]) == 1
    assert "checkpoint is incomplete" in capsys.readouterr().err
    assert not report.exists()
    assert main([*stage, "--resume", "--max-new-trials", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"] is True
    assert main([*replay, "--report-out", str(graph)]) == 1
    assert graph.read_bytes() == source_bytes
    assert main([*replay, "--report-out", str(report)]) == 0
    assert main(["tool-workflow-optimize", *_cli_arguments(graph, direct)]) == 0
    assert report.read_bytes() == direct.read_bytes()


def test_per_tool_cost_selects_a_cheaper_workflow_with_the_same_typed_outcomes():
    raw_episode = _read("inventory.workflow-episode.json")
    source = next(tool for tool in raw_episode["tools"] if tool["name"] == "stock")
    raw_episode["tools"].append({**source, "name": "cached_stock"})
    episode = ToolEpisode.from_dict(raw_episode)

    def workflow(tool):
        return ToolWorkflow.from_dict({
            "schema": "decisiongraph.tool-workflow.v2",
            "start": "lookup",
            "inputs": {"product": "label"},
            "steps": [
                {
                    "id": "lookup",
                    "tool": tool,
                    "arguments": {"key": {"input": "product"}},
                    "next": "ready",
                    "on_error": "missing",
                },
                {
                    "id": "ready",
                    "answer": ["Stock ready."],
                    "outputs": {"stock": {"result": "lookup"}},
                },
                {"id": "missing", "answer": ["No stock record."]},
            ],
        })

    def suite(id_, product, stock):
        return ToolWorkflowSuite.from_dict({
            "schema": "decisiongraph.tool-workflow-suite.v2",
            "id": id_,
            "cases": [
                {
                    "id": product,
                    "inputs": {"product": product},
                    "expected_outputs": {"stock": stock},
                    "expected_calls": [{"tool": "stock"}],
                }
            ],
        })

    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {
                "id": "outcome",
                "op": "input",
                "type": "boolean",
                "name": "outcome_matched",
            },
            {
                "id": "direct",
                "op": "input",
                "type": "number",
                "name": "tool_stock_calls",
            },
            {
                "id": "cache",
                "op": "input",
                "type": "number",
                "name": "tool_cached_stock_calls",
            },
            {"id": "direct_charge", "op": "literal", "value": -2},
            {"id": "cache_charge", "op": "literal", "value": -0.25},
            {
                "id": "direct_cost",
                "op": "multiply",
                "args": ["direct", "direct_charge"],
            },
            {"id": "cache_cost", "op": "multiply", "args": ["cache", "cache_charge"]},
            {"id": "utility", "op": "add", "args": ["direct_cost", "cache_cost"]},
        ],
        "outputs": {"utility": "utility", "eligible": "outcome"},
    })
    args = (
        episode,
        workflow("stock"),
        (workflow("cached_stock"),),
        suite("training", "starter", 12),
        suite("holdout", "sensor", 6),
    )
    result = optimize_tool_workflows(graph, *args)
    assert result.selection.selected_index == 1
    assert [trial.utility for trial in result.training] == [-2, Fraction(-1, 4)]
    assert [trial.utility for trial in result.holdout] == [-2, Fraction(-1, 4)]
    assert [item.metrics.tool_calls for item in result.selection.training] == [1, 1]
    assert [item.metrics.matches for item in result.selection.training] == [1, 0]
    assert [trial.eligible for trial in result.training] == [True, True]
    [base] = result.training[0].traces
    [cached] = result.training[1].traces
    assert base.case.inputs == {
        "outcome_matched": True,
        "tool_stock_calls": 1,
        "tool_cached_stock_calls": 0,
    }
    assert cached.case.inputs == {
        "outcome_matched": True,
        "tool_stock_calls": 0,
        "tool_cached_stock_calls": 1,
    }
    checkpoint = list(
        iter_tool_workflow_selection(*args, max_new_trials=4, objective=graph)
    )[-1]
    assert complete_tool_workflow_optimization(graph, *args, checkpoint) == result


def test_named_tool_counts_include_errors_and_ignore_undispatched_group_members(inputs):
    episode, baseline, candidates, training, holdout = inputs
    episode = replace(episode, limits=replace(episode.limits, tool_errors=1))
    physical = training.to_dict()
    first = physical["cases"][0]
    first["inputs"]["product"] = "missing-product"
    first["expected_stop"] = "tool_error_budget"
    del first["expected_final"]
    del first["expected_outputs"]
    first["expected_calls"] = [{"tool": "unit_price", "error": "unknown_key"}]
    training = ToolWorkflowSuite.from_dict(physical)
    graph = DecisionGraph.from_dict({
        "schema": "decisiongraph.graph.v2",
        "nodes": [
            {
                "id": "calls",
                "op": "input",
                "type": "number",
                "name": "tool_unit_price_calls",
            },
            {
                "id": "errors",
                "op": "input",
                "type": "number",
                "name": "tool_unit_price_errors",
            },
            {
                "id": "delivery",
                "op": "input",
                "type": "number",
                "name": "tool_delivery_fee_calls",
            },
            {"id": "amount", "op": "add", "args": ["calls", "delivery"]},
            {"id": "utility", "op": "subtract", "args": ["amount", "errors"]},
        ],
        "outputs": {"utility": "utility"},
    })
    result = optimize_tool_workflows(
        graph, episode, baseline, candidates, training, holdout
    )
    for score in result.training:
        failed, success = score.traces
        assert failed.case.inputs == {
            "tool_unit_price_calls": 1,
            "tool_unit_price_errors": 1,
            "tool_delivery_fee_calls": 0,
        }
        assert success.case.inputs == {
            "tool_unit_price_calls": 1,
            "tool_unit_price_errors": 0,
            "tool_delivery_fee_calls": 1,
        }
        assert score.utility == 1


def test_named_tool_metrics_require_the_tool_to_be_declared(inputs, monkeypatch):
    document = _read("delivery.workflow-utility.graph.json")
    metric = next(node for node in document["nodes"] if node["id"] == "calls")
    metric["name"] = "tool_unregistered_cost_calls"
    graph = DecisionGraph.from_dict(document)

    def unexpected_training(*_args):
        pytest.fail("an objective for an undeclared tool reached a workflow trial")

    monkeypatch.setattr(objective_runner, "evaluate_tool_workflow", unexpected_training)
    with pytest.raises(FormatError, match="tool_unregistered_cost_calls"):
        optimize_tool_workflows(graph, *inputs)
    with pytest.raises(FormatError, match="tool_unregistered_cost_calls"):
        next(iter_tool_workflow_selection(*inputs, objective=graph))
