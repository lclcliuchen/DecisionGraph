import json
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    WorkflowSelectionLimits,
    compare_tool_workflows,
    optimize_tool_workflow_batches,
    propose_tool_workflow_batches,
    verify_tool_workflow_batch_optimization,
)
from decisiongraph.tooling import workflow_batch_optimization as optimizer
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def test_proposes_independent_price_and_fee_without_changing_call_ids_or_contracts():
    baseline = ToolWorkflow.from_dict(_read("delivery.sequential.tool-workflow.json"))
    [proposal] = propose_tool_workflow_batches(baseline)
    assert proposal.call_ids == ("read_price", "read_fee")
    assert proposal.workflow.start == proposal.group_id
    assert proposal.workflow.fingerprint != baseline.fingerprint
    assert proposal.to_dict()["workflow"]["steps"][0]["calls"] == [
        {
            "id": "read_price",
            "tool": "unit_price",
            "arguments": {"key": {"input": "product"}},
        },
        {
            "id": "read_fee",
            "tool": "delivery_fee",
            "arguments": {"key": {"input": "zone"}},
        },
    ]
    episode = ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))
    suite = ToolWorkflowSuite.from_dict(
        _read("delivery.selection-training.tool-workflow-suite.json")
    )
    measured = compare_tool_workflows(episode, baseline, proposal.workflow, suite)
    assert (
        measured.baseline.metrics().matches == measured.candidate.metrics().matches == 2
    )
    assert measured.summary()["resource_delta"] == {
        "model_turns": -2,
        "model_errors": 0,
        "tool_calls": 0,
        "tool_errors": 0,
    }


@pytest.mark.parametrize("change", ["dependency", "different-error-path", "branch"])
def test_refuses_pairs_that_depend_on_the_first_result_or_route_differently(change):
    document = _read("delivery.sequential.tool-workflow.json")
    first, second, *_ = document["steps"]
    if change == "dependency":
        second["arguments"]["key"] = {"result": first["id"]}
    elif change == "different-error-path":
        second["on_error"] = "calculation_unavailable"
    else:
        first["branches"] = [{"equals": 12, "next": "catalog_unavailable"}]
    source = ToolWorkflow.from_dict(document)
    expected = [("read_fee", "subtotal")] if change == "different-error-path" else []
    assert [item.call_ids for item in propose_tool_workflow_batches(source)] == expected


def test_multiple_incoming_paths_for_second_call_prevent_grouping():
    raw = _read("delivery.sequential.tool-workflow.json")
    raw["start"] = "choose"
    raw["steps"][2]["arguments"]["left"] = {"input": "quantity"}
    raw["steps"].insert(
        0,
        {
            "id": "choose",
            "tool": "unit_price",
            "arguments": {"key": {"input": "product"}},
            "next": "read_price",
            "on_error": "catalog_unavailable",
            "branches": [{"equals": 12, "next": "read_fee"}],
        },
    )
    assert propose_tool_workflow_batches(ToolWorkflow.from_dict(raw)) == ()


def test_redirects_branches_and_error_edges_without_reusing_step_ids():
    raw = _read("delivery.sequential.tool-workflow.json")
    for step in raw["steps"]:
        if step["id"] == "catalog_unavailable":
            step["id"] = "batch_1"
        if step.get("on_error") == "catalog_unavailable":
            step["on_error"] = "batch_1"
    raw["start"] = "choose"
    raw["steps"].insert(
        0,
        {
            "id": "choose",
            "tool": "unit_price",
            "arguments": {"key": {"input": "product"}},
            "next": "read_price",
            "on_error": "read_price",
            "branches": [{"equals": 12, "next": "read_price"}],
        },
    )
    [proposal] = propose_tool_workflow_batches(ToolWorkflow.from_dict(raw))
    assert proposal.group_id == "batch_2"
    assert proposal.workflow.start == "choose"
    first, group, *_ = proposal.workflow.to_dict()["steps"]
    assert (
        first["next"] == first["on_error"] == first["branches"][0]["next"] == "batch_2"
    )
    assert group["on_error"] == "batch_1"


def test_proposal_order_conforms_to_explicit_bound_and_preserves_input_message():
    document = {
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "first",
        "inputs": {"product": "label"},
        "input_message": ["Order for ", {"input": "product"}],
        "steps": [
            {
                "id": name,
                "tool": "unit_price",
                "arguments": {"key": {"input": "product"}},
                "next": successor,
                "on_error": "failed",
            }
            for name, successor in (
                ("first", "second"),
                ("second", "third"),
                ("third", "done"),
            )
        ]
        + [
            {"id": "done", "answer": ["Completed."]},
            {"id": "failed", "answer": ["Unavailable."]},
        ],
    }
    workflow = ToolWorkflow.from_dict(document)
    proposals = propose_tool_workflow_batches(workflow)
    assert [proposal.call_ids for proposal in proposals] == [
        ("first", "second"),
        ("second", "third"),
    ]
    assert propose_tool_workflow_batches(workflow, max_candidates=1) == proposals[:1]
    assert all(
        proposal.workflow.input_message == workflow.input_message
        for proposal in proposals
    )
    longer = propose_tool_workflow_batches(workflow, max_group_size=3)
    assert [proposal.call_ids for proposal in longer] == [
        ("first", "second", "third"),
        ("first", "second"),
        ("second", "third"),
    ]
    assert len(longer[0].workflow.to_dict()["steps"][0]["calls"]) == 3
    dependent = workflow.to_dict()
    dependent["steps"][2]["arguments"]["key"] = {"result": "first"}
    still_independent = propose_tool_workflow_batches(
        ToolWorkflow.from_dict(dependent), max_group_size=3
    )
    assert [proposal.call_ids for proposal in still_independent] == [
        ("first", "second"),
        ("second", "third"),
    ]


@pytest.fixture
def delivery():
    return (
        ToolEpisode.from_dict(_read("delivery.workflow-episode.json")),
        ToolWorkflow.from_dict(_read("delivery.sequential.tool-workflow.json")),
        ToolWorkflowSuite.from_dict(
            _read("delivery.selection-training.tool-workflow-suite.json")
        ),
        ToolWorkflowSuite.from_dict(
            _read("delivery.selection-holdout.tool-workflow-suite.json")
        ),
    )


def _with_unknown_order(split):
    raw = split.to_dict()
    first = raw["cases"][0]
    first["inputs"]["product"] = "unknown-product"
    first["expected_final"] = "A quote needs a known product and delivery zone."
    first["expected_calls"] = [{"tool": "unit_price", "error": "unknown_key"}]
    return ToolWorkflowSuite.from_dict(raw)


@pytest.mark.parametrize(("reserve", "planned"), [(40, False), (36, True)])
def test_selects_and_replays_a_faster_batch_with_identical_dispatch_and_results(
    delivery,
    reserve,
    planned,
):
    limits = WorkflowSelectionLimits(
        model_turns=reserve, tool_calls=32, plan_resources=planned
    )
    report = optimize_tool_workflow_batches(*delivery, limits=limits)
    assert report.selected_index == 0
    assert report.workflow == report.proposals[0].workflow
    assert report.training[0].saved_turns == report.holdout.saved_turns == 2
    assert report.training[0].differences == report.holdout.differences == ()
    assert report.summary()["model_turns"] == 36
    assert report.summary()["tool_calls"] == 32
    assert report.summary()["reserved_model_turns"] == reserve
    raw = json.loads(encode(report.to_dict()))
    assert "max_group_size" not in raw
    assert (
        verify_tool_workflow_batch_optimization(*delivery, raw, limits=limits) == report
    )
    raw["training"][0]["saved_model_turns"] = 5
    with pytest.raises(ReplayMismatchError, match="differs from deterministic replay"):
        verify_tool_workflow_batch_optimization(*delivery, raw, limits=limits)


def test_heldout_failure_conservatively_retires_faster_training_batch(delivery):
    episode, baseline, training, holdout = delivery
    holdout = _with_unknown_order(holdout)
    report = optimize_tool_workflow_batches(episode, baseline, training, holdout)
    assert report.selected_index == 0
    assert report.training[0].improved
    assert report.holdout.saved_turns == 1
    [changed] = report.holdout.differences
    assert changed.case_id == holdout.cases[0].id
    assert changed.observations == ("dispatch",)
    assert report.holdout_baseline.metrics.matches == 2
    assert report.holdout.trial.metrics.matches == 1
    assert report.workflow == baseline
    assert report.summary()["accepted"] is False


def test_training_dispatch_change_keeps_baseline_and_does_not_run_candidate_holdout(
    delivery, monkeypatch
):
    episode, baseline, training, holdout = delivery
    training = _with_unknown_order(training)
    run = optimizer.evaluate_tool_workflow
    called = []

    def observe(episode, workflow, suite):
        called.append((workflow.fingerprint, suite.fingerprint))
        return run(episode, workflow, suite)

    monkeypatch.setattr(optimizer, "evaluate_tool_workflow", observe)
    report = optimize_tool_workflow_batches(episode, baseline, training, holdout)
    assert report.selected_index is None
    assert report.training[0].differences[0].observations == ("dispatch",)
    assert called == [
        (baseline.fingerprint, training.fingerprint),
        (report.proposals[0].workflow.fingerprint, training.fingerprint),
        (baseline.fingerprint, holdout.fingerprint),
    ]
    assert report.workflow == baseline


def test_batch_optimizer_leaves_existing_group_when_it_cannot_propose_another(delivery):
    episode, _, training, holdout = delivery
    workflow = ToolWorkflow.from_dict(_read("delivery.batch.tool-workflow.json"))
    result = optimize_tool_workflow_batches(episode, workflow, training, holdout)
    assert result.selected_index is None
    assert result.proposals == result.training == ()
    assert result.workflow == workflow
    assert result.summary()["model_turns"] == 16
    assert result.summary()["accepted"] is False


def test_batch_optimizer_reserves_budget_before_trial_and_checks_report_inputs(
    delivery, monkeypatch
):
    raw = optimize_tool_workflow_batches(*delivery).to_dict()

    def unexpected(*_args):
        pytest.fail("trials began without verified inputs and sufficient budget")

    monkeypatch.setattr(optimizer, "evaluate_tool_workflow", unexpected)
    with pytest.raises(FormatError, match="reserves 40 turns and 32 tool calls"):
        optimize_tool_workflow_batches(
            *delivery, limits=WorkflowSelectionLimits(39, 32)
        )
    with pytest.raises(ReplayMismatchError, match="inputs differ"):
        verify_tool_workflow_batch_optimization(*delivery, raw, max_candidates=1)


def test_four_independent_catalog_calls_preserve_outputs_and_reduce_turns():
    inputs = (
        ToolEpisode.from_dict(_read("inventory.workflow-episode.json")),
        ToolWorkflow.from_dict(
            _read("inventory.product-comparison.tool-workflow.json")
        ),
        ToolWorkflowSuite.from_dict(
            _read("inventory.product-comparison-training.tool-workflow-suite.json")
        ),
        ToolWorkflowSuite.from_dict(
            _read("inventory.product-comparison-holdout.tool-workflow-suite.json")
        ),
    )
    limits = WorkflowSelectionLimits(60, 48)
    result = optimize_tool_workflow_batches(
        *inputs, max_candidates=3, max_group_size=4, limits=limits
    )
    assert [trial.saved_turns for trial in result.training] == [6, 4, 2]
    assert [len(proposal.call_ids) for proposal in result.proposals] == [4, 3, 2]
    assert result.selected_index == 0
    assert result.holdout.trial.metrics.matches == 2
    assert result.holdout.trial.metrics.model_turns == 4
    assert result.holdout.trial.metrics.tool_calls == 8
    assert result.holdout.differences == ()
    assert result.summary()["model_turns"] == 42
    assert result.summary()["tool_calls"] == 48
    report = result.to_dict()
    assert report["max_group_size"] == 4
    replay = verify_tool_workflow_batch_optimization(
        *inputs, report, max_candidates=3, max_group_size=4, limits=limits
    )
    assert replay == result
    with pytest.raises(ReplayMismatchError, match="inputs differ"):
        verify_tool_workflow_batch_optimization(
            *inputs, report, max_candidates=3, max_group_size=3, limits=limits
        )


@pytest.mark.parametrize(
    ("holdout", "accepted"),
    [
        ("delivery.selection-holdout.tool-workflow-suite.json", True),
        ("delivery.batching-risk.tool-workflow-suite.json", False),
    ],
)
def test_cli_replays_batch_trial_and_exports_only_the_accepted_workflow(
    tmp_path, capsys, holdout, accepted
):
    baseline = _EXAMPLES / "delivery.sequential.tool-workflow.json"
    source = baseline.read_bytes()
    output = tmp_path / "batch-optimization.json"
    selected = tmp_path / "selected.tool-workflow.json"
    args = [
        str(_EXAMPLES / "delivery.workflow-episode.json"),
        str(baseline),
        str(_EXAMPLES / "delivery.selection-training.tool-workflow-suite.json"),
        str(_EXAMPLES / holdout),
        str(output),
        "--model-turn-budget",
        "40",
        "--tool-call-budget",
        "32",
    ]
    assert main(["tool-workflow-batch-optimize", *args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["accepted"] is accepted
    assert summary["selected_index"] == 0
    replay = ["replay-tool-workflow-batch-optimization", *args, "--selected-out"]
    assert main([*replay, str(baseline)]) == 1
    assert baseline.read_bytes() == source
    assert main([*replay, str(selected)]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 2, **summary}
    chosen = ToolWorkflow.from_dict(json.loads(selected.read_bytes()))
    assert chosen.fingerprint == summary["workflow_sha256"]
    assert (chosen == ToolWorkflow.from_dict(json.loads(source))) is not accepted
    document = json.loads(output.read_bytes())
    document["summary"]["accepted"] = not accepted
    output.write_text(encode(document), encoding="utf-8")
    saved = selected.read_bytes()
    assert main([*replay, str(selected)]) == 1
    assert selected.read_bytes() == saved


def test_cli_binds_the_four_call_search_limit_and_exports_the_completed_group(
    tmp_path, capsys
):
    report = tmp_path / "catalog-batch.json"
    selected = tmp_path / "catalog-group.workflow.json"
    inputs = [
        str(_EXAMPLES / filename)
        for filename in (
            "inventory.workflow-episode.json",
            "inventory.product-comparison.tool-workflow.json",
            "inventory.product-comparison-training.tool-workflow-suite.json",
            "inventory.product-comparison-holdout.tool-workflow-suite.json",
        )
    ]
    args = [
        *inputs,
        str(report),
        "--max-candidates",
        "3",
        "--model-turn-budget",
        "60",
        "--tool-call-budget",
        "48",
    ]
    limit = ["--max-group-size", "4"]
    assert main(["tool-workflow-batch-optimize", *args, *limit]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["holdout_saved_model_turns"] == 6
    replay = [
        "replay-tool-workflow-batch-optimization",
        *args,
        "--selected-out",
        str(selected),
    ]
    assert main(replay) == 1
    assert "inputs differ" in capsys.readouterr().err
    assert not selected.exists()
    assert main([*replay, *limit]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 4, **summary}
    workflow = json.loads(selected.read_bytes())
    assert [call["tool"] for call in workflow["steps"][0]["calls"]] == [
        "stock",
        "price",
        "stock",
        "price",
    ]
