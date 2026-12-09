import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, encode
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    diagnose_tool_workflow_evaluation,
    evaluate_tool_workflow,
    verify_tool_workflow_diagnostics,
)

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def inventory():
    return (
        ToolEpisode.from_dict(_read("inventory.workflow-episode.json")),
        ToolWorkflow.from_dict(_read("inventory.tool-workflow.json")),
        ToolWorkflowSuite.from_dict(_read("inventory.tool-workflow-suite.json")),
    )


def _diagnose(episode, workflow, suite):
    evaluation = evaluate_tool_workflow(episode, workflow, suite)
    result = diagnose_tool_workflow_evaluation(
        episode, workflow, suite, evaluation.to_dict()
    )
    assert [row.matched for row in result.cases] == [
        row.matched for row in evaluation.results
    ]
    assert [row.trace_fingerprint for row in result.cases] == [
        document_hash(row.trace.to_dict()) for row in evaluation.results
    ]
    assert result.evaluation_fingerprint == document_hash(evaluation.to_dict())
    return result


def test_diagnostics_reports_only_the_first_dispatched_call_divergence(inventory):
    episode, _, suite = inventory
    workflow = ToolWorkflow.from_dict(_read("inventory.quote-only.workflow.json"))
    result = _diagnose(episode, workflow, suite)
    assert result.summary() == {
        "cases": 6,
        "matches": 0,
        "outcome_failures": 3,
        "call_failures": 6,
        "evaluation_sha256": result.evaluation_fingerprint,
    }
    first = result.cases[0]
    assert first.outcome_mismatches == ()
    assert first.call_mismatch.to_dict() == {
        "issue": "tool_name",
        "index": 0,
        "expected": {"tool": "stock"},
        "actual": {"tool": "price"},
        "model_turn": 1,
        "call_id": "workflow-read_price",
    }


def test_reports_missing_type_value_and_text_without_flagging_inclusive_tolerance():
    episode = ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))
    program = _read("delivery.batch.tool-workflow.json")
    quote = next(step for step in program["steps"] if step["id"] == "quote")
    quote["outputs"] = {
        "estimated_total": {"result": "total"},
        "precise_total": {"result": "total"},
        "available": True,
        "dispatch": "standard",
    }
    task = _read("delivery.selection-training.tool-workflow-suite.json")
    first = task["cases"][0]
    first["expected_final"] = "The requested quote has a special notice."
    first["expected_outputs"] = {
        "precise_total": 79.25,
        "estimated_total": 79.125,
        "available": 1,
        "promotion": False,
        "dispatch": "priority",
    }
    first["output_tolerances"] = {
        "estimated_total": {"abs_tol": 0.125},
        "precise_total": {"abs_tol": 0.125},
    }
    task["cases"] = [first]
    result = _diagnose(
        episode, ToolWorkflow.from_dict(program), ToolWorkflowSuite.from_dict(task)
    )
    [case] = result.cases
    assert case.call_mismatch is None
    assert [item.to_dict() for item in case.outcome_mismatches] == [
        {
            "issue": "final_text",
            "expected": "The requested quote has a special notice.",
            "actual": "Delivered total: 79.0.",
        },
        {
            "issue": "output_type",
            "output": "available",
            "expected": 1.0,
            "actual": True,
        },
        {
            "issue": "output_value",
            "output": "dispatch",
            "expected": "priority",
            "actual": "standard",
        },
        {
            "issue": "output_value",
            "output": "precise_total",
            "expected": 79.25,
            "actual": 79.0,
            "tolerance": {"abs_tol": 0.125, "rel_tol": 0.0},
        },
        {
            "issue": "missing_output",
            "output": "promotion",
            "expected": False,
            "actual": None,
        },
    ]
    assert case.outcome_mismatches[1].actual is True


def test_budget_cutoff_excludes_announced_but_undispatched_calls(inventory):
    episode, workflow, suite = inventory
    episode = replace(episode, limits=replace(episode.limits, tool_calls=1))
    one = replace(suite, cases=suite.cases[:1])
    evaluation = evaluate_tool_workflow(episode, workflow, one)
    final_attempt = evaluation.results[0].trace.transcript.attempts[-1]
    assert final_attempt.reply.calls[0].name == "eligible"
    assert final_attempt.tool_results == ()
    [diag] = _diagnose(episode, workflow, one).cases
    assert [mismatch.to_dict() for mismatch in diag.outcome_mismatches] == [
        {"issue": "stop_reason", "expected": "completed", "actual": "tool_call_budget"}
    ]
    assert diag.call_mismatch.to_dict() == {
        "issue": "missing_call",
        "index": 1,
        "expected": {"tool": "eligible"},
        "actual": None,
        "call_id": None,
        "model_turn": None,
    }


@pytest.mark.parametrize(
    ("case_index", "calls", "reason", "result"),
    [
        (2, [], "unexpected_call", {"tool": "stock"}),
        (
            4,
            [{"tool": "stock"}],
            "tool_error",
            {"tool": "stock", "error": "unknown_key"},
        ),
    ],
)
def test_gives_call_identity_for_unexpected_dispatch_or_error(
    inventory, case_index, calls, reason, result
):
    episode, workflow, suite = inventory
    raw = suite.to_dict()
    case = raw["cases"][case_index]
    raw["cases"] = [{**case, "expected_calls": calls}]
    [diag] = _diagnose(episode, workflow, ToolWorkflowSuite.from_dict(raw)).cases
    assert diag.outcome_mismatches == ()
    assert diag.call_mismatch.issue == reason
    assert diag.call_mismatch.index == 0
    assert diag.call_mismatch.model_turn == 1
    assert diag.call_mismatch.call_id == "workflow-read_stock"
    assert diag.call_mismatch.actual.to_dict() == result


def test_reports_the_call_index_and_turn_inside_a_dispatched_group():
    episode = ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))
    workflow = ToolWorkflow.from_dict(_read("delivery.batch.tool-workflow.json"))
    raw = _read("delivery.selection-training.tool-workflow-suite.json")
    first = raw["cases"][0]
    first["expected_calls"][1] = {"tool": "multiply"}
    raw["cases"] = [first]
    [diag] = _diagnose(episode, workflow, ToolWorkflowSuite.from_dict(raw)).cases
    assert diag.call_mismatch.to_dict() == {
        "issue": "tool_name",
        "index": 1,
        "expected": {"tool": "multiply"},
        "actual": {"tool": "delivery_fee"},
        "model_turn": 1,
        "call_id": "workflow-read_fee",
    }


def test_replay_binds_both_the_evaluation_and_its_diagnoses(inventory):
    episode, workflow, suite = inventory
    source = evaluate_tool_workflow(*inventory).to_dict()
    result = diagnose_tool_workflow_evaluation(*inventory, source)
    recorded = json.loads(encode(result.to_dict()))
    assert verify_tool_workflow_diagnostics(*inventory, source, recorded) == result
    assert result.summary()["matches"] == 6
    assert all(row.call_mismatch is None for row in result.cases)
    assert all(row.outcome_mismatches == () for row in result.cases)
    recorded["cases"][0]["matched"] = False
    with pytest.raises(ReplayMismatchError, match="diagnostics differ"):
        verify_tool_workflow_diagnostics(*inventory, source, recorded)
    forged = evaluate_tool_workflow(*inventory).to_dict()
    forged["cases"][0]["matched"] = False
    with pytest.raises(ReplayMismatchError, match="evaluation differs"):
        diagnose_tool_workflow_evaluation(*inventory, forged)
    later = replace(suite, cases=suite.cases[1:])
    with pytest.raises(ReplayMismatchError, match="diagnostic inputs differ"):
        verify_tool_workflow_diagnostics(episode, workflow, later, source, recorded)


def test_cli_diagnoses_verified_report_and_rejects_forged_diagnostics(tmp_path, capsys):
    report = tmp_path / "quotes.report.json"
    diagnostics = tmp_path / "quotes.diagnostics.json"
    args = [
        str(_EXAMPLES / "inventory.workflow-episode.json"),
        str(_EXAMPLES / "inventory.quote-only.workflow.json"),
        str(_EXAMPLES / "inventory.tool-workflow-suite.json"),
        str(report),
    ]
    assert main(["tool-workflow-evaluate", *args]) == 0
    capsys.readouterr()
    payload = report.read_bytes()
    assert main(["tool-workflow-diagnose", *args, str(diagnostics)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["outcome_failures"] == 3
    assert summary["call_failures"] == 6
    replay = ["replay-tool-workflow-diagnostics", *args, str(diagnostics)]
    assert main(replay) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 6, **summary}
    assert main(["tool-workflow-diagnose", *args, str(report)]) == 1
    assert report.read_bytes() == payload
    forged = json.loads(diagnostics.read_bytes())
    forged["cases"][0]["call_mismatch"]["model_turn"] = 2
    diagnostics.write_text(encode(forged), encoding="utf-8")
    assert main(replay) == 1
    assert "workflow diagnostics differ" in capsys.readouterr().err
