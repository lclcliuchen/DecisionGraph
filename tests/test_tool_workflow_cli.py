import json
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.tooling.workflow import _WorkflowTransport

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_workflow_cli_uses_observations_and_verifies_bound_inputs(tmp_path, capsys):
    trace = tmp_path / "quote.json"
    inputs = tmp_path / "order.json"
    inputs.write_bytes((_EXAMPLES / "inventory.workflow-inputs.json").read_bytes())
    args = [
        str(_EXAMPLES / "inventory.workflow-episode.json"),
        str(_EXAMPLES / "inventory.tool-workflow.json"),
        str(inputs),
        str(trace),
    ]
    assert main(["tool-workflow-run", *args]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["final_text"] == "Order total: 72.0."
    assert result["tool_calls"] == 4
    assert main(["replay-tool-workflow", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 1, **result}

    saved = trace.read_bytes()
    inputs.write_text('{"product":"sensor","quantity":2}', encoding="utf-8")
    assert main(["replay-tool-workflow", *args]) == 1
    assert "binding differs" in capsys.readouterr().err
    assert trace.read_bytes() == saved
    assert main(["tool-workflow-run", *args]) == 0
    assert json.loads(capsys.readouterr().out)["final_text"] == "Order total: 19.0."


def test_workflow_cli_cannot_replace_input_document(tmp_path, capsys):
    inputs = tmp_path / "order.json"
    source = (_EXAMPLES / "inventory.workflow-inputs.json").read_bytes()
    inputs.write_bytes(source)
    assert (
        main([
            "tool-workflow-run",
            str(_EXAMPLES / "inventory.workflow-episode.json"),
            str(_EXAMPLES / "inventory.tool-workflow.json"),
            str(inputs),
            str(inputs),
        ])
        == 1
    )
    assert "overwrite input" in capsys.readouterr().err
    assert inputs.read_bytes() == source


def test_interrupted_workflow_cli_replays_the_saved_prefix_and_exports_identical_trace(
    tmp_path, capsys, monkeypatch
):
    checkpoint = tmp_path / "quote.checkpoint.json"
    restored = tmp_path / "restored.json"
    direct = tmp_path / "direct.json"
    inputs = [
        str(_EXAMPLES / "inventory.workflow-episode.json"),
        str(_EXAMPLES / "inventory.tool-workflow.json"),
        str(_EXAMPLES / "inventory.workflow-inputs.json"),
    ]
    stage = ["tool-workflow-stage", *inputs, str(checkpoint)]
    calls = 0
    complete = _WorkflowTransport.complete

    def interrupt_after_two_attempts(self, request):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupted workflow during third attempt")
        return complete(self, request)

    with monkeypatch.context() as scoped:
        scoped.setattr(_WorkflowTransport, "complete", interrupt_after_two_attempts)
        with pytest.raises(RuntimeError, match="interrupted workflow"):
            main([*stage, "--max-new-attempts", "5"])
    assert len(json.loads(checkpoint.read_text(encoding="utf-8"))["attempts"]) == 2

    replay = [
        "replay-tool-workflow-stage",
        *inputs,
        str(checkpoint),
        "--trace",
        str(restored),
    ]
    assert main(replay) == 1
    assert "incomplete" in capsys.readouterr().err
    assert not restored.exists()
    assert main([*stage, "--resume", "--max-new-attempts", "3"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["complete"]
    assert summary["attempts"] == 5
    assert main(replay) == 0
    assert main(["tool-workflow-run", *inputs, str(direct)]) == 0
    assert restored.read_bytes() == direct.read_bytes()


def test_workflow_cli_checkpoint_rejects_a_forged_tool_result_before_resuming(
    tmp_path, capsys
):
    checkpoint = tmp_path / "quote.checkpoint.json"
    stage = [
        "tool-workflow-stage",
        str(_EXAMPLES / "inventory.workflow-episode.json"),
        str(_EXAMPLES / "inventory.tool-workflow.json"),
        str(_EXAMPLES / "inventory.workflow-inputs.json"),
        str(checkpoint),
    ]
    assert main(stage) == 0
    capsys.readouterr()
    forged = json.loads(checkpoint.read_text(encoding="utf-8"))
    forged["attempts"][0]["tool_results"][0]["value"] = 13
    checkpoint.write_text(json.dumps(forged), encoding="utf-8")
    saved = checkpoint.read_bytes()
    assert main([*stage, "--resume"]) == 1
    assert "attempt 1 differs" in capsys.readouterr().err
    assert checkpoint.read_bytes() == saved


def test_workflow_cli_scores_storage_and_rejects_changed_grading(tmp_path, capsys):
    report = tmp_path / "report.json"
    suite = tmp_path / "suite.json"
    suite.write_bytes((_EXAMPLES / "inventory.tool-workflow-suite.json").read_bytes())
    sources = [
        str(_EXAMPLES / "inventory.workflow-episode.json"),
        str(_EXAMPLES / "inventory.tool-workflow.json"),
        str(suite),
    ]
    args = [*sources, str(report)]
    assert main(["tool-workflow-evaluate", *args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["matches"] == summary["outcomes_matched"] == 6
    assert summary["tool_calls"] == 15
    assert main(["replay-tool-workflow-evaluation", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 6, **summary}
    assert main(["tool-workflow-evaluate", *sources, str(suite)]) == 1
    assert "overwrite input" in capsys.readouterr().err

    saved = report.read_bytes()
    spec = json.loads(suite.read_text(encoding="utf-8"))
    spec["cases"][0]["expected_final"] = "Order total: 70.0."
    suite.write_text(json.dumps(spec), encoding="utf-8")
    assert main(["replay-tool-workflow-evaluation", *args]) == 1
    assert "inputs differ" in capsys.readouterr().err
    assert report.read_bytes() == saved

    del spec["cases"][0]["expected_final"]
    suite.write_text(json.dumps(spec), encoding="utf-8")
    assert main(["tool-workflow-evaluate", *args]) == 1
    assert "expects final text" in capsys.readouterr().err
    assert report.read_bytes() == saved


def test_workflow_evaluation_cli_resumes_within_the_second_case(
    tmp_path, capsys, monkeypatch
):
    checkpoint = tmp_path / "evaluation.checkpoint.json"
    report = tmp_path / "evaluation.json"
    direct = tmp_path / "direct.json"
    sources = [
        str(_EXAMPLES / "inventory.workflow-episode.json"),
        str(_EXAMPLES / "inventory.tool-workflow.json"),
        str(_EXAMPLES / "inventory.tool-workflow-suite.json"),
    ]
    stage = ["tool-workflow-evaluate-stage", *sources, str(checkpoint)]
    replay = ["replay-tool-workflow-evaluation-stage", *sources, str(checkpoint)]
    complete = _WorkflowTransport.complete
    attempts = 0

    def interrupt_in_second_case(self, request):
        nonlocal attempts
        attempts += 1
        if attempts == 8:
            raise RuntimeError("interrupted evaluation in the second case")
        return complete(self, request)

    with monkeypatch.context() as scoped:
        scoped.setattr(_WorkflowTransport, "complete", interrupt_in_second_case)
        with pytest.raises(RuntimeError, match="interrupted evaluation"):
            main([*stage, "--max-new-attempts", "21"])

    assert main(replay) == 0
    partial = json.loads(capsys.readouterr().out)
    assert partial["completed_cases"] == 1
    assert partial["attempts"] == 7
    assert not partial["complete"]
    assert main([*replay, "--report", str(report)]) == 1
    assert "checkpoint is incomplete" in capsys.readouterr().err
    assert not report.exists()

    assert main([*stage, "--resume", "--max-new-attempts", "14"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["completed_cases"] == 6
    assert summary["attempts"] == 21
    assert summary["complete"]
    assert main([*replay, "--report", str(report)]) == 0
    assert main(["tool-workflow-evaluate", *sources, str(direct)]) == 0
    assert report.read_bytes() == direct.read_bytes()


def test_workflow_cli_compares_paired_cases_and_verifies_report(tmp_path, capsys):
    report = tmp_path / "comparison.json"
    source = [
        str(_EXAMPLES / name)
        for name in (
            "inventory.workflow-episode.json",
            "inventory.quote-only.workflow.json",
            "inventory.tool-workflow.json",
            "inventory.tool-workflow-suite.json",
        )
    ]
    args = [*source, str(report)]
    assert main(["tool-workflow-compare", *args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["outcomes"] == {"improved": 3, "regressed": 0, "unchanged": 3}
    assert summary["resource_delta"]["tool_calls"] == 6
    assert main(["replay-tool-workflow-comparison", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 6, **summary}

    previous = report.read_bytes()
    switched = [source[0], source[2], source[1], source[3], str(report)]
    assert main(["replay-tool-workflow-comparison", *switched]) == 1
    assert "inputs differ" in capsys.readouterr().err
    assert report.read_bytes() == previous
    suite = Path(source[-1]).read_bytes()
    assert main(["tool-workflow-compare", *source, source[-1]]) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert Path(source[-1]).read_bytes() == suite
