import io
import json
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path

from decisiongraph import Case, DecisionGraph, Evaluation, Step, compare_traces, run_case
from decisiongraph.cli import main
from decisiongraph.records import read_records, write_traces

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "admission.graph.json"
CASES = EXAMPLES / "admission.cases.jsonl"


def _write_pair(tmp_path):
    graph = DecisionGraph.load(GRAPH)
    cases = [case for _, case in read_records(CASES, Case.from_dict)]
    baseline = [run_case(graph, case) for case in cases]
    changed = baseline[2]
    outputs = dict(changed.evaluation.outputs)
    outputs["decision"] = "accept"
    steps = tuple(
        Step(step.node, "accept" if step.node == "decision" else step.value)
        for step in changed.evaluation.steps
    )
    candidate = [
        baseline[0],
        replace(
            changed,
            evaluation=Evaluation(outputs, steps),
        ),
        run_case(
            graph,
            Case.from_dict(
                {
                    "id": "extra",
                    "inputs": {
                        "estimated_cost": 5,
                        "budget_limit": 8,
                        "reviewed": True,
                    },
                }
            ),
        ),
    ]
    baseline_path = tmp_path / "baseline.trace.jsonl"
    candidate_path = tmp_path / "candidate.trace.jsonl"
    write_traces(baseline_path, baseline)
    write_traces(candidate_path, candidate)
    return graph, baseline_path, candidate_path


def test_compare_traces_reports_case_and_output_changes(tmp_path):
    graph, baseline, candidate = _write_pair(tmp_path)
    report = compare_traces(baseline, candidate)
    steps_per_case = len(
        graph.evaluate(
            {"estimated_cost": 5, "budget_limit": 8, "reviewed": True}
        ).steps
    )
    assert report["baseline"] == {
        "cases": 3,
        "steps": 3 * steps_per_case,
        "graph_sha256": [graph.fingerprint],
    }
    assert report["candidate"]["cases"] == 3
    assert report["added"] == ["extra"]
    assert report["removed"] == ["over-budget"]
    assert report["unchanged"] == 1
    (changed,) = report["changed"]
    assert changed == {
        "case_id": "not-reviewed",
        "changed_outputs": ["decision"],
        "added_outputs": [],
        "removed_outputs": [],
        "steps_changed": True,
    }
    detailed = compare_traces(baseline, candidate, details=True)
    detail = detailed["changed"][0]
    assert detail["outputs"] == [
        {"name": "decision", "baseline": "hold", "candidate": "accept"}
    ]
    assert detail["step_counts"]["baseline"] == detail["step_counts"]["candidate"]


def test_compare_traces_cli_reports_details(tmp_path):
    _, baseline, candidate = _write_pair(tmp_path)
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        status = main(
            ["compare-traces", str(baseline), str(candidate), "--details"]
        )
    assert status == 0
    assert stderr.getvalue() == ""
    assert json.loads(stdout.getvalue()) == compare_traces(
        baseline, candidate, details=True
    )
