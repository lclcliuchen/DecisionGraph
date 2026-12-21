import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from decisiongraph import Case, DecisionGraph, run_case, summarize_traces
from decisiongraph.cli import main
from decisiongraph.records import read_records, write_traces

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "admission.graph.json"
CASES = EXAMPLES / "admission.cases.jsonl"


def _traces(tmp_path):
    graph = DecisionGraph.load(GRAPH)
    cases = [case for _, case in read_records(CASES, Case.from_dict)]
    traces = [run_case(graph, case) for case in cases]
    path = tmp_path / "admission.trace.jsonl"
    write_traces(path, traces)
    return graph, traces, path


def test_summarize_traces_reports_outputs_and_steps(tmp_path):
    graph, traces, path = _traces(tmp_path)
    report = summarize_traces(path)
    steps = [len(trace.evaluation.steps) for trace in traces]
    numbers = [trace.evaluation.outputs["remaining"] for trace in traces]
    assert report["cases"] == 3
    assert report["labeled_cases"] == 3
    assert report["graph_sha256"] == [graph.fingerprint]
    assert report["steps"] == {
        "total": sum(steps),
        "minimum": min(steps),
        "maximum": max(steps),
    }
    assert report["outputs"]["decision"] == {
        "cases": 3,
        "kinds": {"label": 3},
        "distinct_labels": 2,
    }
    numeric = report["outputs"]["remaining"]
    assert numeric["cases"] == 3
    assert numeric["kinds"] == {"number": 3}
    assert numeric["minimum"] == min(numbers)
    assert numeric["maximum"] == max(numbers)
    assert numeric["mean"] == sum(numbers) / len(numbers)


def test_summarize_traces_handles_empty_files(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    report = summarize_traces(path)
    assert report == {
        "cases": 0,
        "labeled_cases": 0,
        "graph_sha256": [],
        "steps": {"total": 0, "minimum": None, "maximum": None},
        "outputs": {},
    }


def test_summarize_traces_cli_matches_api(tmp_path):
    _, _, path = _traces(tmp_path)
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        status = main(["summarize-traces", str(path)])
    assert status == 0
    assert stderr.getvalue() == ""
    assert json.loads(stdout.getvalue()) == summarize_traces(path)
