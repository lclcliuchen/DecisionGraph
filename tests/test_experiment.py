import io
import json
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from decisiongraph import (
    Case,
    DecisionGraph,
    FormatError,
    Trace,
    run_case,
    score_traces,
    summarize_graph,
    verify_trace,
)
from decisiongraph.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "admission.graph.json"
CASES = EXAMPLES / "admission.cases.jsonl"


class TestExperiment:
    def invoke(self, *argv):
        output, error = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(error):
            status = main([str(arg) for arg in argv])
        return status, output.getvalue(), error.getvalue()

    def test_cli_runs_replays_and_scores_identical_recordings(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            status, detail, _ = self.invoke("inspect", GRAPH)
            assert status == 0
            assert json.loads(detail)["outputs"] == {
                "decision": "label",
                "remaining": "number",
            }
            assert self.invoke("run", GRAPH, CASES, trace) == (0, '{"written":3}\n', "")
            first = trace.read_bytes()
            assert self.invoke("run", GRAPH, CASES, trace)[0] == 0
            assert first == trace.read_bytes()
            assert self.invoke("replay", GRAPH, trace) == (0, '{"verified":3}\n', "")
            status, detail, _ = self.invoke("score", trace)
            assert status == 0
            assert json.loads(detail) == {
                "cases": 3,
                "labeled_cases": 3,
                "matched_cases": 3,
                "case_accuracy": 1.0,
                "matched_outputs": 5,
                "compared_outputs": 5,
                "output_accuracy": 1.0,
            }

    def test_cli_inspect_reports_graph_structure(self):
        status, detail, _ = self.invoke("inspect", GRAPH)
        assert status == 0
        report = json.loads(detail)
        graph = DecisionGraph.load(GRAPH)
        assert report == summarize_graph(graph)
        assert report == {
            "graph_sha256": graph.fingerprint,
            "nodes": 10,
            "operations": {
                "at_least": 1,
                "both": 1,
                "input": 3,
                "literal": 3,
                "select": 1,
                "subtract": 1,
            },
            "dependencies": 9,
            "inputs": {
                "estimated_cost": "number",
                "budget_limit": "number",
                "reviewed": "boolean",
            },
            "input_nodes": {
                "budget_limit": "limit",
                "estimated_cost": "cost",
                "reviewed": "reviewed",
            },
            "outputs": {"decision": "label", "remaining": "number"},
            "output_nodes": {
                "decision": "decision",
                "remaining": "remaining",
            },
        }
        with pytest.raises(TypeError, match="DecisionGraph"):
            summarize_graph({})

    def test_verified_score_reads_trace_once_and_identifies_graph(
        self, tmp_path, monkeypatch
    ):
        trace = tmp_path / "trace.jsonl"
        assert self.invoke("run", GRAPH, CASES, trace)[0] == 0
        plain = json.loads(self.invoke("score", trace)[1])
        opened = []
        original = Path.open

        def track_open(path, *args, **kwargs):
            if path == trace:
                opened.append(path)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", track_open)
        status, output, error = self.invoke("score", trace, "--verify-graph", GRAPH)
        assert status == 0, error
        assert opened == [trace]
        assert json.loads(output) == {
            **plain,
            "verified_graph_sha256": DecisionGraph.load(GRAPH).fingerprint,
        }

    def test_verified_score_checks_unlabeled_cases_before_reporting(self, tmp_path):
        trace = tmp_path / "trace.jsonl"
        assert self.invoke("run", GRAPH, CASES, trace)[0] == 0
        rows = trace.read_text().splitlines()
        last = json.loads(rows[-1])
        last["case"].pop("expected")
        last["outputs"]["remaining"] += 1
        rows[-1] = json.dumps(last)
        trace.write_text("\n".join(rows) + "\n")
        assert self.invoke("score", trace)[0] == 0
        status, output, error = self.invoke(
            "score", trace, "--verify-graph", GRAPH, "--abs-tol", "100"
        )
        assert (status, output) == (1, "")
        assert f"{trace}:3:" in error
        assert "output 'remaining' differs" in error

    def test_replay_reports_the_altered_step_and_line(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            assert self.invoke("run", GRAPH, CASES, trace)[0] == 0
            records = trace.read_text().splitlines()
            edited = json.loads(records[1])
            edited["steps"][0]["value"] += 3
            records[1] = json.dumps(edited)
            trace.write_text("\n".join(records) + "\n")
            code, _, error = self.invoke("replay", GRAPH, trace)
            assert code == 1
            assert f"{trace}:2" in error
            assert "step 'cost' differs" in error
            assert self.invoke("score", trace, "--verify-graph", GRAPH) == (
                1,
                "",
                error,
            )

    def test_late_duplicate_case_does_not_replace_existing_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            trace, dataset = folder / "trace.jsonl", folder / "cases.jsonl"
            first = CASES.read_bytes().splitlines(keepends=True)[0]
            dataset.write_bytes(first + first)
            trace.write_bytes(b"old complete trace")
            status, _, error = self.invoke("run", GRAPH, dataset, trace)
            assert status == 1
            assert f"{dataset}:2: duplicate case ID" in error
            assert trace.read_bytes() == b"old complete trace"
            assert list(folder.glob(".decisiongraph-trace-*")) == []

    def test_run_rejects_aliases_of_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            dataset, alias = folder / "cases", folder / "alias"
            original = CASES.read_bytes()
            dataset.write_bytes(original)
            alias.hardlink_to(dataset)
            status, _, error = self.invoke("run", GRAPH, dataset, alias)
            assert status == 1
            assert "overwrite input" in error
            assert dataset.read_bytes() == original

    def test_trace_round_trip_and_optional_label_tolerance(self):
        graph = DecisionGraph.load(GRAPH)
        case = Case.from_dict({
            "id": "almost",
            "inputs": {"estimated_cost": 2, "budget_limit": 8, "reviewed": True},
            "expected": {"remaining": 6.05},
        })
        trace = Trace.from_dict(run_case(graph, case).to_dict())
        verify_trace(graph, trace)
        assert score_traces([trace]).output_accuracy == 0.0
        assert score_traces([trace], abs_tol=0.1).case_accuracy == 1.0
        with pytest.raises(ValueError, match="nonnegative"):
            score_traces([trace], rel_tol=-1.0)

    def test_json_rejects_duplicate_fields_and_legacy_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            graph = Path(directory) / "graph.json"
            graph.write_bytes(b'{"schema":"old","schema":"decisiongraph.graph.v2"}')
            with pytest.raises(FormatError, match="duplicate JSON field"):
                DecisionGraph.load(graph)
            graph.write_bytes(b'{"schema":"old","nodes":[],"outputs":{}}')
            with pytest.raises(FormatError, match="graph schema"):
                DecisionGraph.load(graph)
