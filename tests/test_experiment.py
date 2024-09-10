import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ldp import (
    Case,
    DecisionGraph,
    FormatError,
    Trace,
    run_case,
    score_traces,
    verify_trace,
)
from ldp.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "admission.graph.json"
CASES = EXAMPLES / "admission.cases.jsonl"


class ExperimentTests(unittest.TestCase):
    def invoke(self, *argv):
        output, error = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(error):
            status = main([str(arg) for arg in argv])
        return status, output.getvalue(), error.getvalue()

    def test_cli_runs_replays_and_scores_identical_recordings(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            status, detail, _ = self.invoke("inspect", GRAPH)
            self.assertEqual(status, 0)
            self.assertEqual(
                json.loads(detail)["outputs"],
                {"decision": "label", "remaining": "number"},
            )
            self.assertEqual(
                self.invoke("run", GRAPH, CASES, trace), (0, '{"written":3}\n', "")
            )
            first = trace.read_bytes()
            self.assertEqual(self.invoke("run", GRAPH, CASES, trace)[0], 0)
            self.assertEqual(first, trace.read_bytes())
            self.assertEqual(
                self.invoke("replay", GRAPH, trace), (0, '{"verified":3}\n', "")
            )
            status, detail, _ = self.invoke("score", trace)
            self.assertEqual(status, 0)
            self.assertEqual(
                json.loads(detail),
                {
                    "cases": 3,
                    "labeled_cases": 3,
                    "matched_cases": 3,
                    "case_accuracy": 1.0,
                    "matched_outputs": 5,
                    "compared_outputs": 5,
                    "output_accuracy": 1.0,
                },
            )

    def test_replay_reports_the_altered_step_and_line(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            self.assertEqual(self.invoke("run", GRAPH, CASES, trace)[0], 0)
            records = trace.read_text().splitlines()
            edited = json.loads(records[1])
            edited["steps"][0]["value"] += 3
            records[1] = json.dumps(edited)
            trace.write_text("\n".join(records) + "\n")
            code, _, error = self.invoke("replay", GRAPH, trace)
            self.assertEqual(code, 1)
            self.assertIn(f"{trace}:2", error)
            self.assertIn("step 'cost' differs", error)

    def test_late_duplicate_case_does_not_replace_existing_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            trace, dataset = folder / "trace.jsonl", folder / "cases.jsonl"
            first = CASES.read_bytes().splitlines(keepends=True)[0]
            dataset.write_bytes(first + first)
            trace.write_bytes(b"old complete trace")
            status, _, error = self.invoke("run", GRAPH, dataset, trace)
            self.assertEqual(status, 1)
            self.assertIn(f"{dataset}:2: duplicate case ID", error)
            self.assertEqual(trace.read_bytes(), b"old complete trace")
            self.assertEqual(list(folder.glob(".ldp-trace-*")), [])

    def test_run_rejects_aliases_of_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            dataset, alias = folder / "cases", folder / "alias"
            original = CASES.read_bytes()
            dataset.write_bytes(original)
            alias.hardlink_to(dataset)
            status, _, error = self.invoke("run", GRAPH, dataset, alias)
            self.assertEqual(status, 1)
            self.assertIn("overwrite input", error)
            self.assertEqual(dataset.read_bytes(), original)

    def test_trace_round_trip_and_optional_label_tolerance(self):
        graph = DecisionGraph.load(GRAPH)
        case = Case.from_dict({
            "id": "almost",
            "inputs": {"estimated_cost": 2, "budget_limit": 8, "reviewed": True},
            "expected": {"remaining": 6.05},
        })
        trace = Trace.from_dict(run_case(graph, case).to_dict())
        verify_trace(graph, trace)
        self.assertEqual(score_traces([trace]).output_accuracy, 0.0)
        self.assertEqual(score_traces([trace], abs_tol=0.1).case_accuracy, 1.0)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            score_traces([trace], rel_tol=-1.0)

    def test_json_rejects_duplicate_fields_and_legacy_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            graph = Path(directory) / "graph.json"
            graph.write_bytes(b'{"schema":"old","schema":"ldp.graph.v2"}')
            with self.assertRaisesRegex(FormatError, "duplicate JSON field"):
                DecisionGraph.load(graph)
            graph.write_bytes(b'{"schema":"old","nodes":[],"outputs":{}}')
            with self.assertRaisesRegex(FormatError, "graph schema"):
                DecisionGraph.load(graph)
