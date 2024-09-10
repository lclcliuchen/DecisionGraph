import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ldp import (
    Case,
    DecisionGraph,
    EvaluationError,
    FormatError,
    run_case,
    tune_literals,
)
from ldp.cli import main
from ldp.records import read_records

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "admission.graph.json"
CASES = EXAMPLES / "admission.reserve.cases.jsonl"
SWEEP = EXAMPLES / "admission.sweep.json"
HOLDOUT = EXAMPLES / "admission.holdout.cases.jsonl"


def sweep(literals):
    return {"schema": "ldp.sweep.v2", "literals": literals}


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.graph = json.loads(GRAPH.read_text())
        self.cases = [case for _, case in read_records(CASES, Case.from_dict)]

    def test_selects_best_runnable_graph_without_mutating_input(self):
        expected_baseline = DecisionGraph.from_dict(self.graph)
        result = tune_literals(
            self.graph, iter(self.cases), json.loads(SWEEP.read_text())
        )

        self.assertEqual(
            result.baseline.graph_fingerprint, expected_baseline.fingerprint
        )
        self.assertEqual(result.baseline.score.matched_cases, 2)
        self.assertEqual(result.best.score.matched_cases, 3)
        self.assertEqual(result.best.parameters, {"zero": 2})
        self.assertEqual(len(result.candidates), 4)
        self.assertEqual(DecisionGraph.from_dict(self.graph), expected_baseline)

        chosen = DecisionGraph.from_dict(result.graph)
        self.assertEqual(chosen.fingerprint, result.best.graph_fingerprint)
        self.assertEqual(
            run_case(chosen, self.cases[0]).evaluation.outputs["decision"], "hold"
        )
        self.graph["outputs"].clear()
        self.assertEqual(DecisionGraph.from_dict(result.graph), chosen)

    def test_deterministic_ties_keep_baseline_then_first_best_alternative(self):
        tied = tune_literals(self.graph, self.cases, sweep({"zero": [-1, 1]}))
        self.assertIs(tied.best, tied.baseline)

        candidates = sweep({"zero": [2.75, 1.75, 2]})
        result = tune_literals(self.graph, [self.cases[0]], candidates)
        self.assertEqual(result.best.parameters, {"zero": 2.75})
        self.assertEqual(
            result.to_dict(),
            tune_literals(self.graph, [self.cases[0]], candidates).to_dict(),
        )

    def test_rejects_invalid_grids_and_values(self):
        invalid = [
            ({"fits": [0]}, "must be a graph literal"),
            ({"zero": [True]}, "requires number values"),
            ({"zero": []}, "nonempty value array"),
            ({"zero": [0, 0.0]}, "duplicate values"),
            ({"zero": list(range(17)), "pass_label": list(map(str, range(16)))}, "256"),
        ]
        for literals, detail in invalid:
            with (
                self.subTest(detail=detail),
                self.assertRaisesRegex(FormatError, detail),
            ):
                tune_literals(self.graph, self.cases, sweep(literals))

    def test_rejects_unlabeled_or_duplicate_samples(self):
        unlabeled = Case.from_dict({
            "id": "unlabeled",
            "inputs": dict(self.cases[0].inputs),
        })
        with self.assertRaisesRegex(FormatError, "labeled"):
            tune_literals(self.graph, [unlabeled], sweep({"zero": [0, 2]}))
        with self.assertRaisesRegex(FormatError, "duplicate case IDs"):
            tune_literals(self.graph, [self.cases[0]] * 2, sweep({"zero": [0, 2]}))

    def test_invalid_alternative_is_reported_and_other_candidates_are_scored(self):
        graph = {
            "schema": "ldp.graph.v2",
            "nodes": [
                {"id": "amount", "op": "input", "name": "amount", "type": "number"},
                {"id": "factor", "op": "literal", "value": 1},
                {"id": "q", "op": "divide", "args": ["amount", "factor"]},
            ],
            "outputs": {"q": "q"},
        }
        case = Case.from_dict({
            "id": "ratio",
            "inputs": {"amount": 8},
            "expected": {"q": 4},
        })
        result = tune_literals(graph, [case], sweep({"factor": [0, 2]}))
        invalid = result.candidates[0]
        self.assertIsNone(invalid.score)
        self.assertIn("case 'ratio': node 'q' failed", invalid.error)
        self.assertEqual(result.best.parameters, {"factor": 2})
        self.assertEqual(result.best.score.case_accuracy, 1)

        graph["nodes"][1]["value"] = 0
        with self.assertRaisesRegex(EvaluationError, "baseline: case 'ratio'"):
            tune_literals(graph, [case], sweep({"factor": [2]}))

    def test_cli_emits_one_json_document_and_reports_invalid_sweep(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(main(["tune", str(GRAPH), str(CASES), str(SWEEP)]), 0)
        report = json.loads(out.getvalue())
        self.assertEqual(report["schema"], "ldp.sweep-report.v2")
        self.assertNotIn("holdout", report)
        self.assertEqual(report["best"]["parameters"], {"zero": 2})
        self.assertEqual(report["best"]["score"]["matched_cases"], 3)
        self.assertEqual(err.getvalue(), "")

        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / "sweep.json"
            invalid.write_text(
                '{"schema":"ldp.sweep.v2","literals":{"zero":[0],"zero":[2]}}'
            )
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(
                    main(["tune", str(GRAPH), str(CASES), str(invalid)]), 1
                )
            self.assertIn(f"{invalid}: duplicate JSON field 'zero'", err.getvalue())
            self.assertEqual(out.getvalue(), "")

    def test_holdout_scores_both_frozen_graphs_without_changing_selection(self):
        values = json.loads(SWEEP.read_text())
        held_cases = tuple(case for _, case in read_records(HOLDOUT, Case.from_dict))
        development_only = tune_literals(self.graph, self.cases, values)
        result = tune_literals(self.graph, self.cases, values, holdout=held_cases)

        self.assertEqual(result.best, development_only.best)
        self.assertEqual(result.candidates, development_only.candidates)
        self.assertEqual(result.graph, development_only.graph)
        self.assertEqual(
            result.holdout.baseline.graph_fingerprint, result.baseline.graph_fingerprint
        )
        self.assertEqual(
            result.holdout.selected.graph_fingerprint, result.best.graph_fingerprint
        )

        def reference(reserve):
            return sum(
                case.expected["decision"]
                == (
                    "accept"
                    if case.inputs["reviewed"]
                    and case.inputs["budget_limit"] - case.inputs["estimated_cost"]
                    >= reserve
                    else "hold"
                )
                for case in held_cases
            )

        self.assertEqual(reference(0), 3)
        self.assertEqual(reference(2), 2)
        self.assertEqual(result.holdout.baseline.score.matched_cases, reference(0))
        self.assertEqual(result.holdout.selected.score.matched_cases, reference(2))

        def expected_digest(cases):
            rows = (
                json.dumps(
                    {
                        "id": case.id,
                        "inputs": dict(case.inputs),
                        "expected": dict(case.expected),
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
                for case in cases
            )
            return hashlib.sha256(("\n".join(rows) + "\n").encode("ascii")).hexdigest()

        self.assertEqual(result.holdout.development_sha256, expected_digest(self.cases))
        self.assertEqual(result.holdout.holdout_sha256, expected_digest(held_cases))
        reversed_result = tune_literals(
            self.graph, self.cases, values, holdout=reversed(held_cases)
        )
        self.assertEqual(
            reversed_result.holdout.selected.score, result.holdout.selected.score
        )
        self.assertNotEqual(
            reversed_result.holdout.holdout_sha256, result.holdout.holdout_sha256
        )

    def test_holdout_is_consumed_after_selection_and_only_scores_two_graphs(self):
        held_case = next(case for _, case in read_records(HOLDOUT, Case.from_dict))
        calls = []

        def track(graph, case):
            calls.append((graph.fingerprint, case.id))
            return run_case(graph, case)

        def holdout():
            self.assertEqual(len(calls), 5 * len(self.cases))
            self.assertTrue(all(case_id != held_case.id for _, case_id in calls))
            yield held_case

        with patch("ldp.tuning.run_case", side_effect=track):
            result = tune_literals(
                self.graph, self.cases, json.loads(SWEEP.read_text()), holdout=holdout()
            )
        self.assertEqual(
            calls[-2:],
            [
                (result.baseline.graph_fingerprint, held_case.id),
                (result.best.graph_fingerprint, held_case.id),
            ],
        )
        self.assertEqual(len(calls), 5 * len(self.cases) + 2)

    def test_holdout_rejects_overlap_duplicates_and_unlabeled_data(self):
        values = json.loads(SWEEP.read_text())
        held_case = next(case for _, case in read_records(HOLDOUT, Case.from_dict))
        with self.assertRaisesRegex(FormatError, "overlap on case ID 'below-reserve'"):
            tune_literals(self.graph, self.cases, values, holdout=[self.cases[0]])
        with self.assertRaisesRegex(
            FormatError, "holdout dataset contains duplicate case IDs"
        ):
            tune_literals(self.graph, self.cases, values, holdout=[held_case] * 2)
        unlabeled = Case.from_dict({
            "id": "unlabeled",
            "inputs": dict(held_case.inputs),
        })
        with self.assertRaisesRegex(
            FormatError, "holdout requires at least one labeled case"
        ):
            tune_literals(self.graph, self.cases, values, holdout=[unlabeled])

    def test_holdout_evaluation_errors_do_not_replace_winner(self):
        graph = {
            "schema": "ldp.graph.v2",
            "nodes": [
                {"id": "amount", "op": "input", "name": "amount", "type": "number"},
                {"id": "factor", "op": "literal", "value": 1},
                {"id": "one", "op": "literal", "value": 1},
                {"id": "gap", "op": "subtract", "args": ["amount", "factor"]},
                {"id": "q", "op": "divide", "args": ["one", "gap"]},
            ],
            "outputs": {"q": "q"},
        }
        development = Case.from_dict({
            "id": "dev",
            "inputs": {"amount": 3},
            "expected": {"q": 1},
        })
        held = Case.from_dict({
            "id": "test",
            "inputs": {"amount": 2},
            "expected": {"q": 1},
        })
        result = tune_literals(
            graph, [development], sweep({"factor": [2]}), holdout=[held]
        )
        self.assertEqual(result.best.parameters, {"factor": 2})
        self.assertEqual(result.holdout.baseline.score.matched_cases, 1)
        self.assertIsNone(result.holdout.selected.score)
        self.assertIn("case 'test': node 'q' failed", result.holdout.selected.error)

    def test_holdout_cli_includes_scores_and_rejects_the_development_file(self):
        arguments = ["tune", str(GRAPH), str(CASES), str(SWEEP), "--holdout"]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(main([*arguments, str(HOLDOUT)]), 0)
        report = json.loads(out.getvalue())
        self.assertEqual(report["holdout"]["baseline"]["score"]["matched_cases"], 3)
        self.assertEqual(report["holdout"]["selected"]["score"]["matched_cases"], 2)
        self.assertEqual(err.getvalue(), "")

        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(main([*arguments, str(CASES)]), 1)
        self.assertIn("overlap on case ID", err.getvalue())
        self.assertEqual(out.getvalue(), "")
