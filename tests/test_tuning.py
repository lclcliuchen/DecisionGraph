import hashlib
import io
import json
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pytest

from decisiongraph import (
    Case,
    DecisionGraph,
    EvaluationError,
    FormatError,
    run_case,
    tune_literals,
)
from decisiongraph.cli import main
from decisiongraph.records import read_records

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "admission.graph.json"
CASES = EXAMPLES / "admission.reserve.cases.jsonl"
SWEEP = EXAMPLES / "admission.sweep.json"
HOLDOUT = EXAMPLES / "admission.holdout.cases.jsonl"


def sweep(literals):
    return {"schema": "decisiongraph.sweep.v2", "literals": literals}


class TestTuning:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.graph = json.loads(GRAPH.read_text())
        self.cases = [case for _, case in read_records(CASES, Case.from_dict)]

    def test_selects_best_runnable_graph_without_mutating_input(self):
        expected_baseline = DecisionGraph.from_dict(self.graph)
        result = tune_literals(
            self.graph, iter(self.cases), json.loads(SWEEP.read_text())
        )

        assert result.baseline.graph_fingerprint == expected_baseline.fingerprint
        assert result.baseline.score.matched_cases == 2
        assert result.best.score.matched_cases == 3
        assert result.best.parameters == {"zero": 2}
        assert len(result.candidates) == 4
        assert DecisionGraph.from_dict(self.graph) == expected_baseline

        chosen = DecisionGraph.from_dict(result.graph)
        assert chosen.fingerprint == result.best.graph_fingerprint
        assert run_case(chosen, self.cases[0]).evaluation.outputs["decision"] == "hold"
        self.graph["outputs"].clear()
        assert DecisionGraph.from_dict(result.graph) == chosen

    def test_deterministic_ties_keep_baseline_then_first_best_alternative(self):
        tied = tune_literals(self.graph, self.cases, sweep({"zero": [-1, 1]}))
        assert tied.best is tied.baseline

        candidates = sweep({"zero": [2.75, 1.75, 2]})
        result = tune_literals(self.graph, [self.cases[0]], candidates)
        assert result.best.parameters == {"zero": 2.75}
        assert (
            result.to_dict()
            == tune_literals(self.graph, [self.cases[0]], candidates).to_dict()
        )

    def test_rejects_invalid_grids_and_values(self, subtests):
        invalid = [
            ({"fits": [0]}, "must be a graph literal"),
            ({"zero": [True]}, "requires number values"),
            ({"zero": []}, "nonempty value array"),
            ({"zero": [0, 0.0]}, "duplicate values"),
            ({"zero": list(range(17)), "pass_label": list(map(str, range(16)))}, "256"),
        ]
        for literals, detail in invalid:
            with (
                subtests.test(detail=detail),
                pytest.raises(FormatError, match=detail),
            ):
                tune_literals(self.graph, self.cases, sweep(literals))

    def test_rejects_unlabeled_or_duplicate_samples(self):
        unlabeled = Case.from_dict({
            "id": "unlabeled",
            "inputs": dict(self.cases[0].inputs),
        })
        with pytest.raises(FormatError, match="labeled"):
            tune_literals(self.graph, [unlabeled], sweep({"zero": [0, 2]}))
        with pytest.raises(FormatError, match="duplicate case IDs"):
            tune_literals(self.graph, [self.cases[0]] * 2, sweep({"zero": [0, 2]}))

    def test_invalid_alternative_is_reported_and_other_candidates_are_scored(self):
        graph = {
            "schema": "decisiongraph.graph.v2",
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
        assert invalid.score is None
        assert "case 'ratio': node 'q' failed" in invalid.error
        assert result.best.parameters == {"factor": 2}
        assert result.best.score.case_accuracy == 1

        graph["nodes"][1]["value"] = 0
        with pytest.raises(EvaluationError, match="baseline: case 'ratio'"):
            tune_literals(graph, [case], sweep({"factor": [2]}))

    def test_cli_emits_one_json_document_and_reports_invalid_sweep(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            assert main(["tune", str(GRAPH), str(CASES), str(SWEEP)]) == 0
        report = json.loads(out.getvalue())
        assert report["schema"] == "decisiongraph.sweep-report.v2"
        assert "holdout" not in report
        assert report["best"]["parameters"] == {"zero": 2}
        assert report["best"]["score"]["matched_cases"] == 3
        assert not err.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / "sweep.json"
            invalid.write_text(
                '{"schema":"decisiongraph.sweep.v2","literals":{"zero":[0],"zero":[2]}}'
            )
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                assert main(["tune", str(GRAPH), str(CASES), str(invalid)]) == 1
            assert f"{invalid}: duplicate JSON field 'zero'" in err.getvalue()
            assert not out.getvalue()

    def test_holdout_scores_both_frozen_graphs_without_changing_selection(self):
        values = json.loads(SWEEP.read_text())
        held_cases = tuple(case for _, case in read_records(HOLDOUT, Case.from_dict))
        development_only = tune_literals(self.graph, self.cases, values)
        result = tune_literals(self.graph, self.cases, values, holdout=held_cases)

        assert result.best == development_only.best
        assert result.candidates == development_only.candidates
        assert result.graph == development_only.graph
        assert (
            result.holdout.baseline.graph_fingerprint
            == result.baseline.graph_fingerprint
        )
        assert (
            result.holdout.selected.graph_fingerprint == result.best.graph_fingerprint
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

        assert reference(0) == 3
        assert reference(2) == 2
        assert result.holdout.baseline.score.matched_cases == reference(0)
        assert result.holdout.selected.score.matched_cases == reference(2)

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

        assert result.holdout.development_sha256 == expected_digest(self.cases)
        assert result.holdout.holdout_sha256 == expected_digest(held_cases)
        reversed_result = tune_literals(
            self.graph, self.cases, values, holdout=reversed(held_cases)
        )
        assert reversed_result.holdout.selected.score == result.holdout.selected.score
        assert reversed_result.holdout.holdout_sha256 != result.holdout.holdout_sha256

    def test_holdout_is_consumed_after_selection_and_only_scores_two_graphs(self):
        held_case = next(case for _, case in read_records(HOLDOUT, Case.from_dict))
        calls = []

        def track(graph, case):
            calls.append((graph.fingerprint, case.id))
            return run_case(graph, case)

        def holdout():
            assert len(calls) == 5 * len(self.cases)
            assert all(case_id != held_case.id for _, case_id in calls)
            yield held_case

        with patch("decisiongraph.tuning.run_case", side_effect=track):
            result = tune_literals(
                self.graph, self.cases, json.loads(SWEEP.read_text()), holdout=holdout()
            )
        assert calls[-2:] == [
            (result.baseline.graph_fingerprint, held_case.id),
            (result.best.graph_fingerprint, held_case.id),
        ]
        assert len(calls) == 5 * len(self.cases) + 2

    def test_holdout_rejects_overlap_duplicates_and_unlabeled_data(self):
        values = json.loads(SWEEP.read_text())
        held_case = next(case for _, case in read_records(HOLDOUT, Case.from_dict))
        with pytest.raises(FormatError, match="overlap on case ID 'below-reserve'"):
            tune_literals(self.graph, self.cases, values, holdout=[self.cases[0]])
        with pytest.raises(
            FormatError, match="holdout dataset contains duplicate case IDs"
        ):
            tune_literals(self.graph, self.cases, values, holdout=[held_case] * 2)
        unlabeled = Case.from_dict({
            "id": "unlabeled",
            "inputs": dict(held_case.inputs),
        })
        with pytest.raises(
            FormatError, match="holdout requires at least one labeled case"
        ):
            tune_literals(self.graph, self.cases, values, holdout=[unlabeled])

    def test_holdout_evaluation_errors_do_not_replace_winner(self):
        graph = {
            "schema": "decisiongraph.graph.v2",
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
        assert result.best.parameters == {"factor": 2}
        assert result.holdout.baseline.score.matched_cases == 1
        assert result.holdout.selected.score is None
        assert "case 'test': node 'q' failed" in result.holdout.selected.error

    def test_holdout_cli_includes_scores_and_rejects_the_development_file(self):
        arguments = ["tune", str(GRAPH), str(CASES), str(SWEEP), "--holdout"]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            assert main([*arguments, str(HOLDOUT)]) == 0
        report = json.loads(out.getvalue())
        assert report["holdout"]["baseline"]["score"]["matched_cases"] == 3
        assert report["holdout"]["selected"]["score"]["matched_cases"] == 2
        assert not err.getvalue()

        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            assert main([*arguments, str(CASES)]) == 1
        assert "overlap on case ID" in err.getvalue()
        assert not out.getvalue()
