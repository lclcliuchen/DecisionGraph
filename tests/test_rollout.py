import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ldp import (
    DecisionGraph,
    Episode,
    EpisodeTrace,
    FormatError,
    ReplayMismatch,
    RolloutPlan,
    run_episode,
    score_episodes,
    verify_episode,
)
from ldp.cli import main
from ldp.records import read_records

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "battery.graph.json"
PLAN = EXAMPLES / "battery.rollout.json"
EPISODES = EXAMPLES / "battery.episodes.jsonl"


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.graph = DecisionGraph.load(GRAPH)
        self.plan = RolloutPlan.from_dict(self.graph, json.loads(PLAN.read_text()))
        self.episodes = [
            record for _, record in read_records(EPISODES, Episode.from_dict)
        ]

    def invoke(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = main([str(arg) for arg in argv])
        return status, out.getvalue(), err.getvalue()

    def test_carries_state_and_stops_at_the_terminal_step(self):
        result = run_episode(self.graph, self.plan, self.episodes[0])
        self.assertTrue(result.terminated)
        self.assertEqual([step.case.inputs["stored"] for step in result.steps], [4, 3])
        self.assertEqual(
            [step.evaluation.outputs["remaining"] for step in result.steps], [3, 0]
        )
        verify_episode(self.graph, self.plan, EpisodeTrace.from_dict(result.to_dict()))

        other = run_episode(self.graph, self.plan, self.episodes[1])
        self.assertFalse(other.terminated)
        self.assertEqual(other.steps[-1].evaluation.outputs["remaining"], 2)
        score = score_episodes(iter((result, other)))
        self.assertEqual((score.episodes, score.terminated), (2, 1))
        self.assertEqual(score.step_score.labeled_cases, 4)
        self.assertEqual(score.step_score.matched_outputs, 6)

    def test_rejects_invalid_bindings_and_terminal_kinds(self):
        spec = {"schema": "ldp.rollout.v2", "state": {"stored": "empty"}}
        with self.assertRaisesRegex(FormatError, "requires matching types"):
            RolloutPlan.from_dict(self.graph, spec)
        spec.update(state={"stored": "remaining"}, terminal="remaining")
        with self.assertRaisesRegex(FormatError, "boolean output"):
            RolloutPlan.from_dict(self.graph, spec)

    def test_observation_cannot_override_state_even_after_termination(self):
        data = self.episodes[0].to_dict()
        data["observations"][2]["inputs"]["stored"] = 10
        with self.assertRaisesRegex(
            FormatError, "observation 3 has unknown field 'stored'"
        ):
            run_episode(self.graph, self.plan, Episode.from_dict(data))

    def test_replay_rejects_tampered_state_and_plan(self):
        trace = run_episode(self.graph, self.plan, self.episodes[0]).to_dict()
        trace["steps"][1]["case"]["inputs"]["stored"] = 4
        saved = EpisodeTrace.from_dict(trace)
        with self.assertRaisesRegex(ReplayMismatch, "step 2 differs"):
            verify_episode(self.graph, self.plan, saved)
        trace["rollout_sha256"] = "a" * 64
        with self.assertRaisesRegex(ReplayMismatch, "different rollout fingerprint"):
            verify_episode(self.graph, self.plan, EpisodeTrace.from_dict(trace))

    def test_rollout_cli_replays_and_scores_written_traces(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "episode.trace.jsonl"
            self.assertEqual(
                self.invoke("rollout", GRAPH, PLAN, EPISODES, trace),
                (0, '{"written":2}\n', ""),
            )
            self.assertEqual(
                self.invoke("replay-rollouts", GRAPH, PLAN, trace),
                (0, '{"verified":2}\n', ""),
            )
            status, out, err = self.invoke("score-rollouts", trace)
            self.assertEqual((status, err), (0, ""))
            report = json.loads(out)
            self.assertEqual(report["episodes"], 2)
            self.assertEqual(report["terminated"], 1)
            self.assertEqual(report["step_score"]["case_accuracy"], 1)

    def test_invalid_late_episode_keeps_existing_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace, episodes = root / "trace.jsonl", root / "episodes.jsonl"
            trace.write_text("previous report")
            episodes.write_bytes(EPISODES.read_bytes() + EPISODES.read_bytes())
            status, out, err = self.invoke("rollout", GRAPH, PLAN, episodes, trace)
            self.assertEqual((status, out), (1, ""))
            self.assertIn(f"{episodes}:3: duplicate episode ID", err)
            self.assertEqual(trace.read_text(), "previous report")
            self.assertEqual(list(root.glob(".ldp-trace-*")), [])
