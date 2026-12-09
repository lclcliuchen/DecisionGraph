import io
import json
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from decisiongraph import (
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
from decisiongraph.cli import main
from decisiongraph.records import read_records

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "battery.graph.json"
PLAN = EXAMPLES / "battery.rollout.json"
EPISODES = EXAMPLES / "battery.episodes.jsonl"


class TestRollout:
    @pytest.fixture(autouse=True)
    def setup(self):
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
        assert result.terminated
        assert [step.case.inputs["stored"] for step in result.steps] == [4, 3]
        assert [step.evaluation.outputs["remaining"] for step in result.steps] == [3, 0]
        verify_episode(self.graph, self.plan, EpisodeTrace.from_dict(result.to_dict()))

        other = run_episode(self.graph, self.plan, self.episodes[1])
        assert not other.terminated
        assert other.steps[-1].evaluation.outputs["remaining"] == 2
        score = score_episodes(iter((result, other)))
        assert (score.episodes, score.terminated) == (2, 1)
        assert score.step_score.labeled_cases == 4
        assert score.step_score.matched_outputs == 6

    def test_rejects_invalid_bindings_and_terminal_kinds(self):
        spec = {"schema": "decisiongraph.rollout.v2", "state": {"stored": "empty"}}
        with pytest.raises(FormatError, match="requires matching types"):
            RolloutPlan.from_dict(self.graph, spec)
        spec.update(state={"stored": "remaining"}, terminal="remaining")
        with pytest.raises(FormatError, match="boolean output"):
            RolloutPlan.from_dict(self.graph, spec)

    def test_observation_cannot_override_state_even_after_termination(self):
        data = self.episodes[0].to_dict()
        data["observations"][2]["inputs"]["stored"] = 10
        with pytest.raises(
            FormatError, match="observation 3 has unknown field 'stored'"
        ):
            run_episode(self.graph, self.plan, Episode.from_dict(data))

    def test_replay_rejects_tampered_state_and_plan(self):
        trace = run_episode(self.graph, self.plan, self.episodes[0]).to_dict()
        trace["steps"][1]["case"]["inputs"]["stored"] = 4
        saved = EpisodeTrace.from_dict(trace)
        with pytest.raises(ReplayMismatch, match="step 2 differs"):
            verify_episode(self.graph, self.plan, saved)
        trace["rollout_sha256"] = "a" * 64
        with pytest.raises(ReplayMismatch, match="different rollout fingerprint"):
            verify_episode(self.graph, self.plan, EpisodeTrace.from_dict(trace))

    def test_rollout_cli_replays_and_scores_written_traces(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "episode.trace.jsonl"
            assert self.invoke("rollout", GRAPH, PLAN, EPISODES, trace) == (
                0,
                '{"written":2}\n',
                "",
            )
            assert self.invoke("replay-rollouts", GRAPH, PLAN, trace) == (
                0,
                '{"verified":2}\n',
                "",
            )
            status, out, err = self.invoke("score-rollouts", trace)
            assert (status, err) == (0, "")
            report = json.loads(out)
            assert report["episodes"] == 2
            assert report["terminated"] == 1
            assert report["step_score"]["case_accuracy"] == 1

    def test_invalid_late_episode_keeps_existing_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace, episodes = root / "trace.jsonl", root / "episodes.jsonl"
            trace.write_text("previous report")
            episodes.write_bytes(EPISODES.read_bytes() + EPISODES.read_bytes())
            status, out, err = self.invoke("rollout", GRAPH, PLAN, episodes, trace)
            assert (status, out) == (1, "")
            assert f"{episodes}:3: duplicate episode ID" in err
            assert trace.read_text() == "previous report"
            assert list(root.glob(".decisiongraph-trace-*")) == []
