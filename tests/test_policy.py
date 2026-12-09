import io
import json
import math
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import pytest

from decisiongraph import (
    CategoricalPolicy,
    DecisionGraph,
    EvaluationError,
    FormatError,
    PolicyEnvironment,
    PolicyEpisode,
    ReplayMismatch,
    optimize_policy,
)
from decisiongraph.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRAPH = EXAMPLES / "service.policy.graph.json"
ENVIRONMENT = EXAMPLES / "service.policy.environment.json"
SETTINGS = EXAMPLES / "service.policy.optimizer.json"


def literal(graph, name, value):
    for node in graph["nodes"]:
        if node["id"] == name:
            node["value"] = value
            return
    raise AssertionError(f"missing test literal {name}")


def logistic(value):
    return 1 / (1 + math.exp(-value))


def single_step(graph):
    environment = PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "start",
        "horizon": 1,
        "discount": 0,
        "states": {
            "start": {
                "inputs": {},
                "actions": {
                    "yes": {"reward": 1, "next": None},
                    "no": {"reward": 0, "next": None},
                },
            }
        },
    })
    return CategoricalPolicy(DecisionGraph.from_dict(graph), environment)


def settings(parameters, iterations=60, rate=1):
    return {
        "schema": "decisiongraph.policy-optimizer.v2",
        "parameters": parameters,
        "iterations": iterations,
        "learning_rate": rate,
    }


class TestPolicy:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.declaration = json.loads(GRAPH.read_text())
        self.environment_document = json.loads(ENVIRONMENT.read_text())
        self.graph = DecisionGraph.from_dict(self.declaration)
        self.environment = PolicyEnvironment.from_dict(self.environment_document)
        self.policy = CategoricalPolicy(self.graph, self.environment)

    def reference(self, gain, bias):
        # Enumerate every full action sequence independently of the value
        # table. The fixture's logits are known expressions, not graph calls.
        source = self.environment_document

        def visit(state, time, mass, reward):
            if state is None or time == source["horizon"]:
                yield mass * reward
                return
            spec = source["states"][state]
            allocate = logistic(gain * spec["inputs"]["load"] + bias)
            for action, probability in (
                ("allocate", allocate),
                ("defer", 1 - allocate),
            ):
                edge = spec["actions"][action]
                outcomes = edge.get("outcomes", [{**edge, "weight": 1}])
                total = sum(item["weight"] for item in outcomes)
                for item in outcomes:
                    yield from visit(
                        item["next"],
                        time + 1,
                        mass * probability * item["weight"] / total,
                        reward + source["discount"] ** time * item["reward"],
                    )

        return math.fsum(visit(source["initial"], 0, 1, 0))

    def test_exact_return_and_analytic_gradients_match_path_enumeration(self, subtests):
        for gain, bias in ((0, 0), (0.4, -0.15), (-2.3, 0.8)):
            with subtests.test(gain=gain, bias=bias):
                graph = deepcopy(self.declaration)
                literal(graph, "gain", gain)
                literal(graph, "bias", bias)
                policy = CategoricalPolicy(
                    DecisionGraph.from_dict(graph), self.environment
                )
                result = policy.objective(["gain", "bias", "base"])
                assert (
                    round(abs(result.expected_return - self.reference(gain, bias)), 14)
                    == 0
                )
                epsilon = 1e-5
                expected_gain = (
                    self.reference(gain + epsilon, bias)
                    - self.reference(gain - epsilon, bias)
                ) / (2 * epsilon)
                expected_bias = (
                    self.reference(gain, bias + epsilon)
                    - self.reference(gain, bias - epsilon)
                ) / (2 * epsilon)
                assert round(abs(result.gradients["gain"] - expected_gain), 9) == 0
                assert round(abs(result.gradients["bias"] - expected_bias), 9) == 0
                assert round(abs(result.gradients["base"] - -expected_bias), 9) == 0

    def test_gradient_flows_through_division_shared_edges_and_fixed_selections(self):
        declaration = {
            "schema": "decisiongraph.graph.v2",
            "nodes": [
                {"id": "w", "op": "literal", "value": 0.6},
                {"id": "two", "op": "literal", "value": 2},
                {"id": "zero", "op": "literal", "value": 0},
                {"id": "flag", "op": "literal", "value": True},
                {"id": "denominator", "op": "add", "args": ["two", "w"]},
                {"id": "squared", "op": "multiply", "args": ["w", "w"]},
                {"id": "ratio", "op": "divide", "args": ["squared", "denominator"]},
                {"id": "difference", "op": "subtract", "args": ["w", "two"]},
                {
                    "id": "result",
                    "op": "select",
                    "args": ["flag", "ratio", "difference"],
                },
                {"id": "unused", "op": "less_than", "args": ["w", "two"]},
            ],
            "outputs": {"yes": "result", "no": "zero"},
        }
        value = single_step(declaration).objective(["w", "two"])
        x, d = 0.6, 2.6
        probability = logistic(x * x / d)
        rate = probability * (1 - probability)
        assert round(abs(value.expected_return - probability), 7) == 0
        assert (
            round(abs(value.gradients["w"] - rate * (2 * x / d - x * x / d**2)), 7) == 0
        )
        assert round(abs(value.gradients["two"] - -rate * x * x / d**2), 7) == 0
        literal(declaration, "flag", value=False)
        shifted = single_step(declaration).objective(["w", "two"])
        expected = logistic(x - 2)
        assert round(abs(shifted.expected_return - expected), 7) == 0
        assert round(abs(shifted.gradients["w"] - expected * (1 - expected)), 7) == 0
        assert round(abs(shifted.gradients["two"] - -expected * (1 - expected)), 7) == 0
        declaration["nodes"][-2]["args"][0] = "unused"
        with pytest.raises(FormatError, match="parameter-dependent branch condition"):
            single_step(declaration).objective(["w"])

    def test_stochastic_transitions_contribute_to_values_gradients_and_replay(self):
        choices = [
            {"weight": 1, "reward": -1, "next": "served"},
            {"weight": 3, "reward": 2, "next": "waiting"},
        ]
        self.environment_document["states"]["request"]["actions"]["allocate"] = {
            "outcomes": choices
        }
        environment = PolicyEnvironment.from_dict(self.environment_document)
        policy = CategoricalPolicy(self.graph, environment)
        result = policy.objective(["gain", "bias"])
        assert round(abs(result.expected_return - self.reference(0, 0)), 14) == 0
        epsilon = 1e-5
        expected_gain = (self.reference(epsilon, 0) - self.reference(-epsilon, 0)) / (
            2 * epsilon
        )
        expected_bias = (self.reference(0, epsilon) - self.reference(0, -epsilon)) / (
            2 * epsilon
        )
        assert round(abs(result.gradients["gain"] - expected_gain), 9) == 0
        assert round(abs(result.gradients["bias"] - expected_bias), 9) == 0

        episode = policy.sample("stochastic", seed=1)
        first, final = episode.steps
        assert (first.outcome, first.outcome_probability, first.next_state) == (
            1,
            0.75,
            "waiting",
        )
        assert first.outcome_draw > 0.25
        assert final.action == "defer"
        assert final.outcome_draw is None
        assert round(abs(episode.discounted_return - 1.2), 7) == 0
        document = episode.to_dict()
        policy.verify(PolicyEpisode.from_dict(document))
        document["steps"][0]["outcome"] = 0
        with pytest.raises(ReplayMismatch, match="step 1 differs"):
            policy.verify(PolicyEpisode.from_dict(document))
        choices[1]["weight"] = 0
        with pytest.raises(FormatError, match="outcome weight"):
            PolicyEnvironment.from_dict(self.environment_document)

    def test_disconnected_parameter_has_zero_gradient_and_bool_is_rejected(
        self, subtests
    ):
        declaration = deepcopy(self.declaration)
        declaration["nodes"] += [
            {"id": "unused", "op": "literal", "value": 3},
            {"id": "flag", "op": "literal", "value": True},
        ]
        policy = CategoricalPolicy(
            DecisionGraph.from_dict(declaration), self.environment
        )
        assert policy.objective(["unused"]).gradients == {"unused": 0}
        for bad, message in (
            (["flag"], "numeric graph literal"),
            (["load"], "numeric graph literal"),
            (["gain", "gain"], "unique"),
        ):
            with subtests.test(bad=bad), pytest.raises(FormatError, match=message):
                policy.objective(bad)

    def test_probability_normalization_handles_extreme_finite_logits(self):
        policy = single_step({
            "schema": "decisiongraph.graph.v2",
            "nodes": [
                {"id": "winner", "op": "literal", "value": 1.7e308},
                {"id": "loser", "op": "literal", "value": -1.7e308},
            ],
            "outputs": {"yes": "winner", "no": "loser"},
        })
        assert policy.probabilities["start"] == {"yes": 1, "no": 0}
        value = policy.objective(["winner", "loser"])
        assert value.expected_return == 1
        assert value.gradients == {"winner": 0, "loser": 0}
        assert policy.sample("choice", seed=12).steps[0].action == "yes"

    def test_environment_rejects_invalid_actions_states_types_and_horizon(
        self, subtests
    ):
        bad = deepcopy(self.environment_document)
        bad["states"]["request"]["actions"]["defer"]["next"] = "unknown"
        with pytest.raises(FormatError, match="unknown state"):
            PolicyEnvironment.from_dict(bad)
        bad = deepcopy(self.environment_document)
        del bad["states"]["served"]["actions"]["defer"]
        with pytest.raises(FormatError, match="different action set"):
            PolicyEnvironment.from_dict(bad)
        for field, value in (("horizon", True), ("horizon", 1025), ("discount", 1.01)):
            with subtests.test(field=field, value=value), pytest.raises(FormatError):
                PolicyEnvironment.from_dict({**self.environment_document, field: value})
        graph = {**self.declaration, "outputs": {"allocate": "score"}}
        with pytest.raises(FormatError, match="match all environment"):
            CategoricalPolicy(DecisionGraph.from_dict(graph), self.environment)
        bad = deepcopy(self.environment_document)
        bad["states"]["served"]["inputs"]["load"] = "large"
        with pytest.raises(EvaluationError, match=r"state 'served'.*expects number"):
            CategoricalPolicy(self.graph, PolicyEnvironment.from_dict(bad))

    def test_infinite_return_fails_without_serializing_non_finite_values(self):
        bad = deepcopy(self.environment_document)
        for state in bad["states"].values():
            for edge in state["actions"].values():
                edge["reward"] = 1.78e308
        policy = CategoricalPolicy(self.graph, PolicyEnvironment.from_dict(bad))
        with pytest.raises(EvaluationError, match=r"expected return.*not finite"):
            policy.objective()
        with pytest.raises(
            EvaluationError, match=r"sampled discounted return.*not finite"
        ):
            policy.sample("overflow", seed=42)

    def test_replay_checks_seeded_actions_probabilities_and_return(self, subtests):
        episode = self.policy.sample("sample", seed=42)
        assert [step.action for step in episode.steps] == ["defer", "allocate"]
        assert episode.discounted_return == 0.8
        assert episode.terminated
        saved = json.loads(json.dumps(episode.to_dict()))
        self.policy.verify(PolicyEpisode.from_dict(saved))
        for field, value in (("draw", 0.123), ("reward", 1.2), ("probability", 0.25)):
            bad = deepcopy(saved)
            bad["steps"][0][field] = value
            with (
                subtests.test(field=field),
                pytest.raises(ReplayMismatch, match="step 1 differs"),
            ):
                self.policy.verify(PolicyEpisode.from_dict(bad))
        with pytest.raises(ReplayMismatch, match="different discounted return"):
            self.policy.verify(
                PolicyEpisode.from_dict({**saved, "discounted_return": 2})
            )
        with pytest.raises(ReplayMismatch, match="different graph fingerprint"):
            self.policy.verify(
                PolicyEpisode.from_dict({**saved, "graph_sha256": "0" * 64})
            )
        with pytest.raises(ReplayMismatch, match="different environment fingerprint"):
            self.policy.verify(
                PolicyEpisode.from_dict({**saved, "environment_sha256": "0" * 64})
            )
        bad = deepcopy(saved)
        bad["steps"][0]["next_state"] = None
        with pytest.raises(FormatError, match="continuous episode"):
            PolicyEpisode.from_dict(bad)

    def test_finite_horizon_handles_cycles_and_preserves_episode_boundary(self):
        document = deepcopy(self.environment_document)
        document["initial"] = "request"
        document["horizon"] = 7
        document["discount"] = 0.5
        document["states"] = {
            "request": {
                "inputs": {"load": 1},
                "actions": {
                    "allocate": {"reward": 2, "next": "request"},
                    "defer": {"reward": 2, "next": "request"},
                },
            }
        }
        policy = CategoricalPolicy(self.graph, PolicyEnvironment.from_dict(document))
        episode = policy.sample("cycle", seed=0)
        assert len(episode.steps) == 7
        assert not episode.terminated
        expected = 2 * sum(0.5**index for index in range(7))
        assert episode.discounted_return == expected
        objective = policy.objective(["gain"])
        assert objective.expected_return == expected
        assert objective.gradients["gain"] == 0
        policy.verify(episode)

    def test_optimization_monotone_result_recomputes_on_runnable_graph(self):
        result = optimize_policy(
            self.declaration, self.environment, settings(["gain", "bias"])
        )
        returns = [
            result.baseline.objective.expected_return,
            *(update.objective.expected_return for update in result.updates),
        ]
        assert round(abs(returns[0] - -0.3), 7) == 0
        assert returns[-1] > 1.35
        assert returns[-1] < 1.4
        assert all(right > left for left, right in pairwise(returns))
        assert result.stop_reason == "iteration_limit"
        assert result.selected == result.updates[-1]
        graph = DecisionGraph.from_dict(result.graph)
        fitted = CategoricalPolicy(graph, self.environment)
        assert result.selected.graph_fingerprint == graph.fingerprint
        assert result.selected.objective == fitted.objective(["gain", "bias"])
        assert (
            round(
                abs(
                    self.reference(**result.selected.parameters)
                    - result.selected.objective.expected_return
                ),
                14,
            )
            == 0
        )
        assert (
            result.to_dict()
            == optimize_policy(
                self.declaration, self.environment, settings(["bias", "gain"])
            ).to_dict()
        )
        self.declaration["outputs"].clear()
        assert DecisionGraph.from_dict(result.graph).fingerprint == graph.fingerprint

    def test_line_search_backtracks_and_does_not_move_flat_objective(self):
        graph = {
            "schema": "decisiongraph.graph.v2",
            "nodes": [
                {"id": "w", "op": "literal", "value": 1},
                {"id": "zero", "op": "literal", "value": 0},
                {"id": "square", "op": "multiply", "args": ["w", "w"]},
                {"id": "logit", "op": "subtract", "args": ["zero", "square"]},
            ],
            "outputs": {"yes": "logit", "no": "zero"},
        }
        environment = single_step(graph).environment
        optimized = optimize_policy(
            graph, environment, settings(["w"], iterations=1, rate=100)
        )
        assert len(optimized.updates) == 1
        assert optimized.updates[0].step_size < 100
        assert optimized.selected.objective.expected_return > logistic(-1)
        literal(graph, "w", 0)
        flat = optimize_policy(graph, environment, settings(["w"]))
        assert flat.stop_reason == "gradient_tolerance"
        assert flat.updates == ()
        assert flat.baseline == flat.selected

    def test_nonfinite_trial_is_rejected_and_backtracking_retains_a_valid_graph(self):
        graph = {
            "schema": "decisiongraph.graph.v2",
            "nodes": [
                {"id": "w", "op": "literal", "value": -1},
                {"id": "one", "op": "literal", "value": 1},
                {"id": "zero", "op": "literal", "value": 0},
                {"id": "inverse", "op": "divide", "args": ["one", "w"]},
            ],
            "outputs": {"yes": "zero", "no": "inverse"},
        }
        policy = single_step(graph)
        rate = 1 / policy.objective(["w"]).gradients["w"]
        result = optimize_policy(
            graph, policy.environment, settings(["w"], iterations=1, rate=rate)
        )
        assert round(abs(result.selected.parameters["w"] - -0.5), 7) == 0
        assert (
            round(abs(result.selected.objective.expected_return - logistic(2)), 7) == 0
        )
        assert round(abs(result.selected.step_size - rate / 2), 7) == 0

    def test_cli_run_optimize_and_replay_normal_files(self):
        def invoke(*args):
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                status = main([str(argument) for argument in args])
            result = json.loads(output.getvalue()) if status == 0 else None
            return status, result, errors.getvalue()

        status, objective, errors = invoke(
            "policy-evaluate", GRAPH, ENVIRONMENT, "--parameter", "gain"
        )
        assert (status, errors) == (0, "")
        assert objective["expected_return"] == -0.3
        assert objective["gradients"] == {"gain": 0.75}
        status, optimized, errors = invoke(
            "policy-optimize", GRAPH, ENVIRONMENT, SETTINGS
        )
        assert (status, errors) == (0, "")
        assert optimized["selected"]["expected_return"] > 1.35
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trace.jsonl"
            assert invoke(
                "policy-sample",
                GRAPH,
                ENVIRONMENT,
                output,
                "--seed",
                91,
                "--count",
                5,
            ) == (0, {"written": 5}, "")
            assert invoke("replay-policy", GRAPH, ENVIRONMENT, output) == (
                0,
                {"verified": 5},
                "",
            )
            frozen = output.read_bytes()
            status, _, errors = invoke(
                "policy-sample", GRAPH, ENVIRONMENT, output, "--count", 0
            )
            assert status == 1
            assert "episode count" in errors
            assert output.read_bytes() == frozen
            status, _, errors = invoke("policy-sample", GRAPH, ENVIRONMENT, GRAPH)
            assert status == 1
            assert "overwrite input" in errors
            output.write_bytes(b"")
            status, _, errors = invoke("replay-policy", GRAPH, ENVIRONMENT, output)
            assert status == 1
            assert "no episodes" in errors


def test_replay_policy_rechecks_file_revision_without_a_hash_pin(
    tmp_path, monkeypatch, capsys
):
    trace = tmp_path / "policy.jsonl"
    args = tuple(map(str, (GRAPH, ENVIRONMENT, trace)))
    assert main(("policy-sample", *args, "--count", "3")) == 0
    capsys.readouterr()
    assert main(("replay-policy", *args)) == 0
    expected = capsys.readouterr().out
    original = trace.read_bytes()
    sha = sha256(original).hexdigest()
    assert main(("replay-policy", *args, "--expected-source-sha256", sha)) == 0
    assert capsys.readouterr().out == expected

    policy = CategoricalPolicy(
        DecisionGraph.load(GRAPH),
        PolicyEnvironment.from_dict(json.loads(ENVIRONMENT.read_bytes())),
    )
    appended = json.dumps(policy.sample("added-episode", seed=4).to_dict()).encode(
        "ascii"
    )
    verify = CategoricalPolicy.verify
    mutated = False

    def check(saved, episode):
        nonlocal mutated
        verify(saved, episode)
        if not mutated:
            with trace.open("ab") as output:
                output.write(appended + b"\n")
            mutated = True

    monkeypatch.setattr(CategoricalPolicy, "verify", check)
    assert main(("replay-policy", *args)) == 1
    rejected = capsys.readouterr()
    assert "policy trace source changed during replay" in rejected.err
    assert not rejected.out
    assert trace.read_bytes() == original + appended + b"\n"


def test_replay_policy_retains_duplicate_diagnostics_and_record_limit(
    tmp_path, monkeypatch, capsys
):
    trace = tmp_path / "policy.jsonl"
    args = tuple(map(str, (GRAPH, ENVIRONMENT, trace)))
    assert main(("policy-sample", *args)) == 0
    capsys.readouterr()
    line = trace.read_bytes()
    trace.write_bytes(line * 2)
    assert main(("replay-policy", *args)) == 1
    assert f"{trace}:2: duplicate episode ID 'episode-1'" in capsys.readouterr().err

    record_size = len(line.rstrip(b"\n"))
    monkeypatch.setattr("decisiongraph.policy_trace_source._MAX_TRACE_RECORD_BYTES", record_size)
    trace.write_bytes(line.rstrip(b"\n") + b" \r\n")
    assert main(("replay-policy", *args)) == 1
    assert (
        f"policy trace record exceeds {record_size:,} bytes" in capsys.readouterr().err
    )
