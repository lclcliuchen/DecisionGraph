import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

from ldp import (
    CategoricalPolicy,
    DecisionGraph,
    EvaluationError,
    FormatError,
    PolicyEnvironment,
    PolicyEpisode,
    ReplayMismatch,
    optimize_policy,
)
from ldp.cli import main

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
        "schema": "ldp.policy-environment.v2",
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
        "schema": "ldp.policy-optimizer.v2",
        "parameters": parameters,
        "iterations": iterations,
        "learning_rate": rate,
    }


class PolicyTests(unittest.TestCase):
    def setUp(self):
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
                outcomes = (
                    edge["outcomes"] if "outcomes" in edge else [{**edge, "weight": 1}]
                )
                total = sum(item["weight"] for item in outcomes)
                for item in outcomes:
                    yield from visit(
                        item["next"],
                        time + 1,
                        mass * probability * item["weight"] / total,
                        reward + source["discount"] ** time * item["reward"],
                    )

        return math.fsum(visit(source["initial"], 0, 1, 0))

    def test_exact_return_and_analytic_gradients_match_path_enumeration(self):
        for gain, bias in ((0, 0), (0.4, -0.15), (-2.3, 0.8)):
            with self.subTest(gain=gain, bias=bias):
                graph = deepcopy(self.declaration)
                literal(graph, "gain", gain)
                literal(graph, "bias", bias)
                policy = CategoricalPolicy(
                    DecisionGraph.from_dict(graph), self.environment
                )
                result = policy.objective(["gain", "bias", "base"])
                self.assertAlmostEqual(
                    result.expected_return, self.reference(gain, bias), places=14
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
                self.assertAlmostEqual(
                    result.gradients["gain"], expected_gain, places=9
                )
                self.assertAlmostEqual(
                    result.gradients["bias"], expected_bias, places=9
                )
                self.assertAlmostEqual(
                    result.gradients["base"], -expected_bias, places=9
                )

    def test_gradient_flows_through_division_shared_edges_and_fixed_selections(self):
        declaration = {
            "schema": "ldp.graph.v2",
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
        self.assertAlmostEqual(value.expected_return, probability)
        self.assertAlmostEqual(value.gradients["w"], rate * (2 * x / d - x * x / d**2))
        self.assertAlmostEqual(value.gradients["two"], -rate * x * x / d**2)
        literal(declaration, "flag", False)
        shifted = single_step(declaration).objective(["w", "two"])
        expected = logistic(x - 2)
        self.assertAlmostEqual(shifted.expected_return, expected)
        self.assertAlmostEqual(shifted.gradients["w"], expected * (1 - expected))
        self.assertAlmostEqual(shifted.gradients["two"], -expected * (1 - expected))
        declaration["nodes"][-2]["args"][0] = "unused"
        with self.assertRaisesRegex(
            FormatError, "parameter-dependent branch condition"
        ):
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
        self.assertAlmostEqual(result.expected_return, self.reference(0, 0), places=14)
        epsilon = 1e-5
        expected_gain = (self.reference(epsilon, 0) - self.reference(-epsilon, 0)) / (
            2 * epsilon
        )
        expected_bias = (self.reference(0, epsilon) - self.reference(0, -epsilon)) / (
            2 * epsilon
        )
        self.assertAlmostEqual(result.gradients["gain"], expected_gain, places=9)
        self.assertAlmostEqual(result.gradients["bias"], expected_bias, places=9)

        episode = policy.sample("stochastic", seed=1)
        first, final = episode.steps
        self.assertEqual(
            (first.outcome, first.outcome_probability, first.next_state),
            (1, 0.75, "waiting"),
        )
        self.assertGreater(first.outcome_draw, 0.25)
        self.assertEqual(final.action, "defer")
        self.assertIsNone(final.outcome_draw)
        self.assertAlmostEqual(episode.discounted_return, 1.2)
        document = episode.to_dict()
        policy.verify(PolicyEpisode.from_dict(document))
        document["steps"][0]["outcome"] = 0
        with self.assertRaisesRegex(ReplayMismatch, "step 1 differs"):
            policy.verify(PolicyEpisode.from_dict(document))
        choices[1]["weight"] = 0
        with self.assertRaisesRegex(FormatError, "outcome weight"):
            PolicyEnvironment.from_dict(self.environment_document)

    def test_disconnected_parameter_has_zero_gradient_and_bool_is_rejected(self):
        declaration = deepcopy(self.declaration)
        declaration["nodes"] += [
            {"id": "unused", "op": "literal", "value": 3},
            {"id": "flag", "op": "literal", "value": True},
        ]
        policy = CategoricalPolicy(
            DecisionGraph.from_dict(declaration), self.environment
        )
        self.assertEqual(policy.objective(["unused"]).gradients, {"unused": 0})
        for bad, message in (
            (["flag"], "numeric graph literal"),
            (["load"], "numeric graph literal"),
            (["gain", "gain"], "unique"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(FormatError, message):
                policy.objective(bad)

    def test_probability_normalization_handles_extreme_finite_logits(self):
        policy = single_step({
            "schema": "ldp.graph.v2",
            "nodes": [
                {"id": "winner", "op": "literal", "value": 1.7e308},
                {"id": "loser", "op": "literal", "value": -1.7e308},
            ],
            "outputs": {"yes": "winner", "no": "loser"},
        })
        self.assertEqual(policy.probabilities["start"], {"yes": 1, "no": 0})
        value = policy.objective(["winner", "loser"])
        self.assertEqual(value.expected_return, 1)
        self.assertEqual(value.gradients, {"winner": 0, "loser": 0})
        self.assertEqual(policy.sample("choice", seed=12).steps[0].action, "yes")

    def test_environment_rejects_invalid_actions_states_types_and_horizon(self):
        bad = deepcopy(self.environment_document)
        bad["states"]["request"]["actions"]["defer"]["next"] = "unknown"
        with self.assertRaisesRegex(FormatError, "unknown state"):
            PolicyEnvironment.from_dict(bad)
        bad = deepcopy(self.environment_document)
        del bad["states"]["served"]["actions"]["defer"]
        with self.assertRaisesRegex(FormatError, "different action set"):
            PolicyEnvironment.from_dict(bad)
        for field, value in (("horizon", True), ("horizon", 1025), ("discount", 1.01)):
            with self.subTest(field=field, value=value), self.assertRaises(FormatError):
                PolicyEnvironment.from_dict({**self.environment_document, field: value})
        with self.assertRaisesRegex(FormatError, "match all environment"):
            graph = {**self.declaration, "outputs": {"allocate": "score"}}
            CategoricalPolicy(DecisionGraph.from_dict(graph), self.environment)
        bad = deepcopy(self.environment_document)
        bad["states"]["served"]["inputs"]["load"] = "large"
        with self.assertRaisesRegex(EvaluationError, "state 'served'.*expects number"):
            CategoricalPolicy(self.graph, PolicyEnvironment.from_dict(bad))

    def test_infinite_return_fails_without_serializing_non_finite_values(self):
        bad = deepcopy(self.environment_document)
        for state in bad["states"].values():
            for edge in state["actions"].values():
                edge["reward"] = 1.78e308
        policy = CategoricalPolicy(self.graph, PolicyEnvironment.from_dict(bad))
        with self.assertRaisesRegex(EvaluationError, "expected return.*not finite"):
            policy.objective()
        with self.assertRaisesRegex(
            EvaluationError, "sampled discounted return.*not finite"
        ):
            policy.sample("overflow", seed=42)

    def test_replay_checks_seeded_actions_probabilities_and_return(self):
        episode = self.policy.sample("sample", seed=42)
        self.assertEqual([step.action for step in episode.steps], ["defer", "allocate"])
        self.assertEqual(episode.discounted_return, 0.8)
        self.assertTrue(episode.terminated)
        saved = json.loads(json.dumps(episode.to_dict()))
        self.policy.verify(PolicyEpisode.from_dict(saved))
        for field, value in (("draw", 0.123), ("reward", 1.2), ("probability", 0.25)):
            bad = deepcopy(saved)
            bad["steps"][0][field] = value
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ReplayMismatch, "step 1 differs"),
            ):
                self.policy.verify(PolicyEpisode.from_dict(bad))
        with self.assertRaisesRegex(ReplayMismatch, "different discounted return"):
            self.policy.verify(
                PolicyEpisode.from_dict({**saved, "discounted_return": 2})
            )
        with self.assertRaisesRegex(ReplayMismatch, "different graph fingerprint"):
            self.policy.verify(
                PolicyEpisode.from_dict({**saved, "graph_sha256": "0" * 64})
            )
        with self.assertRaisesRegex(
            ReplayMismatch, "different environment fingerprint"
        ):
            self.policy.verify(
                PolicyEpisode.from_dict({**saved, "environment_sha256": "0" * 64})
            )
        bad = deepcopy(saved)
        bad["steps"][0]["next_state"] = None
        with self.assertRaisesRegex(FormatError, "continuous episode"):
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
        self.assertEqual(len(episode.steps), 7)
        self.assertFalse(episode.terminated)
        expected = 2 * sum(0.5**index for index in range(7))
        self.assertEqual(episode.discounted_return, expected)
        objective = policy.objective(["gain"])
        self.assertEqual(objective.expected_return, expected)
        self.assertEqual(objective.gradients["gain"], 0)
        policy.verify(episode)

    def test_optimization_monotone_result_recomputes_on_runnable_graph(self):
        result = optimize_policy(
            self.declaration, self.environment, settings(["gain", "bias"])
        )
        returns = [
            result.baseline.objective.expected_return,
            *(update.objective.expected_return for update in result.updates),
        ]
        self.assertAlmostEqual(returns[0], -0.3)
        self.assertGreater(returns[-1], 1.35)
        self.assertLess(returns[-1], 1.4)
        self.assertTrue(all(right > left for left, right in pairwise(returns)))
        self.assertEqual(result.stop_reason, "iteration_limit")
        self.assertEqual(result.selected, result.updates[-1])
        graph = DecisionGraph.from_dict(result.graph)
        fitted = CategoricalPolicy(graph, self.environment)
        self.assertEqual(result.selected.graph_fingerprint, graph.fingerprint)
        self.assertEqual(result.selected.objective, fitted.objective(["gain", "bias"]))
        self.assertAlmostEqual(
            self.reference(**result.selected.parameters),
            result.selected.objective.expected_return,
            places=14,
        )
        self.assertEqual(
            result.to_dict(),
            optimize_policy(
                self.declaration, self.environment, settings(["bias", "gain"])
            ).to_dict(),
        )
        self.declaration["outputs"].clear()
        self.assertEqual(
            DecisionGraph.from_dict(result.graph).fingerprint, graph.fingerprint
        )

    def test_line_search_backtracks_and_does_not_move_flat_objective(self):
        graph = {
            "schema": "ldp.graph.v2",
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
        self.assertEqual(len(optimized.updates), 1)
        self.assertLess(optimized.updates[0].step_size, 100)
        self.assertGreater(optimized.selected.objective.expected_return, logistic(-1))
        literal(graph, "w", 0)
        flat = optimize_policy(graph, environment, settings(["w"]))
        self.assertEqual(flat.stop_reason, "gradient_tolerance")
        self.assertEqual(flat.updates, ())
        self.assertEqual(flat.baseline, flat.selected)

    def test_nonfinite_trial_is_rejected_and_backtracking_retains_a_valid_graph(self):
        graph = {
            "schema": "ldp.graph.v2",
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
        self.assertAlmostEqual(result.selected.parameters["w"], -0.5)
        self.assertAlmostEqual(result.selected.objective.expected_return, logistic(2))
        self.assertAlmostEqual(result.selected.step_size, rate / 2)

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
        self.assertEqual((status, errors), (0, ""))
        self.assertEqual(objective["expected_return"], -0.3)
        self.assertEqual(objective["gradients"], {"gain": 0.75})
        status, optimized, errors = invoke(
            "policy-optimize", GRAPH, ENVIRONMENT, SETTINGS
        )
        self.assertEqual((status, errors), (0, ""))
        self.assertGreater(optimized["selected"]["expected_return"], 1.35)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trace.jsonl"
            self.assertEqual(
                invoke(
                    "policy-sample",
                    GRAPH,
                    ENVIRONMENT,
                    output,
                    "--seed",
                    91,
                    "--count",
                    5,
                ),
                (0, {"written": 5}, ""),
            )
            self.assertEqual(
                invoke("replay-policy", GRAPH, ENVIRONMENT, output),
                (0, {"verified": 5}, ""),
            )
            frozen = output.read_bytes()
            status, _, errors = invoke(
                "policy-sample", GRAPH, ENVIRONMENT, output, "--count", 0
            )
            self.assertEqual(status, 1)
            self.assertIn("episode count", errors)
            self.assertEqual(output.read_bytes(), frozen)
            status, _, errors = invoke("policy-sample", GRAPH, ENVIRONMENT, GRAPH)
            self.assertEqual(status, 1)
            self.assertIn("overwrite input", errors)
            output.write_bytes(b"")
            status, _, errors = invoke("replay-policy", GRAPH, ENVIRONMENT, output)
            self.assertEqual(status, 1)
            self.assertIn("no episodes", errors)


if __name__ == "__main__":
    unittest.main()
