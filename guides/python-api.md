# Python API recipes

Run the examples from the repository root. [Start here](../README.md)

## Python API

```python
from decisiongraph import Case, DecisionGraph, run_case, score_traces, verify_trace

graph = DecisionGraph.load("examples/admission.graph.json")
case = Case.from_dict({
    "id": "trial-1",
    "inputs": {"estimated_cost": 5, "budget_limit": 8, "reviewed": True},
    "expected": {"decision": "accept"},
})
trace = run_case(graph, case)
verify_trace(graph, trace)
assert score_traces([trace]).case_accuracy == 1.0
```

Use `tune_literals(graph_declaration, cases, sweep_declaration)` for parameter
search from Python. It returns a `SweepResult` with the baseline and selected
scores, a runnable graph declaration, and the alternative trials.
Pass `holdout=cases` with a separate iterable for fixed-graph evaluation.

To run episodes from Python, compile the plan with
`RolloutPlan.from_dict(graph, plan_declaration)`, parse inputs with
`Episode.from_dict`, and call `run_episode(graph, plan, episode)`.
`verify_episode` and `score_episodes` operate on its resulting trace.

For a stochastic policy, parse the environment with
`PolicyEnvironment.from_dict(environment)` and construct
`CategoricalPolicy(graph, environment)`. Call `policy.objective(["gain"])`
for a return and gradient, or `policy.sample("example", seed=42)` followed by
`policy.verify(trace)` for replay. `optimize_policy(graph_declaration,
environment, settings)` returns the structured training report.

With PyTorch installed, import `TrainerSpec`, `PolicyTrainer`, and
`NeuralCheckpoint` from `decisiongraph.neural`. Construct a trainer with
`PolicyTrainer(TrainerSpec.from_dict(settings), environments)`. Use
`trainer.fit(steps)` to update it, `trainer.evaluate()` to score it, and
`trainer.checkpoint().save(path)` to persist it. Pass a loaded checkpoint
as the trainer's `checkpoint` argument to continue training, or use
`checkpoint.actor()` and `evaluate_actor(actor, environments)` for evaluation.

Import `ToolEpisode`, `FixtureTransport`, `run_tool_episode`, and
`verify_tool_episode` from `decisiongraph.tooling`. Parse the episode and fixture with
`from_dict`, pass them to `run_tool_episode`, then pass the episode and trace
to `verify_tool_episode`. A caller can inspect the immutable wire requests in
a custom model transport without changing the episode's local tool allowlist.

For a recorded episode that needs a durable pause point, use `ToolFixture`
and `iter_tool_fixture` from `decisiongraph.tooling`. A checkpoint records the complete
prefix after each attempt, including errors that can be retried. Save its
`to_dict()` value as JSON and load it with `ToolFixtureProgress.from_dict`.
Resuming verifies the fixture, episode, optional memory selection, and every
saved attempt before advancing. This repeats earlier pure tool operations
locally to verify their results. A checkpoint with no stop reason can resume.
A completed checkpoint provides the existing `ToolTranscript` format.

```python
from decisiongraph.tooling import ToolFixture, ToolFixtureProgress, iter_tool_fixture

tape = ToolFixture.from_dict(fixture_document)
first = next(iter_tool_fixture(episode, tape, max_new_attempts=1))
restored = ToolFixtureProgress.from_dict(first.to_dict())
for checkpoint in iter_tool_fixture(episode, tape, resume=restored):
    if checkpoint.complete:
        transcript = checkpoint.transcript()
```

Use `MemoryStore(path).learn(episode, trace, MemoryFeedback.from_dict(label))`
to record labelled evidence. Pass `memory=store.select(next_episode)` to
`run_tool_episode` to augment the next request. `store.verify_selection` checks
a recorded selection against the original database contents.

Use `ToolSuite`, `ToolReplyCache`, and `PromptSearchSettings` from
`decisiongraph.tooling.evaluation` to load the offline evaluation inputs. Call
`evaluate_tools(suite, fixtures)` for a baseline or
`search_tool_prompts(settings, training, holdout, fixtures)` to rank prompts.
Pass the report's serialized document to `verify_tool_evaluation` or
`verify_tool_prompt_search` with the corresponding input declarations.
