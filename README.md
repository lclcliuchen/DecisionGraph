# DecisionGraph

DecisionGraph evaluates decision graphs against local cases and environments, learns from recorded tool episodes, and optimizes stochastic policies. The core runtime uses Python 3.11 or newer and the standard library. The optional PyTorch backend trains neural policies on finite environments.

## Run an experiment

From an installed checkout:

```sh
python -m pip install .
decisiongraph inspect examples/admission.graph.json
decisiongraph run examples/admission.graph.json examples/admission.cases.jsonl admission.trace.jsonl
decisiongraph score admission.trace.jsonl --verify-graph examples/admission.graph.json
```

Each command prints one JSON result for further processing. To run directly from the checkout, use `PYTHONPATH=python python -m decisiongraph` in place of `decisiongraph`. The admission example writes three cases, verifies three traces, and matches all five labeled outputs.

- `inspect GRAPH` reports the graph fingerprint, its input and output types, node and dependency counts, operation counts, and the input/output node bindings.
- `run GRAPH CASES TRACE` evaluates a JSONL file of cases. The destination is replaced only after all records are valid and written.
- `replay GRAPH TRACE` checks the graph fingerprint and reruns each case, comparing the output names, output values, and ordered node values. It exits with status 1 for invalid or divergent records.
- `score TRACE` reports matches for individual outputs and fully matched cases. Unlabeled cases are counted separately from the scores. Number comparisons support `--abs-tol` and `--rel-tol`, both zero by default. Add [`--verify-graph GRAPH`](guides/decision-graphs.md#verify-and-score-in-one-pass) to check and score the same records in one pass.

## Run a local tool workflow

The inventory example checks stock and requested quantity before reading the
price and calculating the total. It runs with the standard library and returns
`Order total: 72.0.` for the provided order.

```sh
decisiongraph tool-workflow-run examples/inventory.workflow-episode.json \
  examples/inventory.tool-workflow.json examples/inventory.workflow-inputs.json \
  inventory.trace.json
decisiongraph replay-tool-workflow examples/inventory.workflow-episode.json \
  examples/inventory.tool-workflow.json examples/inventory.workflow-inputs.json \
  inventory.trace.json
```

## Guides

- [Decision graphs and local experiments](guides/decision-graphs.md) covers graph
  formats, composed modules, typed inputs, derivatives, literal fitting, and replay.
- [Stochastic policies and decision environments](guides/stochastic-policies.md)
  covers seeded rollouts, batch recovery, optimization, search, and off-policy
  evaluation.
- [Neural policy training and inference](guides/neural-policies.md) covers the
  optional PyTorch backend, recorded experience, checkpoint selection, and async
  inference.
- [Tool episodes, workflows, and evaluation](guides/tool-workflows.md) covers
  local tool controllers, resource planning, typed JSON scoring, recovery,
  memory, prompt evaluation, and the Chat Completions adapter.
- [Python API recipes](guides/python-api.md) shows the corresponding package
  entry points.

The neural backend optimizes dense actors for declarative finite environments. The tool runtime supports local declarative functions and the text/function subset of Chat Completions.

```sh
python -m pip install '.[test]'
python -m pytest
```

Distributed under the [Apache-2.0 license](LICENSE).
