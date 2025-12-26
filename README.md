# Language Decision Processes v2

LDP evaluates decision graphs against local cases and environments, learns from recorded tool episodes, and optimizes stochastic policies. The core runtime uses Python 3.11 or newer and the standard library. The optional PyTorch backend trains neural policies on finite environments.

## Run an experiment

From an installed checkout:

```sh
python -m pip install .
ldp inspect examples/admission.graph.json
ldp run examples/admission.graph.json examples/admission.cases.jsonl admission.trace.jsonl
ldp score admission.trace.jsonl --verify-graph examples/admission.graph.json
```

Each command prints one JSON result for further processing. To run directly from the checkout, use `PYTHONPATH=python python -m ldp` in place of `ldp`. The admission example writes three cases, verifies three traces, and matches all five labeled outputs.

- `inspect GRAPH` reports the graph fingerprint and its input and output types.
- `run GRAPH CASES TRACE` evaluates a JSONL file of cases. The destination is replaced only after all records are valid and written.
- `replay GRAPH TRACE` checks the graph fingerprint and reruns each case, comparing the output names, output values, and ordered node values. It exits with status 1 for invalid or divergent records.
- `score TRACE` reports matches for individual outputs and fully matched cases. Unlabeled cases are counted separately from the scores. Number comparisons support `--abs-tol` and `--rel-tol`, both zero by default. Add [`--verify-graph GRAPH`](guides/decision-graphs.md#verify-and-score-in-one-pass) to check and score the same records in one pass.

## Run a local tool workflow

The inventory example checks stock and requested quantity before reading the
price and calculating the total. It runs with the standard library and returns
`Order total: 72.0.` for the provided order.

```sh
ldp tool-workflow-run examples/inventory.workflow-episode.json \
  examples/inventory.tool-workflow.json examples/inventory.workflow-inputs.json \
  inventory.trace.json
ldp replay-tool-workflow examples/inventory.workflow-episode.json \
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

## Version boundary

The pre-v2 Git archive preserves the original LDP and LMI packages and the replay-buffer work. LDP v2 replaces their Python APIs, command-line contract, and record formats. The neural backend optimizes dense actors for declarative finite environments. The tool runtime supports local declarative functions and the text/function subset of Chat Completions. Provider-specific adapters, rollout servers, language model training, and v1 trajectory conversion are outside the v2 implementation.

```sh
python -m pip install '.[test]'
python -m pytest
```

Original LDP research and code are credited to FutureHouse and contributors. [Citation](CITATION.cff) · [Apache-2.0 license](LICENSE)
