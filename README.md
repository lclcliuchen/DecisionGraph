# Language Decision Processes v2

LDP evaluates a decision graph against local cases, records each computed value, and checks whether the decisions can be reproduced from the same graph. The v2 runtime uses Python 3.11 or newer and the standard library.

## Run an experiment

From an installed checkout:

```sh
python -m pip install .
ldp inspect examples/admission.graph.json
ldp run examples/admission.graph.json examples/admission.cases.jsonl admission.trace.jsonl
ldp replay examples/admission.graph.json admission.trace.jsonl
ldp score admission.trace.jsonl
```

All four commands print one JSON result for further processing. To run directly from the checkout, use `PYTHONPATH=python python -m ldp` in place of `ldp`. The admission example writes three cases, verifies three traces, and matches all five labeled outputs.

- `inspect GRAPH` reports the graph fingerprint and its input and output types.
- `run GRAPH CASES TRACE` evaluates a JSONL file of cases. The destination is replaced only after all records are valid and written.
- `replay GRAPH TRACE` checks the graph fingerprint and reruns each case, comparing the output names, output values, and ordered node values. It exits with status 1 for invalid or divergent records.
- `score TRACE` reports matches for individual outputs and fully matched cases. Unlabeled cases are counted separately from the scores. Number comparisons support `--abs-tol` and `--rel-tol`, both zero by default. Use `replay` to verify the trace before reporting the scores.

## Graph and record formats

A graph object uses the `ldp.graph.v2` schema. It contains a `nodes` array and an `outputs` map from result names to node IDs. References can point forward or backward in the array as long as the graph has no cycles. The compiler checks arity and scalar types before any cases are evaluated.

| Node or operation | Inputs | Result |
| --- | --- | --- |
| `input` | A case field named by `name`, with `type` of `number`, `boolean`, or `label` | That typed value |
| `literal` | A scalar `value` | That typed constant |
| `add`, `subtract`, `multiply`, `divide` | Two numbers | A number |
| `less_than`, `at_least` | Two numbers | A boolean |
| `equals` | Two values with the same type | A boolean |
| `both`, `either` | Two booleans | A boolean |
| `negate` | One boolean | A boolean |
| `select` | A boolean followed by two values with the same type | The first value if true, otherwise the second |

The operations above reference their arguments using an `args` array of node IDs. The evaluator records all nodes in dependency order, including both branches of a selection. Numbers are finite binary64 values, booleans have their own type, and labels are strings. Each case has an `id`, an `inputs` object, and an optional `expected` object containing a subset of labeled outputs.

```json
{"id":"trial-1","inputs":{"estimated_cost":5,"budget_limit":8,"reviewed":true},"expected":{"decision":"accept"}}
```

Each line of a trace uses `ldp.trace.v2` and stores the graph's SHA-256 identifier, the case, typed outputs, and node values. The fingerprint is calculated from a sorted-key JSON encoding of the graph declaration. Declaration order within arrays contributes to the identity. The formats reject duplicate JSON keys and repeated case IDs within one file.

## Python API

```python
from ldp import Case, DecisionGraph, run_case, score_traces, verify_trace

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

## Version boundary

The pre-v2 Git archive preserves the original LDP and LMI packages and the replay-buffer work. LDP v2 replaces their Python APIs, command-line contract, and record formats. Provider integrations, tool-enabled agents and rollout servers, neural training, and v1 trajectory conversion are outside the v2 implementation.

```sh
PYTHONPATH=python python -m unittest discover -s tests -v
```

Original LDP research and code are credited to FutureHouse and contributors. [Citation](CITATION.cff) · [Apache-2.0 license](LICENSE)
