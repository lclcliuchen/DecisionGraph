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

Each command prints one JSON result for further processing. To run directly from the checkout, use `PYTHONPATH=python python -m ldp` in place of `ldp`. The admission example writes three cases, verifies three traces, and matches all five labeled outputs.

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

## Tune graph literals

Evaluate alternative settings for a graph without changing its inputs, outputs,
or operation types.

```sh
ldp tune examples/admission.graph.json examples/admission.reserve.cases.jsonl examples/admission.sweep.json > sweep.json
```

A sweep uses the `ldp.sweep.v2` schema and maps literal node IDs to arrays of
distinct, same-type values. The example selects a budget reserve of 2, moving
from two to three fully matched cases. The `ldp.sweep-report.v2` report
includes the baseline, every alternative's score or evaluation error, and the chosen graph
declaration in `graph`. The declaration can be saved as JSON and passed to
`ldp run` on a separate set of cases.

Search is limited to 256 combinations and requires at least one labeled
case. Alternatives rank by fully matched cases and then by matched outputs,
using exact equality. Ties keep the baseline or the first equal best
alternative. Literal IDs are traversed alphabetically, and each value array
keeps its declared order. The baseline must evaluate successfully on all
cases. Alternatives that fail evaluation are included in the report and
excluded from selection.

### Evaluate on holdout cases

```sh
ldp tune examples/admission.graph.json examples/admission.reserve.cases.jsonl \
  examples/admission.sweep.json --holdout examples/admission.holdout.cases.jsonl
```

The positional case file supplies the development cases that determine the
winner. Once the winner is fixed, the report scores the baseline and the
selected graph on the holdout file. Their results appear separately under
`holdout`. Both files require labels and distinct case IDs across the split.
The holdout scores do not change the selected graph or rank other trials.

In this example, the chosen graph moves from 2/3 to 3/3 fully matched
development cases and from 3/3 to 2/3 on holdout. The additional report
contains SHA-256 fingerprints of both case sets. Each fingerprint covers
the input order and the normalized JSON for each case, serialized with
sorted keys and a trailing newline per record.

## Run local episodes

A rollout carries selected outputs into the next graph evaluation. A plan
uses the `ldp.rollout.v2` schema and maps graph input names to same-type graph
outputs in `state`. An optional `terminal` field names a boolean output. A
true terminal output ends the episode after recording that step.

```sh
ldp rollout examples/battery.graph.json examples/battery.rollout.json examples/battery.episodes.jsonl battery.trace.jsonl
ldp replay-rollouts examples/battery.graph.json examples/battery.rollout.json battery.trace.jsonl
ldp score-rollouts battery.trace.jsonl
```

Each input line contains an episode ID, an `initial` value for each state
input, and up to 1,024 ordered `observations`. Each observation supplies
all remaining graph inputs and may label expected outputs. The battery
example runs two episodes, records four steps, and matches six labeled
outputs. One episode stops early when the battery is depleted. The other
uses all of its observations.

Each `ldp.rollout-trace.v2` record stores the plan fingerprint, original
episode, termination flag, and ordinary step traces. Replay reruns the
episode and compares the ordered evidence. Scoring counts only visited
steps. It reports how many episodes terminated and grades their executed
steps using the recorded labels. Use replay before scoring a saved trace.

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

Use `tune_literals(graph_declaration, cases, sweep_declaration)` for parameter
search from Python. It returns a `SweepResult` with the baseline and selected
scores, a runnable graph declaration, and the alternative trials.
Pass `holdout=cases` with a separate iterable for fixed-graph evaluation.

To run episodes from Python, compile the plan with
`RolloutPlan.from_dict(graph, plan_declaration)`, parse inputs with
`Episode.from_dict`, and call `run_episode(graph, plan, episode)`.
`verify_episode` and `score_episodes` operate on its resulting trace.

## Version boundary

The pre-v2 Git archive preserves the original LDP and LMI packages and the replay-buffer work. LDP v2 replaces their Python APIs, command-line contract, and record formats. Provider integrations, tool-enabled agents and rollout servers, neural training, and v1 trajectory conversion are outside the v2 implementation.

```sh
PYTHONPATH=python python -m unittest discover -s tests -v
```

Original LDP research and code are credited to FutureHouse and contributors. [Citation](CITATION.cff) · [Apache-2.0 license](LICENSE)
