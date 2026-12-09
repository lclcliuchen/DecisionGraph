# Tool episodes, workflows, and evaluation

Run the examples from the repository root. [Start here](../README.md)

## Run a text and tool episode

```sh
decisiongraph tool-run examples/catalog.tool-episode.json catalog.trace.json \
  --fixture examples/catalog.tool-fixture.json
decisiongraph replay-tools examples/catalog.tool-episode.json catalog.trace.json
```

The catalog example looks up a unit price and multiplies it by six. It uses
three model turns, makes two tool calls, and returns a total of 72. The
fixture pins each reply to the SHA-256 fingerprint of its expected request.

An `decisiongraph.tool-episode.v2` document gives the model name, initial text messages,
an explicit tool allowlist, and the limits. Messages may start with a system
or developer instruction and must include user text. The tool declarations use
unique function names and one of these operations.

| Operation | Arguments | Result |
| --- | --- | --- |
| `lookup` | String `key` | The scalar at that key in the declaration's `entries` |
| `add` | Numeric `left` and `right` | Their finite sum |
| `multiply` | Numeric `left` and `right` | Their finite product |
| `graph` | The inputs declared by a decision graph | One selected scalar graph output |

Calls run in the order proposed. Each tool result references its call ID and
carries either a typed value or an error code. Undeclared tools, malformed
arguments, and missing lookup keys produce typed errors. Call IDs must be
unique across an episode. The model sees tool schemas and individual returned
values. Declared lookup entries stay local until a requested key is returned.

| Limit | Behavior |
| --- | --- |
| `model_turns` | Counts requests, including failed attempts, up to 32 |
| `model_retries` | Counts model failures allowed before the next attempt, up to 16 across the episode |
| `tool_calls` | Counts each dispatched call, including errors, up to 128. Rejects a proposed batch that does not fit the remaining budget |
| `tool_errors` | Stops immediately on the specified error count, even during a batch |
| `completion_tokens` | Optional per-request model limit between 1 and 8,192 that defaults to 1,024 |

`tool-run` writes one atomic `decisiongraph.tool-transcript.v2` document and reports its
stopping reason. A refusal, truncation, or exhausted budget still produces a
trace. `replay-tools` rebuilds each request from the supplied episode and
the recorded model replies. It reruns the local tools and verifies their
values, call IDs, request hashes, and stopping point without contacting a
model server. Replay verifies transcript consistency given those replies.

To persist each completed attempt while using a fixture, start with a new
checkpoint and use `--resume` on later invocations. `--max-new-attempts`
defaults to one. Replay checks each saved attempt against the supplied fixture
and exports an ordinary transcript once the episode reaches a stopping point.

```sh
decisiongraph tool-stage examples/catalog.tool-episode.json catalog.checkpoint.json \
  --fixture examples/catalog.tool-fixture.json
decisiongraph tool-stage examples/catalog.tool-episode.json catalog.checkpoint.json \
  --fixture examples/catalog.tool-fixture.json --resume --max-new-attempts 2
decisiongraph replay-tool-stage examples/catalog.tool-episode.json catalog.checkpoint.json \
  --fixture examples/catalog.tool-fixture.json --trace catalog.trace.json
```

### Run from actual local tool observations

An `decisiongraph.tool-workflow.v2` program supplies a local controller for a tool
episode. It declares typed inputs, a starting step, and an acyclic graph of
tool calls, conditions, and final answers. A step can read a successful
earlier result, branch on a scalar value, or follow its `on_error` destination.
Tool names and arguments are validated against the episode's declarations. The controller
uses local tool results directly and applies the episode's usual turn, call,
and error limits.

Argument references are checked against the possible result types of the
source tool. A lookup can return different scalar types for different keys.
If an observed value has the wrong type for a subsequent call, that call
records an invalid-arguments error and can follow its configured fallback.

The inventory program looks up stock, checks quantity with a decision graph,
looks up the unit price, and calculates the total when all checks pass. The
included `starter` order for six units returns `Order total: 72.0.` after four
tool calls. Changing the input values can select a different route.

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.tool-workflow.json
inputs=examples/inventory.workflow-inputs.json
decisiongraph tool-workflow-run "$episode" "$workflow" "$inputs" inventory.trace.json
decisiongraph replay-tool-workflow "$episode" "$workflow" "$inputs" inventory.trace.json
decisiongraph tool-workflow-stage "$episode" "$workflow" "$inputs" inventory.checkpoint.json
decisiongraph tool-workflow-stage "$episode" "$workflow" "$inputs" inventory.checkpoint.json \
  --resume --max-new-attempts 4
decisiongraph replay-tool-workflow-stage "$episode" "$workflow" "$inputs" \
  inventory.checkpoint.json --trace inventory.recovered.json
```

Workflow replay binds the episode, program, and input values and reconstructs
the choices from actual local tool observations. Staged runs atomically save
each verified attempt. Resume replays the saved prefix to recover controller
state. All tools in these workflows are local, deterministic operations.

#### Route on a boolean input or result

A step with `condition`, `when_true`, and `when_false` selects a successor
using a boolean input, literal, or previously successful tool result. The
runtime resolves these steps before producing the next reply. Selecting a
successor consumes zero model turns and zero tool calls.

```sh
episode=examples/delivery.workflow-episode.json
workflow=examples/delivery.optional-fee.tool-workflow.json
suite=examples/delivery.optional-fee.tool-workflow-suite.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$suite" routing.report.json
decisiongraph replay-tool-workflow-evaluation "$episode" "$workflow" "$suite" routing.report.json
```

The pickup case returns a total of 35 in one turn with zero tool calls. The
delivery cases use one local addition each and return totals of 41 and 35.
The suite checks the selected outcome and the dispatched call arguments.

Review a recorded route to see each condition value and chosen destination.
Each decision carries the fingerprint of the request at which the controller
resolved it. The review verifies the source trace before reconstructing the
decisions.

```sh
episode=examples/delivery.workflow-episode.json
workflow=examples/delivery.optional-fee.tool-workflow.json
printf '%s\n' '{"delivery":false,"price":35,"fee":6}' > pickup.inputs.json
decisiongraph tool-workflow-run "$episode" "$workflow" pickup.inputs.json pickup.trace.json
decisiongraph tool-workflow-review-branches "$episode" "$workflow" pickup.inputs.json \
  pickup.trace.json pickup.route.json
decisiongraph replay-tool-workflow-branch-review "$episode" "$workflow" pickup.inputs.json \
  pickup.trace.json pickup.route.json
```

#### Bind a decision graph to a condition

A `condition` can contain a decision `graph`, its input `arguments`, and
the selected boolean `output`. Bind each graph input to a typed literal,
workflow input, or successful tool result. The controller evaluates the
graph before producing the next reply. If the graph fails and the step
declares `on_error`, the controller follows that destination. The branch
review records the graph fingerprint and the evaluation error for that
route.

```sh
episode=examples/delivery.workflow-episode.json
workflow=examples/delivery.graph-fee.tool-workflow.json
suite=examples/delivery.graph-fee.tool-workflow-suite.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$suite" graph-routing.report.json
decisiongraph replay-tool-workflow-evaluation "$episode" "$workflow" "$suite" graph-routing.report.json
```

The graph tests whether delivery is selected and the fee is nonzero. The
waived-fee case returns the original price in one turn with zero tool calls.
All three cases match their expected totals and call sequences.

#### Group independent tool calls

A step can contain `calls` with 2 to 32 distinct call IDs. The calls share
one turn and can use inputs or results from completed preceding steps. On
success, later steps can refer to each result by its call ID. If any member
fails and the episode can continue, the group takes its `on_error` path. The
whole group must fit the remaining call budget, and a tool error limit can
stop dispatch partway through the group.

```sh
decisiongraph tool-workflow-run examples/delivery.workflow-episode.json \
  examples/delivery.batch.tool-workflow.json examples/delivery.workflow-inputs.json \
  delivery.trace.json
decisiongraph replay-tool-workflow examples/delivery.workflow-episode.json \
  examples/delivery.batch.tool-workflow.json examples/delivery.workflow-inputs.json \
  delivery.trace.json
```

The delivery example obtains the unit price and delivery fee in one group,
then calculates the subtotal and delivered total. The included order returns
`Delivered total: 79.0.` in four turns with four calls. Separate price and fee
steps use five turns for the same order and calls.

Python callers can await `run_tool_workflow_async(bound, executor=executor,
tool_parallelism=2)` or use `iter_tool_workflow_async` to save progress after
each complete attempt. The supplied `AsyncToolExecutor` must return the
declared tool's result. The transcript uses original call order even when
executor tasks finish in a different order. Resume verifies saved values
with local tools before the executor receives any new work. Synchronous and
asynchronous runs share the same checkpoint and trace formats.

### Evaluate and resume a workflow suite

An `decisiongraph.tool-workflow-suite.v2` document supplies up to 32 ordered task cases
with typed inputs, an expected stop, and the expected ordered list of dispatched
tool names and error codes. A completed case checks the final answer, typed
outputs, or both. Reports count outcome matches, call sequence matches, and
cases meeting both checks. They also give actual turns, tool calls, errors,
and the caps reserved per suite. For a budget stop, the case supplies
`expected_stop` and omits completion expectations.

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.tool-workflow.json
suite=examples/inventory.tool-workflow-suite.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$suite" inventory.report.json
decisiongraph replay-tool-workflow-evaluation "$episode" "$workflow" "$suite" inventory.report.json
decisiongraph tool-workflow-evaluate "$episode" examples/inventory.quote-only.workflow.json \
  "$suite" quote-only.report.json
decisiongraph tool-workflow-evaluate-stage "$episode" "$workflow" "$suite" suite.checkpoint.json \
  --max-new-attempts 7
decisiongraph tool-workflow-evaluate-stage "$episode" "$workflow" "$suite" suite.checkpoint.json \
  --resume --max-new-attempts 14
decisiongraph replay-tool-workflow-evaluation-stage "$episode" "$workflow" "$suite" \
  suite.checkpoint.json --report inventory.recovered.report.json
```

The inventory suite contains two valid orders, an out-of-stock product, an
oversized quantity, an unknown product, and a product without a price. The
inventory workflow matches all six outcomes and call sequences with 15 tool
calls. The price-only baseline matches three outcomes with nine calls and
skips the required inventory checks. The suite checkpoint saves both completed
cases and the current case's attempts. A verified complete checkpoint produces
the same report as a single run.

#### Evaluate the same request against different catalogs

A case can set `lookup_entries` to a mapping from declared lookup tool names
to replacement tables. Each replacement supplies a complete table for that
case. Values use the scalar types already declared by the corresponding
tool. Each case can carry up to 256 KiB of serialized catalog data.
The inventory example evaluates the same six-unit order at two prices,
with a missing price, and with zero stock.
[Case definitions](../examples/inventory.catalogs.tool-workflow-suite.json)

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.tool-workflow.json
suite=examples/inventory.catalogs.tool-workflow-suite.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$suite" catalogs.report.json
decisiongraph replay-tool-workflow-evaluation "$episode" "$workflow" "$suite" catalogs.report.json
decisiongraph tool-workflow-suite-bind "$episode" "$workflow" "$suite" catalogs.native-suite.json
decisiongraph tool-workflow-evaluation-capture "$episode" "$workflow" "$suite" \
  catalogs.report.json catalogs.reply-cache.json
decisiongraph tool-evaluate catalogs.native-suite.json catalogs.reply-cache.json catalogs.native-report.json
decisiongraph replay-tool-evaluation catalogs.native-suite.json catalogs.native-report.json \
  --fixtures catalogs.reply-cache.json
```

All four cases match the expected answer and call sequence. The two
successful orders total 72 and 114. The missing price produces one
`unknown_key` result, and the zero-stock case stops after the stock
lookup. Suite replay, concurrent evaluation, and checkpoints use each
case's bound lookup data. Native export includes those tables in the
per-case tool episode and binds cached replies to its fingerprint.

#### Evaluate local cases concurrently

The Python API `evaluate_tool_workflow_async` accepts an `AsyncToolExecutor`.
`case_workers` caps concurrent cases and `tool_concurrency` caps calls to the
shared executor across all active cases. The defaults are one case and one
tool call. The optional `tool_timeout` covers admission to the executor and
execution. A failed or cancelled evaluation cancels the remaining case
coroutines and awaits their cleanup.

The report preserves the suite's case order and the original call order
inside each tool group. Executor results are checked against the declared
local tools. The ordinary verifier can read the asynchronous report.

```sh
python examples/evaluate_workflows_async.py
```

The example evaluates two delivery orders through a single-threaded executor
and verifies both outcomes and all eight calls.

Pass `on_checkpoint` to save a snapshot after each completed asynchronous
case. The snapshot can contain later cases while an earlier one is still
running. `resume` verifies all saved cases using the declared local tools
before starting the remaining cases. An interrupted case starts from its
beginning. The example writes checkpoints atomically and prints the same
verified report summary after resuming.

```sh
python examples/evaluate_workflows_async.py --checkpoint delivery.async.checkpoint.json
python examples/evaluate_workflows_async.py --checkpoint delivery.async.checkpoint.json --resume
```

#### Resume after an executor timeout or result mismatch

Use `collect_tool_workflow_async` to continue other cases when an executor
times out or returns a result that differs from its declared tool. The
result identifies each failed case and call and carries a checkpoint of
completed cases. Its `evaluation` is available once every case has
completed. Pass the checkpoint as `resume` to verify completed cases and
restart pending cases. Unexpected executor errors and cancellation
propagate after the active work is cleaned up.

```sh
python examples/collect_workflows_async.py
python examples/collect_workflows_async.py --keep-partial-cases
```

The example records one price mismatch and one stock timeout. Two cases
finish on the first pass. The recovered suite verifies all four cases
and preserves the expected missing-price result.

Pass `keep_partial_cases=True` to retain completed attempts inside a
failed case. Resume verifies every saved prefix before dispatching new
calls. Calls in a failed group resume together at the first unverified
attempt. In the second command, the central case retains its stock and
eligibility steps. Recovery needs six executor calls across the two
pending cases, compared with eight when both cases start from the beginning.

#### Inspect failed task requirements

`tool-workflow-diagnose` replays a saved evaluation and writes the exact
unmet requirements for each task. It reports a stop mismatch when execution
ends differently from the contract. On a matching stop, it reports mismatched
final text and missing, mistyped, or incorrect output values. A numeric
mismatch includes the absolute and relative tolerances used for grading.

For the ordered tool contract, the report gives the first divergence in
dispatched calls. It records the zero-based call position and, when a call was
dispatched, its one-based model turn and call ID. A budget cutoff can leave a
model request without a dispatched call. Replay verifies the source report
and every diagnosis.

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.quote-only.workflow.json
suite=examples/inventory.tool-workflow-suite.json
decisiongraph tool-workflow-diagnose "$episode" "$workflow" "$suite" quote-only.report.json quote-only.diagnostics.json
decisiongraph replay-tool-workflow-diagnostics "$episode" "$workflow" "$suite" \
  quote-only.report.json quote-only.diagnostics.json
```

All six quote-only cases first diverge by dispatching `price` where the suite
expects `stock`. Three cases also return different text.

#### Check intermediate tool arguments and results

An expected call can include an exact `arguments` object and a scalar
`value` for the successful result. Argument matching uses the complete JSON
object and preserves scalar types. A call that expects an `error` can
also check the attempted arguments. Boolean `true` and numeric `1` are
distinct tool values. Diagnostics describe the first differing argument
object or result alongside its call ID.

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.tool-workflow.json
suite=examples/inventory.tool-contracts.tool-workflow-suite.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$suite" strict-inventory.report.json
decisiongraph tool-workflow-suite-bind "$episode" "$workflow" "$suite" strict-inventory.native-suite.json
decisiongraph tool-workflow-evaluation-capture "$episode" "$workflow" "$suite" \
  strict-inventory.report.json strict-inventory.reply-cache.json
decisiongraph tool-evaluate strict-inventory.native-suite.json strict-inventory.reply-cache.json \
  strict-inventory.native-report.json
decisiongraph replay-tool-evaluation strict-inventory.native-suite.json strict-inventory.native-report.json \
  --fixtures strict-inventory.reply-cache.json
```

The two reports verify a successful four-call quote and an expected unknown
product error. The native suite keeps the intermediate tool contracts from
the workflow suite.

#### Verify typed outputs

A final step can declare `outputs` alongside its answer text. Output names
bind scalar literals, inputs, or previously successful tool results. A case's
`expected_outputs` checks the named values it supplies, including their types.
Boolean `true` and number `1` are distinct outcomes. When the case also
specifies `expected_final`, the answer must match as well.

Use `output_tolerances` to set a finite, nonnegative `abs_tol` or `rel_tol`
on specific numeric expectations. For example, `"output_tolerances":
{"total": {"abs_tol": 1e-15}}` allows the rounding difference between an
expected total of `0.3` and a computed total of `0.30000000000000004`.
Replay binds the declared tolerances and checks the original observed values
exactly.

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.availability.tool-workflow.json
suite=examples/inventory.availability.tool-workflow-suite.json
decisiongraph tool-workflow-run "$episode" "$workflow" examples/inventory.workflow-inputs.json availability.trace.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$suite" availability.report.json
decisiongraph replay-tool-workflow-evaluation "$episode" "$workflow" "$suite" availability.report.json
```

The availability workflow exposes the boolean stock decision separately from
the displayed answer. The starter order returns `available` as `true` and
`stock` as `12.0`. The six-case suite also checks unavailable and zero-quantity
orders and an unknown product. The verified trace and any completed checkpoint
include the observed structured values.

### Export an episode and reply fixture

An optional `input_message` is a list of literal parts and declared input
references. Binding the workflow renders those parts and appends the canonical
JSON object of bound inputs in the same user message. This gives different
input values distinct request identities even when their rendered text is
identical. The bound episode can be used with the existing fixture, replay,
and evaluation commands.

```sh
episode=examples/delivery.workflow-episode.json
workflow=examples/delivery.fee.tool-workflow.json
inputs=examples/delivery.fee-inputs.json
decisiongraph tool-workflow-run "$episode" "$workflow" "$inputs" fee.workflow.json
decisiongraph tool-workflow-bind "$episode" "$workflow" "$inputs" fee.episode.json
decisiongraph tool-workflow-capture "$episode" "$workflow" "$inputs" fee.workflow.json fee.fixture.json
decisiongraph tool-run fee.episode.json fee.trace.jsonl --fixture fee.fixture.json
decisiongraph replay-tools fee.episode.json fee.trace.jsonl
```

Capture reruns the bound workflow and checks the supplied trace. The exported
fixture contains one observed reply or error per attempt with its exact
request fingerprint. Standard episode replay regenerates the same tool
observations for the bound episode. In Python, use `capture_tool_workflow`
to obtain the `ToolFixture`, and use `bound.episode` for the corresponding
`ToolEpisode`. Their `to_dict()` documents can go into a native reply cache
and evaluation suite with independently supplied expected outcomes.

#### Capture an evaluated suite

`tool-workflow-evaluation-capture` verifies a complete workflow report and
writes the request-bound replies for all cases in a native reply cache.
`tool-workflow-suite-bind` exports the supported completion contracts and
ordered tool results. It preserves expected tool error codes
so the native evaluator scores the same task contract.

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.tool-workflow.json
suite=examples/inventory.tool-workflow-suite.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$suite" quotes.workflow-report.json
decisiongraph tool-workflow-suite-bind "$episode" "$workflow" "$suite" quotes.tool-suite.json
decisiongraph tool-workflow-evaluation-capture "$episode" "$workflow" "$suite" \
  quotes.workflow-report.json quotes.reply-cache.json
decisiongraph tool-evaluate quotes.tool-suite.json quotes.reply-cache.json quotes.native-report.json
decisiongraph replay-tool-evaluation quotes.tool-suite.json quotes.native-report.json \
  --fixtures quotes.reply-cache.json
```

To export typed outcome grading, use `answer_json` at every terminal step.
Each terminal resolves its output bindings into the final JSON reply and
records the same fields as workflow outputs. Export carries the suite's
expected fields, numeric tolerances, exact text when declared, and ordered
tool calls into the native suite. A subset of expected fields stays a subset
after export.

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.availability-json.tool-workflow.json
suite=examples/inventory.availability-json.tool-workflow-suite.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$suite" json-inventory.report.json
decisiongraph tool-workflow-suite-bind "$episode" "$workflow" "$suite" json-inventory.native-suite.json
decisiongraph tool-workflow-evaluation-capture "$episode" "$workflow" "$suite" \
  json-inventory.report.json json-inventory.reply-cache.json
decisiongraph tool-evaluate json-inventory.native-suite.json json-inventory.reply-cache.json \
  json-inventory.native-report.json
decisiongraph replay-tool-evaluation json-inventory.native-suite.json json-inventory.native-report.json \
  --fixtures json-inventory.reply-cache.json
```

The example verifies three tasks with a tolerated stock rounding difference
and a recorded unknown-product error. Captured tapes for budget-stop contracts
can replay as native episodes, and the workflow evaluator grades their stopping
conditions.

#### Combine verified recordings

`tool-reply-cache-capture` replays each episode and transcript before
exporting the request-bound replies. Repeat `--record` to capture recordings
from multiple episodes. Merge those caches with caches exported from a suite
to use one collection of recordings across evaluations.

```sh
decisiongraph tool-reply-cache-capture fee.reply-cache.json --record fee.episode.json fee.trace.jsonl
decisiongraph tool-reply-cache-merge combined.reply-cache.json \
  fee.reply-cache.json quotes.reply-cache.json strict-inventory.reply-cache.json
decisiongraph tool-evaluate strict-inventory.native-suite.json combined.reply-cache.json combined.native-report.json
decisiongraph replay-tool-evaluation strict-inventory.native-suite.json combined.native-report.json \
  --fixtures combined.reply-cache.json
```

Identical recordings of the same episode occupy one entry. Conflicting replies
for the same episode cause capture or merge to fail before writing the output.
Use `ToolReplyCache.capture` and `ToolReplyCache.merge` for the same operations
in Python. A transcript with a retrieved memory requires its original memory
context for replay and cannot be captured into this cache format.

#### Fit a decision graph to workflow observations

`tool-workflow-project-cases` verifies a workflow evaluation and writes its
cases in the JSONL format used by the graph trainer. A projection names the
graph features and targets and identifies the source of each scalar column.
Features can use case inputs, observed outputs, or measured counters. Targets
can also use the suite's expected outputs and replayed grading flags. The
four counters are `model_turns`, `model_errors`, `tool_calls`, and
`tool_errors`. Cases keep
their original order and IDs, including cases with a failing grade. The
export requires each selected field by default. A target with
`"on_missing": "omit"` uses a label only when that field is present.
Each projected case requires at least one target, and projected features
and labels use scalar values.

The delivery workflow uses one attempt to reply and an additional attempt
when it calls the fee tool. The graph starts with a zero estimate for the
additional work. Fit it using three recorded orders and check it against
two separate orders.

```sh
episode=examples/delivery.workflow-episode.json
workflow=examples/delivery.graph-fee.tool-workflow.json
train=examples/delivery.graph-fee.tool-workflow-suite.json
holdout=examples/delivery.graph-fee.holdout.tool-workflow-suite.json
projection=examples/delivery.attempts.workflow-case-projection.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$train" delivery.train-report.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$holdout" delivery.holdout-report.json
decisiongraph tool-workflow-project-cases "$episode" "$workflow" "$train" \
  delivery.train-report.json "$projection" delivery.train.jsonl
decisiongraph tool-workflow-project-cases "$episode" "$workflow" "$holdout" \
  delivery.holdout-report.json "$projection" delivery.holdout.jsonl
decisiongraph replay-tool-workflow-projected-cases "$episode" "$workflow" "$train" \
  delivery.train-report.json "$projection" delivery.train.jsonl
decisiongraph replay-tool-workflow-projected-cases "$episode" "$workflow" "$holdout" \
  delivery.holdout-report.json "$projection" delivery.holdout.jsonl
decisiongraph fit-literals examples/delivery.attempts.graph.json delivery.train.jsonl \
  examples/delivery.attempts.literal-fit.json delivery.fit.json \
  --holdout delivery.holdout.jsonl
decisiongraph replay-literal-fit examples/delivery.attempts.graph.json delivery.train.jsonl \
  examples/delivery.attempts.literal-fit.json delivery.fit.json \
  --holdout delivery.holdout.jsonl --graph-out delivery.fitted.graph.json
```

The fitted literal is 1. Held-out mean squared error falls from 0.5 to
zero. Keep both evaluation reports and the projection to verify the
JSONL later. Export and replay report digests for those sources and for
the normalized case contents.

#### Fit a workflow success model

Use the `grade` source for targets named `matched`, `outcome_matched`, or
`calls_matched`. The first combines the answer and tool-call contracts.
The delivery baseline below passes the answer contract on all five orders.
It incurs an extra tool call on the waived-fee order in each split and
fails that order's tool-call contract.

```sh
episode=examples/delivery.workflow-episode.json
workflow=examples/delivery.optional-fee.tool-workflow.json
train=examples/delivery.graph-fee.tool-workflow-suite.json
holdout=examples/delivery.graph-fee.holdout.tool-workflow-suite.json
projection=examples/delivery.success.workflow-case-projection.json
graph=examples/delivery.success.graph.json
settings=examples/delivery.success.literal-fit.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$train" delivery.success.train-report.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$holdout" delivery.success.holdout-report.json
decisiongraph tool-workflow-project-cases "$episode" "$workflow" "$train" \
  delivery.success.train-report.json "$projection" delivery.success.train.jsonl
decisiongraph tool-workflow-project-cases "$episode" "$workflow" "$holdout" \
  delivery.success.holdout-report.json "$projection" delivery.success.holdout.jsonl
decisiongraph fit-literals-stage "$graph" delivery.success.train.jsonl "$settings" \
  delivery.success.checkpoint.json --max-new-updates 2
decisiongraph fit-literals-stage "$graph" delivery.success.train.jsonl "$settings" \
  delivery.success.checkpoint.json --resume --max-new-updates 6
decisiongraph replay-literal-fit-stage "$graph" delivery.success.train.jsonl "$settings" \
  delivery.success.checkpoint.json --holdout delivery.success.holdout.jsonl \
  --report-out delivery.success.fit.json
decisiongraph replay-literal-fit "$graph" delivery.success.train.jsonl "$settings" \
  delivery.success.fit.json --holdout delivery.success.holdout.jsonl \
  --graph-out delivery.success.fitted.graph.json
```

The fitted graph gives the two holdout orders success probabilities above
and below 0.5, respectively. Use the `success_probability` output for
predictions. The binary loss report scores the `success_logit` output
against the recorded contract labels.

#### Fit resource use and task success together

A shared graph parameter can predict both the model attempt count and the
probability of meeting a task contract. The joint delivery fit gives the
attempt prediction three times the weight of the binary success loss.
The source report supplies both the resource measurement and the verified
grade for each order.

```sh
episode=examples/delivery.workflow-episode.json
workflow=examples/delivery.optional-fee.tool-workflow.json
train=examples/delivery.graph-fee.tool-workflow-suite.json
holdout=examples/delivery.graph-fee.holdout.tool-workflow-suite.json
projection=examples/delivery.joint.workflow-case-projection.json
graph=examples/delivery.joint.graph.json
settings=examples/delivery.joint.literal-fit.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$train" delivery.joint.train-report.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$holdout" delivery.joint.holdout-report.json
decisiongraph tool-workflow-project-cases "$episode" "$workflow" "$train" \
  delivery.joint.train-report.json "$projection" delivery.joint.train.jsonl
decisiongraph tool-workflow-project-cases "$episode" "$workflow" "$holdout" \
  delivery.joint.holdout-report.json "$projection" delivery.joint.holdout.jsonl
decisiongraph replay-tool-workflow-projected-cases "$episode" "$workflow" "$holdout" \
  delivery.joint.holdout-report.json "$projection" delivery.joint.holdout.jsonl
decisiongraph fit-literals "$graph" delivery.joint.train.jsonl "$settings" delivery.joint.fit.json \
  --holdout delivery.joint.holdout.jsonl
decisiongraph replay-literal-fit "$graph" delivery.joint.train.jsonl "$settings" delivery.joint.fit.json \
  --holdout delivery.joint.holdout.jsonl --graph-out delivery.joint.fitted.graph.json
```

On the two holdout orders, mean squared attempt error falls from 1 to
about 0.00411. Binary log loss falls from about 0.693 to 0.296. The
combined held-out loss falls from about 0.923 to 0.0772.

#### Fit sparse labels from inventory lookups

An unknown product produces an availability answer and a recorded lookup
error. Its response has no stock measurement. This projection keeps the
availability label and omits the missing stock target. Each cohort provides
two stock targets and three availability targets.

```sh
episode=examples/inventory.workflow-episode.json
workflow=examples/inventory.availability-json.tool-workflow.json
train=examples/inventory.availability-json.tool-workflow-suite.json
holdout=examples/inventory.availability-json.holdout.tool-workflow-suite.json
projection=examples/inventory.forecast.workflow-case-projection.json
graph=examples/inventory.forecast.graph.json
settings=examples/inventory.forecast.literal-fit.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$train" inventory.sparse.train-report.json
decisiongraph tool-workflow-evaluate "$episode" "$workflow" "$holdout" inventory.sparse.holdout-report.json
decisiongraph tool-workflow-project-cases "$episode" "$workflow" "$train" \
  inventory.sparse.train-report.json "$projection" inventory.sparse.train.jsonl
decisiongraph tool-workflow-project-cases "$episode" "$workflow" "$holdout" \
  inventory.sparse.holdout-report.json "$projection" inventory.sparse.holdout.jsonl
decisiongraph replay-tool-workflow-projected-cases "$episode" "$workflow" "$holdout" \
  inventory.sparse.holdout-report.json "$projection" inventory.sparse.holdout.jsonl
decisiongraph fit-literals "$graph" inventory.sparse.train.jsonl "$settings" inventory.sparse.fit.json \
  --holdout inventory.sparse.holdout.jsonl
decisiongraph replay-literal-fit "$graph" inventory.sparse.train.jsonl "$settings" inventory.sparse.fit.json \
  --holdout inventory.sparse.holdout.jsonl --graph-out inventory.sparse.fitted.graph.json
```

On the three holdout requests, stock mean squared error falls from 10 to
about 0.0001004. Availability log loss rises from 0.123 to 0.284. With the
declared three-to-one weights, combined loss falls from 7.531 to 0.071.

### Compare workflows on identical cases

Run `tool-workflow-compare` with the baseline and candidate programs, one
episode, and one task suite. Both versions receive the same inputs, tool
declarations, and budgets. The report pairs each outcome by case and records
improvements, regressions, and unchanged results for final outcomes, ordered
tool calls, and the combined task score. An unchanged case can pass or fail in
both runs. Resource deltas are candidate counts minus baseline counts.

```sh
episode=examples/inventory.workflow-episode.json
baseline=examples/inventory.quote-only.workflow.json
candidate=examples/inventory.tool-workflow.json
suite=examples/inventory.tool-workflow-suite.json
decisiongraph tool-workflow-compare "$episode" "$baseline" "$candidate" "$suite" comparison.json
decisiongraph replay-tool-workflow-comparison "$episode" "$baseline" "$candidate" "$suite" comparison.json
```

The candidate fixes three final outcomes and all six combined task scores.
It uses six additional tool calls and records one fewer tool error. The
report records each version's answer and stopping reason, call and error
counts, and trace fingerprint. Replay reruns the local tools for both
programs and checks the per-case observations and summary. Python callers
can use `compare_tool_workflows` and `verify_tool_workflow_comparison` from
`decisiongraph.tooling`.

### Select a workflow on training tasks

`tool-workflow-select` runs the baseline and the supplied candidates on a
training suite. It ranks complete task matches first, then completed episodes,
then fewer model errors, tool errors, model turns, and tool calls. Ties retain
the earlier program, with the baseline first. Training and holdout must have
distinct case IDs and typed inputs. Before running any tasks the command
reserves enough budget for training and two holdout evaluations.

```sh
episode=examples/delivery.workflow-episode.json
baseline=examples/delivery.sequential.tool-workflow.json
batch=examples/delivery.batch.tool-workflow.json
training=examples/delivery.selection-training.tool-workflow-suite.json
holdout=examples/delivery.selection-holdout.tool-workflow-suite.json
decisiongraph tool-workflow-select "$episode" "$baseline" "$training" "$holdout" delivery.selection.json \
  --candidate "$batch" --model-turn-budget 40 --tool-call-budget 32
decisiongraph replay-tool-workflow-selection "$episode" "$baseline" "$training" "$holdout" \
  delivery.selection.json --candidate "$batch" --model-turn-budget 40 \
  --tool-call-budget 32 --selected-out delivery.selected.workflow.json
```

The batched program wins on the two training quotes and retains both correct
holdout quotes. It saves one turn per case with the same dispatched tools.
Selection fixes the winner before holdout runs. The holdout report pairs the
baseline and winner observations, including regressions. Replay recomputes the
training choice and holdout measurements before exporting the selected program.

#### Plan resource bounds before selection

`tool-workflow-plan` takes one typed input and returns separate upper bounds for
model attempts and dispatched tools. It resolves conditions that depend on
inputs or literals. It explores all declared routes that depend on tool
observations without dispatching tools. The two path witnesses include the
visited controller steps and where each path stops. Model attempts include an
allowance for retries within the episode cap. If a group exceeds the remaining
call budget, its proposed model reply counts and the group dispatches zero calls.
Replay checks the saved plan against the same workflow, episode and inputs.

```sh
episode=examples/delivery.workflow-episode.json
workflow=examples/delivery.graph-fee.tool-workflow.json
printf '{"delivery":true,"price":35,"fee":0}\n' > waived-fee.inputs.json
decisiongraph tool-workflow-plan "$episode" "$workflow" waived-fee.inputs.json waived-fee.plan.json
decisiongraph replay-tool-workflow-plan "$episode" "$workflow" waived-fee.inputs.json waived-fee.plan.json

baseline=examples/delivery.sequential.tool-workflow.json
batch=examples/delivery.batch.tool-workflow.json
training=examples/delivery.selection-training.tool-workflow-suite.json
holdout=examples/delivery.selection-holdout.tool-workflow-suite.json
decisiongraph tool-workflow-select "$episode" "$baseline" "$training" "$holdout" delivery.planned.json \
  --candidate "$batch" --plan-resources --model-turn-budget 36 --tool-call-budget 32
decisiongraph replay-tool-workflow-selection "$episode" "$baseline" "$training" "$holdout" \
  delivery.planned.json --candidate "$batch" --plan-resources \
  --model-turn-budget 36 --tool-call-budget 32
```

The waived-fee case has one model turn and zero dispatched tools. The
selection example reserves 36 model turns and 32 calls. The episode-cap
reservation uses 40 model turns for that campaign. Path-based selection
reserves all training runs, the baseline holdout, and the maximum across
complete candidate holdout runs for each resource. This calculation uses
the holdout inputs and declared controller paths. Winner selection uses
training measurements.

Pass `--plan-resources` to selection, graph optimization, or batch optimization
and their corresponding replay commands. Staged selection and graph
optimization bind the same setting into their checkpoints. Resume and replay
verify prior work and may execute those controller paths again. Python callers
can use `plan_tool_workflow`, `verify_tool_workflow_plan`, and
`WorkflowSelectionLimits(plan_resources=True)` from `decisiongraph.tooling`.

#### Resume workflow selection between trials

`tool-workflow-select-stage` saves a checkpoint after each completed trial.
The checkpoint records the training winner before any heldout trial begins.
A continuation reruns the recorded trials to verify their results and runs up
to `--max-new-trials` additional trials. Work interrupted within a trial
resumes from its beginning. A complete checkpoint exports the ordinary
workflow selection report. The example compares its export with the report
from the preceding selection run.

```sh
episode=examples/delivery.workflow-episode.json
baseline=examples/delivery.sequential.tool-workflow.json
batch=examples/delivery.batch.tool-workflow.json
training=examples/delivery.selection-training.tool-workflow-suite.json
holdout=examples/delivery.selection-holdout.tool-workflow-suite.json
decisiongraph tool-workflow-select-stage "$episode" "$baseline" "$training" "$holdout" \
  delivery.selection.checkpoint.json --candidate "$batch" --model-turn-budget 40 \
  --tool-call-budget 32 --max-new-trials 2
decisiongraph tool-workflow-select-stage "$episode" "$baseline" "$training" "$holdout" \
  delivery.selection.checkpoint.json --candidate "$batch" --model-turn-budget 40 \
  --tool-call-budget 32 --resume --max-new-trials 2
decisiongraph replay-tool-workflow-selection-stage "$episode" "$baseline" "$training" "$holdout" \
  delivery.selection.checkpoint.json --candidate "$batch" --model-turn-budget 40 \
  --tool-call-budget 32 --report-out delivery.restored.selection.json
cmp delivery.selection.json delivery.restored.selection.json
```

#### Choose a workflow by cost and quality

`tool-workflow-optimize` uses a decision graph to score each case. The graph
emits numeric `utility` and can emit boolean `eligible`. A program is eligible
when every training case passes that gate. Selection maximizes exact mean
training utility, with the baseline first on a tie. Holdout measures the
baseline and the frozen winner and reports each program's eligibility there.

The graph can read boolean `matched`, `completed`, `outcome_matched`, and
`calls_matched`, and numeric `model_turns`, `model_errors`, `tool_calls`, and
`tool_errors`. Outcome matching uses the case's stop, final text, and typed
output requirements. Call matching uses the ordered dispatched tools and
expected error classes. The graph inputs are observations from the case run.

The graph can also read `tool_<name>_calls` and `tool_<name>_errors` for a
declared tool. These numeric inputs count dispatched calls and results with an
error, including zero when the tool was unused. The cost example checks the
typed stock value and chooses the cached lookup at a cost of 0.25 per call
against 2 for the primary lookup. Both workflows make one call. The example
uses outcome matching as its eligibility gate, and the report records the
change to the expected tool sequence.

```sh
python examples/compare_workflow_tool_costs.py
```

The delivery objective awards 2 for a correct outcome, charges 0.125 per model
turn and 0.0625 per dispatched call, and requires both outcome and call matches.
The baseline scores 1.125 and batching scores 1.25 on both sets of delivery
quotes. The report includes each graph trace, training evaluation digests, and
paired holdout observations. Replay verifies the graph, source inputs, trial
order, scores, and winner before writing the selected program.

```sh
graph=examples/delivery.workflow-utility.graph.json
episode=examples/delivery.workflow-episode.json
baseline=examples/delivery.sequential.tool-workflow.json
batch=examples/delivery.batch.tool-workflow.json
training=examples/delivery.selection-training.tool-workflow-suite.json
holdout=examples/delivery.selection-holdout.tool-workflow-suite.json
decisiongraph tool-workflow-optimize "$graph" "$episode" "$baseline" "$training" "$holdout" \
  delivery.optimization.json --candidate "$batch" --model-turn-budget 40 --tool-call-budget 32
decisiongraph replay-tool-workflow-optimization "$graph" "$episode" "$baseline" "$training" "$holdout" \
  delivery.optimization.json --candidate "$batch" --model-turn-budget 40 \
  --tool-call-budget 32 --selected-out delivery.optimized.workflow.json
```

The scored selection can also resume between completed trials. Each checkpoint
binds the objective graph, ordered programs, suites, budgets, and a digest of
each trial's evaluation and utility traces. The winner is saved before
holdout starts. Resume reruns recorded trials to verify their evidence and
restarts an interrupted trial at its beginning.

```sh
graph=examples/delivery.workflow-utility.graph.json
episode=examples/delivery.workflow-episode.json
baseline=examples/delivery.sequential.tool-workflow.json
batch=examples/delivery.batch.tool-workflow.json
training=examples/delivery.selection-training.tool-workflow-suite.json
holdout=examples/delivery.selection-holdout.tool-workflow-suite.json
decisiongraph tool-workflow-optimize-stage "$graph" "$episode" "$baseline" "$training" "$holdout" \
  delivery.optimization.checkpoint.json --candidate "$batch" --model-turn-budget 40 \
  --tool-call-budget 32 --max-new-trials 2
decisiongraph tool-workflow-optimize-stage "$graph" "$episode" "$baseline" "$training" "$holdout" \
  delivery.optimization.checkpoint.json --candidate "$batch" --model-turn-budget 40 \
  --tool-call-budget 32 --resume --max-new-trials 2
decisiongraph replay-tool-workflow-optimization-stage "$graph" "$episode" "$baseline" "$training" "$holdout" \
  delivery.optimization.checkpoint.json --candidate "$batch" --model-turn-budget 40 \
  --tool-call-budget 32 --report-out delivery.restored.optimization.json
cmp delivery.optimization.json delivery.restored.optimization.json
```

#### Propose and validate call batches

`tool-workflow-batch-optimize` proposes adjacent calls that can share a
request. The second call has one incoming edge and reads no result from the
first. Both calls share the same error continuation and have no result
branches. Each proposal keeps the original call IDs and arguments and puts
the earlier call first in the group.

Training selects the greatest turn saving among proposals that preserve the
observed stop, final text, typed outputs, model errors, and dispatched
arguments and results. The frozen candidate must also preserve those
observations and save turns on holdout. Replay exports the baseline when the
candidate fails this holdout check.

```sh
episode=examples/delivery.workflow-episode.json
baseline=examples/delivery.sequential.tool-workflow.json
training=examples/delivery.selection-training.tool-workflow-suite.json
holdout=examples/delivery.selection-holdout.tool-workflow-suite.json
risk=examples/delivery.batching-risk.tool-workflow-suite.json
decisiongraph tool-workflow-batch-optimize "$episode" "$baseline" "$training" "$holdout" \
  delivery.batch-optimization.json --model-turn-budget 40 --tool-call-budget 32
decisiongraph replay-tool-workflow-batch-optimization "$episode" "$baseline" "$training" "$holdout" \
  delivery.batch-optimization.json --model-turn-budget 40 --tool-call-budget 32 \
  --selected-out delivery.grouped.workflow.json
decisiongraph tool-workflow-batch-optimize "$episode" "$baseline" "$training" "$risk" \
  delivery.batch-risk.json --model-turn-budget 40 --tool-call-budget 32
```

The grouped workflow saves one turn per case on the ordinary training and
holdout orders, with the same four tool calls. In the second holdout suite,
an unknown product ends the sequential quote after the price call. The
grouped workflow also dispatches the fee call, so the report rejects that
proposal even though its final answer is unchanged.

Use `--max-group-size` to consider longer independent chains. The search
tries the longest group at each starting call first. A later call can read
inputs and results from earlier steps outside the proposed group. It can
join the group only when it reads no result from any call already in it.
Replay uses the same maximum size and candidate limit.

```sh
episode=examples/inventory.workflow-episode.json
baseline=examples/inventory.product-comparison.tool-workflow.json
training=examples/inventory.product-comparison-training.tool-workflow-suite.json
holdout=examples/inventory.product-comparison-holdout.tool-workflow-suite.json
decisiongraph tool-workflow-batch-optimize "$episode" "$baseline" "$training" "$holdout" \
  inventory.batch-optimization.json --max-group-size 4 --max-candidates 3 \
  --model-turn-budget 60 --tool-call-budget 48
decisiongraph replay-tool-workflow-batch-optimization "$episode" "$baseline" "$training" "$holdout" \
  inventory.batch-optimization.json --max-group-size 4 --max-candidates 3 \
  --model-turn-budget 60 --tool-call-budget 48 --selected-out inventory.grouped.workflow.json
```

The inventory example groups four stock and price lookups into one request.
Each case keeps all four typed outputs and takes two model turns, compared
with five for the sequential program.

### Bind a decision graph as a tool

A `graph` tool declares an `decisiongraph.graph.v2` document, a selected `output`, and a
model-visible `description`. The model receives the description and the graph's
typed parameter names. DecisionGraph evaluates the graph locally and returns the selected
number, boolean, or string. Graph tools accept up to 128 nodes and 64 KiB of
graph JSON. Invalid arguments, evaluation errors, and oversized result strings
produce typed tool failures that count against the episode's budget.

```sh
decisiongraph tool-run examples/quote.graph-tool.episode.json quote.trace.json \
  --fixture examples/quote.graph-tool.fixture.json
decisiongraph replay-tools examples/quote.graph-tool.episode.json quote.trace.json
```

The quote graph computes a total of 39 for four units, a membership discount,
and local delivery. The trace binds the original graph declaration. Learning
from the quote binds the selected graph output, and recall rechecks the result
against that binding before inserting a historical example.

`tool-bind-graph` can attach a standalone or compiled graph to another episode.

```sh
decisiongraph compile-modules examples/shared.modules.json score.graph.json
decisiongraph tool-bind-graph examples/quote.graph-tool.episode.json score.graph.json with-score.episode.json \
  --name score --graph-output score --description 'Compute the score for x and y.'
```

The new episode includes the quote tool and the compiled score tool. Fixture
request hashes for that episode bind the updated tool definitions.

### Await model replies and tool calls

Use `run_tool_episode_async` with an `AsyncModelTransport` when model replies
are awaitable. For recorded replies, `ToolFixture.async_transport()` opens an
independent cursor. An optional `AsyncToolExecutor` can dispatch validated local
calls. Its result must match the declared operation so the transcript remains
verifiable by `replay-tools`.

The executor can overlap independent calls from one assistant reply up to
`tool_parallelism`. The remaining tool error allowance also bounds each group,
so reaching the failure limit never dispatches a subsequent call. Results and
request hashes follow the assistant's original order. Cancellation drains
in-flight executor calls before the episode returns control to the caller.

Set `tool_timeout` to a positive number of seconds when supplying an async
executor. The limit applies to each dispatched call in asynchronous episodes,
workflow runs, and the staged fixture and workflow iterators. A deadline
raises `AsyncToolTimeoutError` with the affected call
ID and cancels the other pending members of that batch. The most recent
completed checkpoint can resume the interrupted attempt. Executors should
yield while waiting so cancellation can reach them. A result returned after
its deadline is rejected.

`iter_tool_fixture_async` accepts the same `ToolFixtureProgress` documents as
`iter_tool_fixture`. It verifies saved attempts with local replay and uses the
async executor only for new attempts. The following example saves the first
catalog turn and verifies the resumed result.

```python
import asyncio
import json
from contextlib import aclosing
from pathlib import Path

from decisiongraph.tooling import (
    ToolEpisode,
    ToolFixture,
    ToolFixtureProgress,
    iter_tool_fixture_async,
    verify_tool_episode,
)


async def catalog():
    episode = ToolEpisode.from_dict(
        json.loads(Path("examples/catalog.tool-episode.json").read_text(encoding="utf-8"))
    )
    fixture = ToolFixture.from_dict(
        json.loads(Path("examples/catalog.tool-fixture.json").read_text(encoding="utf-8"))
    )
    async with aclosing(iter_tool_fixture_async(episode, fixture)) as stages:
        first = await anext(stages)
    checkpoint = ToolFixtureProgress.from_dict(json.loads(json.dumps(first.to_dict())))
    async for stage in iter_tool_fixture_async(episode, fixture, resume=checkpoint):
        if stage.complete:
            verify_tool_episode(episode, stage.transcript())
            return stage.transcript().summary()


print(asyncio.run(catalog()))
```

### Search offline tool branches

```sh
decisiongraph tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-search-fixtures.json examples/catalog.tool-search.json search.json
decisiongraph replay-tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-search-fixtures.json examples/catalog.tool-search.json search.json
```

Every branch owns its message history. The runner expands bounded fixture
replies and executes only the episode's local, side-effect-free tools. The score
adds declared edge scores and successful numeric results from configured reward
tools. Beam selection ranks by descending score and then lexical path. Reports
record candidate evaluations, prune decisions, and the chosen completed
transcript. Replay checks the entire report against the original inputs.

Use `decisiongraph.tool-search.v3` with `strategy: "branch_and_bound"` to prioritize
captured branches by their remaining score upper bounds. This mode accepts
integer candidate increments from −1,000,000,000 to 1,000,000,000. Reward
tools, when configured, must be lookup tools with integer entries in the
same range. Other local tools can still run without contributing reward.
The search computes each edge ceiling from the declared increment and
maximum possible positive lookup rewards, then propagates ceilings along
the fixture tree. This calculation invokes no tools. The search prunes a
branch only when its ceiling is strictly below the best completed score.
Equal scores use the full lexical path as the tie breaker.

```sh
decisiongraph tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-bounded-search-fixtures.json examples/catalog.tool-bounded-search.json bounded.json
decisiongraph replay-tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-bounded-search-fixtures.json examples/catalog.tool-bounded-search.json bounded.json
decisiongraph tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-bounded-search-fixtures.json examples/catalog.tool-bounded-cost.json limited.json
```

The bounded catalog example finds the quote for 72 with a certified score of
12. The one-call example returns the fallback with score 3 and an upper
bound of 12. The report identifies discarded and unresolved paths. Its
certificate reports `optimal` for a proven winner, `infeasible` if no
completion is possible, `bounded` if a finite upper bound remains, or
`unproved` if a reachable unresolved path has no verified bound. A zero
score gap can still leave a lexical tie unresolved. The objective covers
the supplied fixture tree and per-episode limits. The global expansion and
call budgets limit how much of that objective the search can verify. Replay
rebuilds the score bounds and the certificate from the original inputs.

### Learn from verified episodes

After recording the six-kit quote above, use a scratch SQLite file to teach
the episode and run a separate eight-kit request.

```sh
decisiongraph memory-learn catalog.memory.sqlite3 examples/catalog.tool-episode.json \
  catalog.trace.json examples/catalog.tool-feedback.json
decisiongraph memory-search catalog.memory.sqlite3 examples/catalog.heldout.tool-episode.json
decisiongraph tool-run examples/catalog.heldout.tool-episode.json heldout.trace.json \
  --memory catalog.memory.sqlite3 --fixture examples/catalog.heldout.tool-fixture.json
decisiongraph replay-tools examples/catalog.heldout.tool-episode.json heldout.trace.json \
  --memory catalog.memory.sqlite3
```

The held-out fixture verifies three requests containing the retrieved example
and returns `The total is 96.` after two local tool calls. It uses 8 as the
quantity and looks up the current price. The historical example is the
six-kit quote for 72.

A feedback file uses `decisiongraph.tool-feedback.v2`, a stable `id`, a finite `reward`
between -1 and 1, and an optional `expected_final` string. Positive feedback
with a reference answer requires an exact text match. `memory-learn` replays
the transcript before updating SQLite. It accepts completed episodes and stores
their original user text, final answer, successful tool calls and results, and
source hashes. Each demonstration can carry up to 64 ratings. Repeating the
same label is idempotent. Changing that label's content produces an error.
The store accepts up to 512 demonstrations of at most 64 KiB each.

To learn from an evaluated training suite, use `memory-learn-evaluation` with
its original cases, reply cache, and report. The command verifies every
case, then saves the matched demonstrations with reward `1` in one SQLite
transaction. Each rating is keyed to the case fingerprint. Repeating an
evaluation with the same cases preserves the original ratings, including
when a larger cache supplies the same replies.

```sh
decisiongraph memory-learn-evaluation inventory.memory.sqlite3 json-inventory.native-suite.json \
  json-inventory.reply-cache.json json-inventory.native-report.json
decisiongraph memory-search inventory.memory.sqlite3 examples/inventory.workflow-episode.json
decisiongraph memory-learn-evaluation inventory.memory.sqlite3 json-inventory.native-suite.json \
  json-inventory.reply-cache.json json-inventory.native-report.json
```

These commands use the three JSON inventory cases exported earlier. The
first import saves three ratings. The same report then yields zero added
ratings. In Python, `decisiongraph.tooling.memory_evaluation.learn_tool_evaluation`
returns a receipt with the evaluation, case, and demonstration fingerprints.

For a staged prompt search, learn from the selected prompt at the training
boundary. `memory-learn-prompt-training` replays the training trials, checks
the frozen prompt choice, then records the selected prompt's matched training
episodes. Provide the original `--graph` for an objective-based checkpoint.

```sh
settings=examples/catalog.prompt-search.json
train=examples/catalog.training.tool-suite.json
holdout=examples/catalog.holdout.tool-suite.json
replies=examples/catalog.tool-reply-cache.json
decisiongraph prompt-search-stage "$settings" "$train" "$holdout" "$replies" memory.training.json \
  --max-new-cases 6
decisiongraph memory-learn-prompt-training prompt.memory.sqlite3 "$settings" "$train" "$holdout" \
  "$replies" memory.training.json
decisiongraph memory-search prompt.memory.sqlite3 examples/catalog.heldout.tool-episode.json
```

The catalog checkpoint freezes `use-catalog` after six training cases. The
import adds the two matched cases observed under that instruction. Its
receipt binds the selected training evaluation. The holdout suite is used
to verify the checkpoint's input identity.

Retrieval skips the target episode, examples with nonpositive mean reward,
and examples whose tool names and operations are unavailable. It compares
normalized user terms by Jaccard overlap and ranks by overlap multiplied by
`(1 + mean_reward) / 2`. Ties use overlap, reward, then the example digest.
`--memory-top-k` defaults to 3 examples with a maximum of 16.
`--memory-bytes` defaults to 4,096 UTF-8 bytes with a maximum of 16,384.
Every model request includes the chosen examples as user-context data when
any fit. These examples include the saved message text and tool values.

The trace carries the selected examples, ratings, limits, and store snapshot
hash. `replay-tools` reconstructs the model requests from that evidence even
after the memory database changes. Supplying `--memory` during replay also
checks whether the original selection can be reproduced from that database.

For offline embedding retrieval, pass a fixed table to `memory-search` or
`tool-run --fixture`. The table uses `decisiongraph.tool-memory-embeddings.v1` with an
encoder `model` identifier, 1 to 128 `dimensions`, and up to 1,024 `vectors`.
Each row has `input_sha256` and a nonzero `vector` of signed integers from
−32,767 through 32,767. Generate each key with
`decisiongraph.tooling.memory_input_fingerprint` on the ordered user messages, or hash
their compact ASCII JSON array. Use the same encoder and quantization for
history and queries. The command loads vectors from the table without invoking
an encoder.

```sh
decisiongraph tool-run examples/catalog.heldout.tool-episode.json semantic.trace.json \
  --memory catalog.memory.sqlite3 --memory-embeddings examples/catalog.memory-embeddings.json \
  --fixture examples/catalog.heldout.tool-fixture.json
decisiongraph replay-tools examples/catalog.heldout.tool-episode.json semantic.trace.json \
  --memory catalog.memory.sqlite3 --memory-embeddings examples/catalog.memory-embeddings.json
```

Semantic retrieval ranks eligible examples by positive cosine similarity.
It records the square of the cosine as an exact fraction, breaks ties by
mean reward and example digest, and selects at most one example per distinct
user-message array. The query must have a vector. Historic examples without
vectors are skipped. The trace includes the encoder and table identity,
query vector, and selected vectors. Replay without a database checks the saved
ranking and conversation. Replay with the database and original table also
checks selection against all eligible history. The included catalog table is
a fixed fixture with two supplied vectors.

### Evaluate and search prompts offline

Use cached model replies to measure a suite and compare alternate instructions.
The catalog example trains on quantities 4 and 12 and reserves quantities 8
and 3 for evaluation of the frozen baseline and winning instruction.

```sh
decisiongraph tool-evaluate examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json baseline.report.json
decisiongraph replay-tool-evaluation examples/catalog.training.tool-suite.json baseline.report.json \
  --fixtures examples/catalog.tool-reply-cache.json
decisiongraph prompt-search examples/catalog.prompt-search.json examples/catalog.training.tool-suite.json \
  examples/catalog.holdout.tool-suite.json examples/catalog.tool-reply-cache.json search.report.json \
  --workers 2 --max-in-flight 4
decisiongraph replay-prompt-search examples/catalog.prompt-search.json examples/catalog.training.tool-suite.json \
  examples/catalog.holdout.tool-suite.json search.report.json --fixtures examples/catalog.tool-reply-cache.json
```

The baseline completes both cases in each split but matches neither answer.
The selected instruction, `use-catalog`, matches both cases in each split.
The held-out answers are 120 and 33, each produced by a lookup, a multiplication,
and a final reply. These results measure the recorded responses for each instruction.

`tool-evaluate` and `prompt-search` accept `--workers` from 1 to 16. The
default runs inline with one worker. `--max-in-flight` bounds outstanding
cases, including completed results waiting for earlier cases. It defaults to
the worker count and can be raised to 64. Each worker replays its own cached
conversation using local tools. Prompt candidates share a training queue,
and holdout work starts after training chooses a winner. Workers are an
execution setting. Reports preserve input order and match serial report
bytes. The CLI replaces the destination only after the evaluation succeeds.

#### Resume a prompt search

`prompt-search-stage` saves the ordered case prefix after each completed
prompt trial and at the requested case limit. The checkpoint freezes the
training winner before the first holdout case is evaluated. When the baseline
wins, the search evaluates only that prompt on holdout. To resume, provide
the original settings, both suites and the reply cache.

```sh
settings=examples/catalog.prompt-search.json
train=examples/catalog.training.tool-suite.json
holdout=examples/catalog.holdout.tool-suite.json
replies=examples/catalog.tool-reply-cache.json
decisiongraph prompt-search-stage "$settings" "$train" "$holdout" "$replies" search.checkpoint.json \
  --max-new-cases 6
decisiongraph prompt-search-stage "$settings" "$train" "$holdout" "$replies" search.checkpoint.json \
  --resume --max-new-cases 4 --workers 2
decisiongraph replay-prompt-search-stage "$settings" "$train" "$holdout" "$replies" search.checkpoint.json \
  --report resumed.search.json
cmp search.report.json resumed.search.json
```

Resume replays the saved cases against their exact tapes and checks the
training choice. It continues the schedule from the next unsaved case.
A process interruption can discard the unfinished portion of the current
trial. Once the search is complete, `replay-prompt-search-stage --report`
writes the same report as a single `prompt-search` invocation.

An `decisiongraph.tool-suite.v2` document contains 1 to 32 cases with unique episode IDs.
Each case provides a tool episode and its expected final string. A match
requires completion and exact text equality. Use `expected_tools` to also
require an exact sequence of successful tool calls. Use `expected_calls` to
declare ordered tool names with optional error codes, such as
`{"tool":"price","error":"unknown_key"}`. A call entry without an error code
expects a successful result. An empty list requires a conversation without
dispatched tools. The report records model attempts,
model errors, dispatched tools, tool errors, and each stopping reason. Every
case contributes to the accuracy denominator, including exhausted budgets.

The `decisiongraph.tool-reply-cache.v2` file maps effective episode hashes to fixture
tapes. All attempts in each tape carry the expected request hash. The tape
includes recorded errors and keeps failed attempts in order when requests repeat.
The evaluator requires a complete matching tape for every measured episode.
A tape can be empty for an episode whose initial request exceeds its size limit.
Replay reconstructs requests and reruns local tools. Adding `--fixtures` also
compares recorded model replies with the bound cache.

Save a suite in stages when the full evaluation will span several runs. Each
stage replays the saved case prefix against the original reply cache before
running up to `--max-new-cases` further cases. The default is one new case.
Changing the suite, reply cache, saved transcript, or score causes replay to
fail. A successful stage atomically replaces the checkpoint.

```sh
decisiongraph tool-evaluate-stage examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json evaluation.checkpoint.json
decisiongraph tool-evaluate-stage examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json evaluation.checkpoint.json --resume
decisiongraph replay-tool-evaluation-stage examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json evaluation.checkpoint.json --report baseline.report.json
```

Replay works on a partial checkpoint. Exporting a report requires all cases
and produces the same report as `tool-evaluate`.

Search settings list up to eight candidate instructions. Each replaces the
leading instruction or adds a system instruction within the episode's message
limit. Training and held-out suites must have distinct episode IDs and normalized
user inputs. Candidates rank by matches, then completions, then fewer model
errors, tool errors, model turns, and tool calls in that order. Ties keep the
earlier trial, with the baseline first. Search reserves the training caps and
room for two held-out evaluations before running. It evaluates only the baseline
and winner on holdout, or one prompt when the baseline wins. Reports show the
reserved budgets and actual logical model turns and tool calls.

### Optimize prompts with a decision graph

`prompt-optimize` ranks cached training trials by a decision graph's mean
`utility`. The graph may read `matched` and `completed` as booleans, and
`model_turns`, `model_errors`, `tool_calls`, and `tool_errors` as numbers.
When it outputs `eligible`, every training case must be eligible for the
prompt to qualify. Exact ties keep the baseline or the earlier candidate.
After selection, the evaluator scores only the frozen baseline and selected
prompt on held-out cases.

```sh
decisiongraph prompt-optimize examples/catalog.prompt-utility.graph.json \
  examples/catalog.prompt-search.json examples/catalog.training.tool-suite.json \
  examples/catalog.holdout.tool-suite.json examples/catalog.tool-reply-cache.json objective.report.json
decisiongraph replay-prompt-optimization examples/catalog.prompt-utility.graph.json \
  examples/catalog.prompt-search.json examples/catalog.training.tool-suite.json \
  examples/catalog.holdout.tool-suite.json examples/catalog.tool-reply-cache.json objective.report.json
```

The example rewards each exact match with 1 and charges 0.75 per tool call.
`use-catalog` matches both training cases and uses two calls per case, for
mean utility −0.5. The baseline has mean utility 0 and is selected under
this objective. The report contains conversations, case-level graph traces,
and eligibility decisions. Replay uses the original graph, suites, settings,
and reply cache to recompute the complete report.

For a staged run, give `prompt-optimize-stage` the same graph and source
files. The checkpoint binds the objective and saves the winner chosen by
exact training utility. Here only two holdout cases run because the graph
selects the baseline. Resume with the original graph and reply cache, then
export the case traces and utility decisions from the verified checkpoint.

```sh
graph=examples/catalog.prompt-utility.graph.json
settings=examples/catalog.prompt-search.json
train=examples/catalog.training.tool-suite.json
holdout=examples/catalog.holdout.tool-suite.json
replies=examples/catalog.tool-reply-cache.json
decisiongraph prompt-optimize-stage "$graph" "$settings" "$train" "$holdout" "$replies" objective.checkpoint.json \
  --max-new-cases 6
decisiongraph prompt-optimize-stage "$graph" "$settings" "$train" "$holdout" "$replies" objective.checkpoint.json \
  --resume --max-new-cases 2
decisiongraph replay-prompt-optimization-stage "$graph" "$settings" "$train" "$holdout" "$replies" \
  objective.checkpoint.json --report resumed.objective.json
cmp objective.report.json resumed.objective.json
```

### Review the selected prompt on holdout

Review a verified report to see which individual tasks improved or regressed.
The review records each expected and observed answer, the first unmet tool
contract, resource counts, and trace identities. It keeps the training choice
fixed when results vary across held-out cases.

```sh
settings=examples/catalog.prompt-search.json
train=examples/catalog.training.tool-suite.json
holdout=examples/catalog.holdout.tool-suite.json
replies=examples/catalog.tool-reply-cache.json
decisiongraph prompt-review-holdout "$settings" "$train" "$holdout" "$replies" \
  search.report.json holdout.review.json
decisiongraph replay-prompt-holdout-review "$settings" "$train" "$holdout" "$replies" \
  search.report.json holdout.review.json
decisiongraph prompt-review-holdout "$settings" "$train" "$holdout" "$replies" \
  objective.report.json objective.review.json --graph examples/catalog.prompt-utility.graph.json
```

The catalog search improves both held-out tasks and adds four model turns
and four tool calls. In the graph-scored run the baseline wins, so the review
shows its two observations and zero paired cases. For a review of any
graph-scored report, provide the original `--graph` to both commands to
reproduce case-level utility and eligibility.

### Grade final JSON answers

A native tool case can use `expected_json` with or in place of `expected_final`.
The assistant returns a JSON object with the declared keys and scalar types.
Numbers are compared as finite floating-point values. An
`output_tolerances` entry can give a numeric field a finite, nonnegative
absolute or relative tolerance. Field order and JSON whitespace have no
effect on JSON scoring. Set `allow_extra_json_fields` to `true` to check only
the declared fields. The case can also require ordered tool calls.

```sh
python examples/record_json_quote_prompts.py quote-demo
settings=quote-demo/settings.json
train=quote-demo/training.json
holdout=quote-demo/holdout.json
replies=quote-demo/replies.json
decisiongraph prompt-search "$settings" "$train" "$holdout" "$replies" quote-demo/search.json
decisiongraph prompt-review-holdout "$settings" "$train" "$holdout" "$replies" \
  quote-demo/search.json quote-demo/review.json
decisiongraph replay-prompt-holdout-review "$settings" "$train" "$holdout" "$replies" \
  quote-demo/search.json quote-demo/review.json
```

The training quote accepts the recorded total `0.30000000000000004` for
expected `0.3` under the declared absolute tolerance of `1e-15`. The selected
prompt's held-out answer uses a numeric `1` for `eligible` and the review
diagnoses a field type mismatch. Both held-out tool calls return the same
observed total. Replay checks the recorded text and its score.

### Add recorded holdout replies to a saved search

When training and holdout replies are recorded separately, search the
training cases first. Merge the reply caches and use
`prompt-search-extend-cache` to bind the saved progress to the larger cache.
The command verifies every old reply tape and the checkpoint before writing
the new checkpoint. Provide the original `--graph` for graph-scored progress.

```sh
python examples/record_json_quote_prompts.py quote-train --split training
python examples/record_json_quote_prompts.py quote-holdout --split holdout
settings=quote-train/settings.json
train=quote-train/training.json
holdout=quote-train/holdout.json
decisiongraph prompt-search-stage "$settings" "$train" "$holdout" quote-train/replies.json \
  quote.training.json --max-new-cases 2
decisiongraph tool-reply-cache-merge quote.expanded-cache.json \
  quote-train/replies.json quote-holdout/replies.json
decisiongraph prompt-search-extend-cache "$settings" "$train" "$holdout" quote-train/replies.json \
  quote.expanded-cache.json quote.training.json quote.extended.json
decisiongraph prompt-search-stage "$settings" "$train" "$holdout" quote.expanded-cache.json \
  quote.extended.json --resume --max-new-cases 2
decisiongraph replay-prompt-search-stage "$settings" "$train" "$holdout" quote.expanded-cache.json \
  quote.extended.json --report quote.expanded-report.json
cmp quote-demo/search.json quote.expanded-report.json
```

### Propose and verify prompt repairs offline

Use `prompt-propose` when the baseline has verified failures and candidate
instructions have yet to be written. The command replays the baseline
against its original reply cache, then derives fixed guidance for tool
errors, incorrect tool sequences, or completed answers that fail the case
check. Exhausted budgets and other stops without a tool error are recorded
without producing a repair. Each proposal identifies the cases that
triggered it, and the source evidence binds their trace hashes. The shared
baseline instruction stays verbatim at the start of every candidate.

```sh
decisiongraph tool-evaluate examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json history.json
decisiongraph prompt-propose examples/catalog.prompt-repair.json examples/catalog.training.tool-suite.json \
  history.json examples/catalog.tool-reply-cache.json proposals.json
decisiongraph prompt-repair examples/catalog.prompt-repair.json examples/catalog.training.tool-suite.json \
  history.json examples/catalog.tool-reply-cache.json examples/catalog.holdout.tool-suite.json \
  examples/catalog.prompt-repair-replies.json repair.json
decisiongraph replay-prompt-repair examples/catalog.prompt-repair.json examples/catalog.training.tool-suite.json \
  history.json examples/catalog.tool-reply-cache.json examples/catalog.holdout.tool-suite.json \
  examples/catalog.prompt-repair-replies.json repair.json
```

The repair run derives proposals again and tests them with a separate reply
cache. That cache must preserve every original baseline training tape.
A repair is eligible if it fixes at least one training failure and preserves
every baseline training match. The selected prompt and baseline are then
evaluated on disjoint holdout cases. When the source has no actionable
failures, the report records an empty proposal set and skips evaluation.
The declared budgets cover candidate comparison and holdout evaluation.
The source baseline is replayed separately to verify the repair evidence.
The catalog replies are fixtures captured for this workflow. They demonstrate
the repair and replay protocol with prerecorded responses.

For a typed call contract, a first argument mismatch produces argument
guidance and includes the call evidence in the proposal. A wrong successful
value with exact arguments is recorded as a tool result that needs attention
in the declared tool or task contract. When the case supplies a value
requirement alone, repair can propose guidance on lookup inputs.

```sh
python examples/repair_workflow_tool_arguments.py
```

The replay corrects a quantity argument from one to six on the training
quote. The held-out unknown product retains its expected lookup error and
final answer. Both runs execute the declared local lookup and arithmetic
tools.

### Use a Chat Completions server

For a caller-selected server that supports text messages and function tools,
set the episode's `model` to a model served at the selected base URL.

```sh
decisiongraph tool-run episode.json conversation.trace.json --base-url "$DecisionGraph_MODEL_BASE_URL" \
  --api-key-env DecisionGraph_MODEL_API_KEY
```

The transport appends `/chat/completions` to the explicit base URL and
requests a single non-streaming choice. It accepts HTTPS or plain HTTP on a
literal loopback IP address. `--api-key-env` reads only the named environment
variable and may be omitted for an unauthenticated server. Redirect responses
end the current attempt. The client leaves authorization headers and failure
bodies out of the transcript. The HTTP socket timeout defaults to 20 seconds. Each
request and response has a 512 KiB limit. The transport serializes text
messages, modern function calls, and associated tool results. [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat)
