# Decision graphs and local experiments

Run the examples from the repository root. [Start here](../README.md)

## Verify and score in one pass

```sh
decisiongraph run examples/admission.graph.json examples/admission.cases.jsonl admission.trace.jsonl
decisiongraph score admission.trace.jsonl --verify-graph examples/admission.graph.json
```

The scorer replays each record, including unlabeled cases, before comparing
expected values. The report includes `verified_graph_sha256` alongside the
usual scores. If replay fails, the command exits 1 and prints the trace path
and line number to stderr without emitting partial scores. Numeric tolerances
apply only to labels. Replay checks the recorded outputs and node values
exactly. It cannot establish whether the original case inputs or labels
were edited together with the trace.

### Compare two trace files

Use `compare-traces` to compare recorded cases, outputs and step sequences
between two trace files without replaying a graph. Cases match by ID; the
report lists added and removed case IDs, changed cases with changed, added
or removed output names, and whether steps differ. `--details` adds the
differing output values and step counts.

```sh
decisiongraph compare-traces baseline.trace.jsonl candidate.trace.jsonl --details
```

### Summarize trace files

Use `summarize-traces` to report case and labeled-case counts, graph
fingerprints, total/minimum/maximum step counts, and per-output value kinds.
Numeric outputs include their minimum, maximum and mean; label outputs include
their distinct value count. No graph is loaded or re-evaluated.

```sh
decisiongraph summarize-traces admission.trace.jsonl
```

## Graph and record formats

A graph object uses the `decisiongraph.graph.v2` schema. It contains a `nodes` array and an `outputs` map from result names to node IDs. References can point forward or backward in the array as long as the graph has no cycles. The compiler checks arity and scalar types before any cases are evaluated.

| Node or operation | Inputs | Result |
| --- | --- | --- |
| `input` | A case field named by `name`, with `type` of `number`, `boolean`, or `label` | That typed value |
| `literal` | A scalar `value` | That typed constant |
| `add`, `subtract`, `multiply`, `divide` | Two numbers | A number |
| `exp`, `sigmoid`, `softplus`, `tanh` | One number | A number |
| `log` | One positive number | A number |
| `sqrt` | One nonnegative number | A number |
| `less_than`, `at_least` | Two numbers | A boolean |
| `equals` | Two values with the same type | A boolean |
| `both`, `either` | Two booleans | A boolean |
| `negate` | One boolean | A boolean |
| `select` | A boolean followed by two values with the same type | The first value if true, otherwise the second |

The operations above reference their arguments using an `args` array of node IDs.
The evaluator records all nodes in dependency order, including both branches of
a selection. Repeated numeric operations with structurally identical ordered
arguments reuse their first computed value. Each occurrence contributes its own
node ID and value to the trace. Distinct literal IDs retain independent
sensitivities. Numbers are finite binary64 values, booleans have their own type,
and labels are strings. Each case has an `id`, an `inputs` object, and an optional
`expected` object containing a subset of labeled outputs.

```json
{"id":"trial-1","inputs":{"estimated_cost":5,"budget_limit":8,"reviewed":true},"expected":{"decision":"accept"}}
```

Each line of a trace uses `decisiongraph.trace.v2` and stores the graph's SHA-256 identifier, the case, typed outputs, and node values. The fingerprint is calculated from a sorted-key JSON encoding of the graph declaration. Declaration order within arrays contributes to the identity. The formats reject duplicate JSON keys and repeated case IDs within one file.

### Compose typed graph modules

Use `decisiongraph.modules.v2` to describe modules with typed inputs, named outputs,
local nodes, and reusable calls. The compiler validates the call graph and
expands the chosen entry into an ordinary `decisiongraph.graph.v2` document. All calls to
the same module share its declared parameters. Expanded nodes retain their
call path and source node in the Python provenance map.

```sh
decisiongraph compile-modules examples/shared.modules.json shared.graph.json
decisiongraph inspect shared.graph.json
```

The compile command prints both graph fingerprints and maps qualified parameter
names to literal nodes. Use those IDs with graph differentiation and policy
optimization. In Python, `ModuleGraph.load(path)` exposes the linked graph,
qualified parameters, provenance, and output gradients.

### Compute directional derivatives

Use `directional_derivatives(graph, inputs, input_directions=...,
literal_directions=...)` to propagate a combined perturbation through a graph.
Directions are finite scalars indexed by input name and literal ID. Choose
numeric outputs with `outputs=[...]`. Module graphs expose the same operation
through `ModuleGraph.directional_derivatives`, with `parameter_directions`
indexed by qualified module parameters.

The derivative follows the selected branch when its condition is independent
of the supplied directions. Graph evaluation requires finite outputs and checks
the domain of each operation. Square root at zero is valid for evaluation and
has no finite derivative for an active nonzero direction.

### Compute weighted reverse gradients

`ReverseGradient(graph, inputs=[...], literals=[...], outputs=[...])` compiles
a plan for numeric input names, literal IDs, and selected numeric output
aliases. Call `plan.evaluate(inputs)` once per case. Its `pullback` method
accepts a sparse mapping from output alias to finite cotangent and returns
separate input and literal gradients. Use `pullbacks` for several weight
vectors or `jacobian()` for one row per selected output. All rows reuse the
same evaluated trace. Omitted cotangents have weight zero.

```sh
decisiongraph gradient examples/routing.gradient.graph.json examples/routing.gradient.request.json sensitivities.json
decisiongraph replay-gradient examples/routing.gradient.graph.json examples/routing.gradient.request.json sensitivities.json
```

The `decisiongraph.graph-gradient.v2` request specifies the differentiated names,
optional output aliases, and ordered cases. Each case has an ID, typed
inputs, optional `cotangents`, and an optional `jacobian` flag. The report
records numeric outputs, selected branches, and gradient rows, and binds
them to the graph, plan, and request hashes. The routing example measures
priority and confidence for expedited and deferred cases. It shows how
the same load and queue values produce different priority sensitivities
when the boolean route changes.

The reverse sweep uses the selected arm and treats unused inputs and
literals as having zero sensitivity. A nonzero output cotangent is rejected
if a differentiated input or literal can influence a condition on its
realized path, including at comparison ties. Graph evaluation still
validates the complete primal trace.

## Tune graph literals

Evaluate alternative settings for a graph without changing its inputs, outputs,
or operation types.

```sh
decisiongraph tune examples/admission.graph.json examples/admission.reserve.cases.jsonl examples/admission.sweep.json > sweep.json
```

A sweep uses the `decisiongraph.sweep.v2` schema and maps literal node IDs to arrays of
distinct, same-type values. The example selects a budget reserve of 2, moving
from two to three fully matched cases. The `decisiongraph.sweep-report.v2` report
includes the baseline, every alternative's score or evaluation error, and the chosen graph
declaration in `graph`. The declaration can be saved as JSON and passed to
`decisiongraph run` on a separate set of cases.

Search is limited to 256 combinations and requires at least one labeled
case. Alternatives rank by fully matched cases and then by matched outputs,
using exact equality. Ties keep the baseline or the first equal best
alternative. Literal IDs are traversed alphabetically, and each value array
keeps its declared order. The baseline must evaluate successfully on all
cases. Alternatives that fail evaluation are included in the report and
excluded from selection.

### Evaluate on holdout cases

```sh
decisiongraph tune examples/admission.graph.json examples/admission.reserve.cases.jsonl \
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

## Fit numeric literals with gradients

`fit-literals` optimizes numeric graph literals within explicit bounds. Each
case supplies typed inputs and at least one numeric target in `expected`.
The objective is the mean squared error across all observed targets. A
case with fewer labeled outputs contributes fewer residuals. The solver
projects each gradient step into its bounds and halves the step size
until the training loss decreases, trying at most 16 sizes per iteration.
The report records accepted steps, their gradients, and the fitted graph.
A nonzero gradient through a parameter-dependent branch condition raises
an evaluation error.

```sh
graph=examples/calibration.graph.json
training=examples/calibration.training.jsonl
holdout=examples/calibration.holdout.jsonl
settings=examples/calibration.literal-fit.json
decisiongraph fit-literals "$graph" "$training" "$settings" calibration.fit.json --holdout "$holdout"
decisiongraph replay-literal-fit "$graph" "$training" "$settings" calibration.fit.json \
  --holdout "$holdout" --graph-out calibration.fitted.graph.json
decisiongraph run calibration.fitted.graph.json "$holdout" calibration.holdout.trace.jsonl
decisiongraph replay calibration.fitted.graph.json calibration.holdout.trace.jsonl
```

The calibration cases fit latency changes from the load offset. The
slope reaches its upper bound of 2 and the bias reaches 2. Mean squared
error drops from 20/3 to 2/3 on training. The frozen graph reduces mean
squared error from 20 to 4 on the two holdout cases. Replay verifies the
training and holdout cases, accepted updates, and fitted graph before
exporting it. Python callers can use `fit_literals` and `verify_literal_fit`
from `decisiongraph`.

### Resume verified training updates

Staged fitting saves a checkpoint after each accepted update. The
checkpoint binds the initial graph, training data, bounds and objective.
Resume recomputes the saved training updates to verify the checkpoint
before continuing. The holdout file is supplied when exporting a
completed fit report.

```sh
graph=examples/calibration.graph.json
training=examples/calibration.training.jsonl
settings=examples/calibration.staged-fit.json
holdout=examples/calibration.holdout.jsonl
checkpoint=calibration.fit.checkpoint.json
decisiongraph fit-literals-stage "$graph" "$training" "$settings" "$checkpoint"
decisiongraph fit-literals-stage "$graph" "$training" "$settings" "$checkpoint" --resume --max-new-updates 3
decisiongraph replay-literal-fit-stage "$graph" "$training" "$settings" "$checkpoint" \
  --holdout "$holdout" --report-out calibration.resumed.fit.json
decisiongraph fit-literals "$graph" "$training" "$settings" calibration.direct.fit.json --holdout "$holdout"
cmp calibration.resumed.fit.json calibration.direct.fit.json
```

Use `iter_literal_fit` and `complete_literal_fit` from `decisiongraph` for the same
checkpoint behavior through Python.

### Fit a calibration with outlying measurements

Set `"loss": {"kind": "huber", "delta": 1}` to use quadratic loss within
one unit of the target and linear loss for larger residuals. The solver
averages the loss across observed targets and caps each residual's
contribution to the output gradient at the transition point before
normalization.

```sh
graph=examples/calibration.graph.json
training=examples/calibration-outliers.training.jsonl
holdout=examples/calibration-outliers.holdout.jsonl
mse=examples/calibration-outliers.mse-fit.json
huber=examples/calibration-outliers.huber-fit.json
decisiongraph fit-literals "$graph" "$training" "$mse" outliers.mse.fit.json --holdout "$holdout"
decisiongraph fit-literals "$graph" "$training" "$huber" outliers.huber.fit.json --holdout "$holdout"
decisiongraph replay-literal-fit "$graph" "$training" "$huber" outliers.huber.fit.json \
  --holdout "$holdout" --graph-out outliers.fitted.graph.json
```

The four training cases are three zero measurements and one measurement of
100, all at the same load offset. Mean squared error fitting selects a
bias of 25. Huber fitting selects a bias of about 0.3333. On the same
holdout cases, the selected graphs have mean squared errors of 625 and
about 0.1111. Each fit report records the training and holdout
loss under its configured objective.

### Fit a binary outcome from graph logits

Set `"loss": {"kind": "binary_log_loss"}` to train against boolean labels
or numeric target probabilities from zero to one. Each labeled output must
name a numeric graph output supplying an unrestricted logit. Add a
`sigmoid` node to expose the corresponding probability alongside the logit.
Training averages the negative log likelihood over the supplied labels.
The loss and its gradient use stable formulas on either side of zero so an
extreme, correctly classified logit can still retain a representable tail.

The same settings work with staged training and holdout replay.
[Fit to verified delivery grades](tool-workflows.md#fit-a-workflow-success-model)
uses actual evaluations as the labels and exports the fitted graph.

### Combine objectives across graph outputs

Use `"kind": "weighted_outputs"` in the fit loss and supply a positive
weight and a loss for each named output. A component can use
`mean_squared_error`, `huber`, or `binary_log_loss`. Each case can contain
any subset of those labels. Every output requires at least one label in
each supplied cohort, so training and validation optimize the same set
of objectives.

The fit computes a mean over the available labels for each output, then
combines those means using the declared weights divided by their sum.
The report includes each label count, mean loss, exact normalized weight
and weighted contribution. For a complete example that learns resource
cost and task outcome together, see
[the delivery workflow fit](tool-workflows.md#fit-resource-use-and-task-success-together).

### Fit continuous values across fixed graph choices

`fit-literals-search` takes the usual calibration settings and a
`decisiongraph.sweep.v2` declaration for fixed literals. Those literal IDs are
separate from the bounded parameters fitted by gradients. It fits the
original graph and up to 15 alternatives on the same training cases.
The lowest fitted training loss selects the winner, with ties keeping
the earlier variant. Holdout scoring runs after selection.

```sh
graph=examples/calibration-regime.graph.json
training=examples/calibration-regime.training.jsonl
settings=examples/calibration-regime.literal-fit.json
sweep=examples/calibration-regime.sweep.json
holdout=examples/calibration-regime.holdout.jsonl
decisiongraph fit-literals-search "$graph" "$training" "$settings" "$sweep" regime.fit.json --holdout "$holdout"
decisiongraph replay-literal-fit-search "$graph" "$training" "$settings" "$sweep" regime.fit.json \
  --holdout "$holdout" --graph-out regime.fitted.graph.json
```

The original squared-offset feature loses the sign of the input. Its
best fitted training mean squared error is 9. The signed linear
feature fits both training cases and both holdout cases exactly. The
report includes training loss for each variant, the selected fitted
graph, and the original and selected fitted holdout losses. It records
evaluation errors for a failed variant or held-out scoring pass.

### Group related cases into validation folds

`case-folds` assigns whole groups to validation folds. Set `group_by` to
the input fields that identify related cases and supply a fold count and
seed. It places larger groups first into the fold with the fewest cases
and uses the seed to order equally sized groups. The report includes
case IDs, group fingerprints, and each output's label count per fold.
Export uses the verified source records and preserves their order.

```sh
cases=examples/inventory.case-folds.jsonl
settings=examples/inventory.case-fold-settings.json
decisiongraph case-folds "$cases" "$settings" inventory.folds.json
decisiongraph replay-case-folds "$cases" "$settings" inventory.folds.json
decisiongraph case-fold-export "$cases" "$settings" inventory.folds.json 0 training inventory.fold0.train.jsonl
decisiongraph case-fold-export "$cases" "$settings" inventory.folds.json 0 validation inventory.fold0.validation.jsonl
decisiongraph fit-literals-select examples/inventory.forecast.graph.json inventory.fold0.train.jsonl \
  inventory.fold0.validation.jsonl examples/inventory.forecast.literal-fit.json inventory.fold0.fit.json
```

Fold 0 contains three observations of the starter product. The other four
records form its training cohort. Each other fold similarly holds out
whole products.

### Select a fit on a separate validation set

`fit-literals-select` scores the initial graph and each accepted training
update on a validation file. It selects the earliest point with the smallest
validation loss. The report records both scores at each point and includes
the evaluation error for an infeasible validation point. For a separate
estimate of fit quality, supply a third file with `--holdout`. Keep case IDs
distinct across the three cohorts. Holdout scoring runs after selection.

```sh
graph=examples/calibration-validation.graph.json
training=examples/calibration-validation.training.jsonl
validation=examples/calibration-validation.validation.jsonl
settings=examples/calibration-validation.literal-fit.json
holdout=examples/calibration-validation.holdout.jsonl
decisiongraph fit-literals-select "$graph" "$training" "$validation" "$settings" validation.fit.json \
  --holdout "$holdout"
decisiongraph replay-literal-fit-selection "$graph" "$training" "$validation" "$settings" \
  validation.fit.json --holdout "$holdout" --graph-out validation.fitted.graph.json
decisiongraph run validation.fitted.graph.json "$holdout" validation.trace.jsonl
decisiongraph replay validation.fitted.graph.json validation.trace.jsonl

decisiongraph fit-literals-select "$graph" "$training" "$validation" "$settings" patience.fit.json \
  --holdout "$holdout" --patience 1
decisiongraph replay-literal-fit-selection "$graph" "$training" "$validation" "$settings" \
  patience.fit.json --holdout "$holdout" --patience 1
```

The training cohort represents peak observations. The normal operating
validation cohort selects the first update, with prediction 4 and mean
squared error 1. Continuing training reaches prediction 7.5. On the two
holdout cases, the validation choice scores 0.3125 and the final training
point scores 10.8125. Python callers can use `select_literal_fit` and
`verify_literal_fit_selection`.

To limit work, add `--patience 1` to both selection and replay. The count
starts after the first feasible validation score. A strict improvement
restarts it, and a tied or infeasible update counts toward the limit.
Here the validation choice stays at offset 4 after two updates, with
the same held-out loss of 0.3125.

## Run local episodes

A rollout carries selected outputs into the next graph evaluation. A plan
uses the `decisiongraph.rollout.v2` schema and maps graph input names to same-type graph
outputs in `state`. An optional `terminal` field names a boolean output. A
true terminal output ends the episode after recording that step.

```sh
decisiongraph rollout examples/battery.graph.json examples/battery.rollout.json examples/battery.episodes.jsonl battery.trace.jsonl
decisiongraph replay-rollouts examples/battery.graph.json examples/battery.rollout.json battery.trace.jsonl
decisiongraph score-rollouts battery.trace.jsonl
```

Each input line contains an episode ID, an `initial` value for each state
input, and up to 1,024 ordered `observations`. Each observation supplies
all remaining graph inputs and may label expected outputs. The battery
example runs two episodes, records four steps, and matches six labeled
outputs. One episode stops early when the battery is depleted. The other
uses all of its observations.

Each `decisiongraph.rollout-trace.v2` record stores the plan fingerprint, original
episode, termination flag, and ordinary step traces. Replay reruns the
episode and compares the ordered evidence. Scoring counts only visited
steps. It reports how many episodes terminated and grades their executed
steps using the recorded labels. Use replay before scoring a saved trace.

## Check scalar operations

From the source checkout, run
`PYTHONPATH=python python -m pytest -q tests/test_scalar_vectors.py`.
To inspect a single operation, add a filter such as `-k sigmoid`.
Each row of `tests/scalar_vectors.jsonl` defines the typed arguments to one
operation and the expected value. The runner builds a graph, serializes its
trace to JSON, reads it back, verifies replay and scores its answer.

The numeric references use decimal arithmetic with 110 significant digits
on the exact binary inputs, rounded to binary64 for storage. The tests
allow a relative error of `2e-14` and zero absolute error. This keeps a
nonzero derivative in a saturation tail distinguishable from zero.
The optional `partials` array lists derivatives in argument order. Each
entry is checked separately using a unit input direction and a unit
output weight. Boolean and label results use exact comparisons.
