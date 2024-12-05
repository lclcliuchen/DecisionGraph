# Language Decision Processes v2

LDP evaluates decision graphs against local cases and environments, learns from recorded tool episodes, and optimizes stochastic policies. The core runtime uses Python 3.11 or newer and the standard library. The optional PyTorch backend trains neural policies on finite environments.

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
| `exp`, `sigmoid`, `softplus`, `tanh` | One number | A number |
| `log` | One positive number | A number |
| `sqrt` | One nonnegative number | A number |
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

### Compose typed graph modules

Use `ldp.modules.v2` to describe modules with typed inputs, named outputs,
local nodes, and reusable calls. The compiler validates the call graph and
expands the chosen entry into an ordinary `ldp.graph.v2` document. All calls to
the same module share its declared parameters. Expanded nodes retain their
call path and source node in the Python provenance map.

```sh
ldp compile-modules examples/shared.modules.json shared.graph.json
ldp inspect shared.graph.json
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
ldp gradient examples/routing.gradient.graph.json examples/routing.gradient.request.json sensitivities.json
ldp replay-gradient examples/routing.gradient.graph.json examples/routing.gradient.request.json sensitivities.json
```

The `ldp.graph-gradient.v2` request specifies the differentiated names,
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

## Train a stochastic policy

Each output of a policy graph is the numeric logit for an action. A local
environment provides typed graph inputs for each state and declares the rewards
and next states for every action. Softmax turns the logits for a state into
action probabilities.

```sh
ldp policy-evaluate examples/service.policy.graph.json \
  examples/service.policy.environment.json --parameter gain --parameter bias
ldp policy-optimize examples/service.policy.graph.json \
  examples/service.policy.environment.json examples/service.policy.optimizer.json > service.fit.json
python -c 'import json, sys; json.dump(json.load(sys.stdin)["graph"], sys.stdout)' \
  < service.fit.json > service.trained.json
ldp policy-sample service.trained.json examples/service.policy.environment.json \
  service.trace.jsonl --seed 42 --count 10
ldp replay-policy service.trained.json examples/service.policy.environment.json service.trace.jsonl
```

The service example starts with an expected discounted reward of -0.3.
Sixty accepted updates raise it to about 1.382 on the declared environment.
The exported graph can run in `policy-evaluate`, `policy-sample`, or the
ordinary `run` command with suitable cases.

### Optimize in a KL trust region

```sh
ldp policy-trust-region examples/service.policy.graph.json examples/service.policy.environment.json \
  examples/service.policy.trust-region.json service.trust.json
ldp replay-policy-trust-region examples/service.policy.graph.json examples/service.policy.environment.json \
  examples/service.policy.trust-region.json service.trust.json
```

The optimizer uses a damped Fisher matrix to propose a literal update. It
weights each state by the current policy's normalized discounted occupancy
and accepts an update only if its measured expected KL stays within the
specified radius and exact expected return improves. The report includes
accepted returns and KL values, backtracking fractions, the stop reason, and
the selected graph. The same report can be verified through `verify_trust_region`.
Use `policy_fisher` to inspect the geometry without training.

### Environment and objective

The `ldp.policy-environment.v2` document declares an initial state, a horizon
from 1 to 1,024, a discount from 0 to 1, and a map of states. Include the same
action names at every state and declare one graph output per action. A direct
action has a finite `reward` and a `next` state. Set `next` to null for a
terminal transition. Supply an `outcomes` array of up to 32 entries to give
an action several possible transitions. Each entry adds a positive integer
`weight` of at most 2³¹ − 1. Weights are normalized to probabilities. The
horizon times the total number of declared outcomes can be at most 1,000,000.

`policy-evaluate` reports state action probabilities, the exact expected
discounted reward in binary64 arithmetic, and optional gradients. At each
remaining horizon, the value table sums the immediate reward and discounted
future value over actions and outcomes. The backward calculation weights
each state's logit derivatives by its discounted visitation probability,
then differentiates the scalar graph back to the named numeric literals.
Parameters can feed arithmetic or a selected branch. Branch conditions
used to determine policy logits must be independent of those parameters.

An `ldp.policy-optimizer.v2` document names the trainable literals and gives a
positive learning rate, 1 to 1,000 iterations, and an optional nonnegative
`gradient_tolerance` (default `1e-12`). Gradient ascent halves the step size
up to 15 times when an update is invalid or fails to improve the objective.
The report contains both fingerprints, the baseline, every accepted update,
the stopping reason, and the selected graph. An iteration limit or a
stationary point can end the search before a global optimum.

### Sample and replay

`policy-sample` writes 1 to 4,096 episodes atomically, using consecutive
unsigned 64-bit seeds starting at `--seed`. It samples actions in alphabetical
order and outcomes in declaration order. Each `ldp.policy-trace.v2` JSONL record
stores the graph and environment fingerprints, seed, sampled actions and
outcomes, their draws and probabilities, the transitions, and the discounted
return. `replay-policy` recomputes the trajectory and checks each recorded
value. A sampled return describes one path. Optimization uses the value
table over the entire model of the environment.

### Collect and resume policy batches

Use `policy-batch` to compare fixed graph policies on seeded training
rollouts and then evaluate the winner on separate holdout environments.
The `ldp.policy-batch.v2` manifest declares ordered policy graphs, named
training and holdout environments, a root seed, repetitions, batch size,
and a total trajectory-step budget. The first policy is the baseline.
Give training and holdout environments distinct names and fingerprints.

```sh
ldp policy-batch examples/service.policy-batch.json service.batch.sqlite3 service.batch.json \
  --max-new-jobs 7
ldp policy-batch examples/service.policy-batch.json service.batch.sqlite3 service.batch.json \
  --workers 2 --max-in-flight 4
ldp replay-policy-batch examples/service.policy-batch.json service.batch.json
```

Policies share the seed for each training environment and repetition.
Holdout uses a separate seed domain. Optional shuffle orders the
environments deterministically before batching. Training selects the
highest sample mean of discounted returns, with declaration order breaking
ties. Holdout evaluates the baseline and frozen winner, or just the baseline
when it wins. The service fixture selects `load-aware` after 16 training
rollouts. Its holdout sample mean is 1.2 versus 0.3 for the baseline.

The SQLite checkpoint commits each job in logical order and binds
its prefix to the manifest. Resume verifies saved seeds and trajectories
before deriving the remaining jobs. The manifest can reserve at most 512
episodes. Workers run only pure local episodes. Up to 16 workers can share
a window of up to 64 jobs, with a default window equal to the worker count.
An interrupted job can be recomputed on resume, while committed jobs remain
part of the same prefix. Reports record phase starts, completed batches, the
winner freeze, and completion as deterministic events. Report replay checks
both complete runs and saved prefixes.

### Train graph literals on seeded rollouts

`policy-train` uses the current graph to sample a fresh training batch at
each epoch, then updates named numeric literals using the sampled
reward-to-go gradient. The `ldp.policy-training.v2` manifest includes a graph,
parameters, disjoint training and holdout environments, a seed, epochs,
repetitions, a step budget, and a learning rate. Set `value_baseline` to use
the current policy's action-independent state value to reduce gradient
variance. The optional `max_gradient_norm` caps the applied update.

```sh
ldp policy-train examples/service.policy-training.json service.train.sqlite3 service.train.json \
  --max-new-jobs 5
ldp policy-train examples/service.policy-training.json service.train.sqlite3 service.train.json \
  --workers 2
ldp replay-policy-train examples/service.policy-training.json service.train.json
```

A partial epoch keeps its original parameters. Each complete epoch records
the sampled gradient, clipped update and resulting graph fingerprint.
If an update leaves the graph's valid numerical domain, the runner tries
smaller steps and retains the prior parameters if none works. Holdout
runs only after the final graph is frozen, using paired seeds for the
untuned and trained graphs. The service example saves 24 training episodes
and eight holdout episodes. Its seeded holdout means are 0.3 and 0.8.
Replay reconstructs every update from its original seed and trace. The
report's `graph` field contains the latest graph declaration.

### Evaluate a target policy from recorded experience

Sample episodes with the behavior graph, then evaluate a separate target
graph against the same environment. The estimator replays every behavior
episode before using its recorded probabilities and rewards.

```sh
ldp policy-sample examples/service.policy.graph.json examples/service.neural.uncertain.json \
  behavior.jsonl --count 256 --seed 50
ldp policy-off-policy examples/service.policy.graph.json examples/service.off-policy.target.graph.json \
  examples/service.neural.uncertain.json behavior.jsonl examples/service.off-policy.json off-policy.json
ldp replay-policy-off-policy examples/service.policy.graph.json examples/service.off-policy.target.graph.json \
  examples/service.neural.uncertain.json behavior.jsonl examples/service.off-policy.json off-policy.json
```

The report includes ordinary, per-decision, and normalized importance-weighted
estimates, along with effective sample sizes and support diagnostics. Episodes
that end early contribute zero future rewards while retaining their last
prefix weight for normalization. A structural support gap makes the estimates
unavailable. An empty empirical weight makes the normalized estimate undefined.
Enable `model_reference` for a separately computed exact-return reference.

### Correct a working model with observed residuals

```sh
ldp policy-doubly-robust examples/service.policy.graph.json examples/service.off-policy.target.graph.json \
  examples/service.neural.uncertain.json examples/service.doubly-robust.model.json \
  behavior.jsonl examples/service.doubly-robust.json doubly-robust.json
ldp replay-policy-doubly-robust examples/service.policy.graph.json examples/service.off-policy.target.graph.json \
  examples/service.neural.uncertain.json examples/service.doubly-robust.model.json \
  behavior.jsonl examples/service.doubly-robust.json doubly-robust.json
```

Use behavior traces from the preceding example. The working model shares the
same state, action, observation, and horizon contracts. Its reward and transition
values can differ. The report separates the working model's predicted return
from the importance-weighted Bellman residuals observed in the trajectories.
It includes the ordinary estimate, effective sample sizes, and coverage of
target actions. A structural support gap makes the estimates unavailable.
The report also labels steps for which no sampled prefix has positive weight.

### Search action sequences

Use a finite environment to plan a sequence of actions by expected discounted
return. The same action at each step applies to every state the sequence can
still reach. The search averages weighted outcomes, combines probability mass
at shared successor states, and retains rewards earned on terminal outcomes.

```sh
ldp policy-search examples/service.policy.environment.json \
  examples/service.policy.search.json service.search.json
ldp replay-policy-search examples/service.policy.environment.json \
  examples/service.policy.search.json service.search.json
ldp policy-search examples/service.policy.environment.json \
  examples/service.policy.narrow-search.json service.narrow-search.json
```

Width two finds `allocate`, then `defer`, for expected return 1.4. Width one
retains the stronger immediate prefix `defer`, then chooses `allocate` for
0.8. Beam pruning can discard an action sequence with a better later return.

An `ldp.policy-search.v2` document gives a beam `width` from 1 to 128,
`max_depth` from 1 to 1,024, `max_expansions` from 1 to 4,096, and
`max_transition_terms` from 1 to 1,000,000. Effective depth is the smaller of
the requested depth and the environment's horizon. Each expansion applies
one action to a reachable state distribution and counts every declared
outcome inspected. Expansion and transition limits stop before a candidate
that would exceed the budget.

Each layer keeps up to `width` live prefixes with the highest accrued expected
return. Ties use the alphabetical order of the complete action sequence.
Completed candidates include terminal paths and paths at the depth limit.
When a budget interrupts the search before any candidate completes, the report
returns the best live prefix at the deepest explored layer. An empty action
sequence represents the initial state when no candidate fits the budget.

The report binds the environment and settings, records every expanded action
and its parent, return, state probability hash and status, and records the
retained frontier per layer. Replay recomputes these expansions and verifies
the chosen sequence and stopping reason. The search uses a fixed decimal
context internally and reports binary64 values. A tiny live probability can
round to zero in the report while its state remains eligible for expansion.

### Solve state-adaptive policies

Use the same environment format to choose an action for each observed state
and decision step. The solver computes the best expected discounted return
within the finite horizon. It combines weighted rewards with the optimal
continuation value at each possible successor.

```sh
ldp policy-solve examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json
ldp replay-policy-solve examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json
```

The weighted service example chooses `allocate` first. At the next step it
chooses `defer` if the observed state is `served` and `allocate` if it is
`waiting`. The resulting expected return is 0.94. On the same environment,
the best fixed action sequence returns 0.8.

An `ldp.adaptive-policy.v2` document sets `max_depth`, `max_state_steps`,
and `max_transition_terms`. Depth is capped at the environment's horizon.
The solver visits each reachable state and step once, pooling repeated
arrivals. It includes transitions under every declared action, with at most
16,384 state-step pairs and 1,000,000 outcome terms. Exceeding a configured
budget raises an error before the value calculations.

The report records each action's expected return, probability of termination,
and probability of reaching the horizon with a live state. The score uses
immediate rewards through termination or the horizon. Alphabetical action
order resolves ties in `comparison_value`, the decimal value used to choose
an action. A SHA-256 seal binds the policy and its inputs. Replay checks the
seal and recomputes the decisions. From Python, use `solve_adaptive_policy`
and `verify_adaptive_policy` in `ldp.adaptive`, then call `policy.action(state,
step)` with an observed state and zero-based step.

## Train a neural policy

Install the optional PyTorch backend to replace the scalar policy graph with
a dense actor. It evaluates a batch of environment states in CPU float64.
The hidden layers use tanh and the final layer supplies one logit per action.

```sh
python -m pip install '.[neural]'
ldp neural-train examples/service.neural.trainer.json actor.json \
  examples/service.policy.environment.json examples/service.neural.uncertain.json \
  --steps 80 --checkpoint-every 20
ldp neural-evaluate actor.json examples/service.neural.uncertain.json
ldp neural-sample actor.json examples/service.neural.uncertain.json neural.trace.jsonl \
  --seed 21 --count 10
ldp replay-neural actor.json examples/service.neural.uncertain.json neural.trace.jsonl
```

On the two service environments, the example's mean expected return rises
from about -0.52125 to 1.16989 in 80 updates with seed 21. The two final returns
are about 1.39988 and 0.93991. These are exact finite-model expectations for the
declared environments in binary64 arithmetic.

### Features and training

The `ldp.neural-trainer.v2` settings include an `ldp.neural-actor.v2` declaration.
Its ordered `features` array names state inputs and their types. Number
features compute `(value - center) / scale` with default center 0 and scale 1.
Boolean features encode false or true as 0 or 1. Label features use an ordered
`values` array for one-hot encoding. Each state must supply the named inputs.
The actor's ordered `actions` array must have all the environment's action
names. Use `hidden` for one to four hidden widths between 1 and 256. The actor
supports up to 256 encoded feature values and 65,536 trainable parameters.

The trainer takes a seed, positive learning rate, and environment batch size.
An update maximizes the average of the batched returns, using autograd through
the finite-horizon value calculation and Adam with gradient-norm clipping.
The optional `gradient_clip` defaults to 1. A nonnegative `entropy_weight`
adds a bonus for action entropy at each visited state and defaults to zero.
`neural-evaluate` always reports expected environment rewards, allowing the
same frozen actor to be evaluated on another set of environments. The packed
calculation permits up to 256 environments, two million transition-time
cells, and four million encoded inputs per batch.

### Resume and check results

Train with `--resume actor.json` and the same settings and environment files to
continue from the saved update count. The files may be listed in a different
order. A different set of fingerprints or settings is rejected. The epoch
minibatches are derived from the seed and the saved count, including when the
checkpoint falls between batches in one epoch. Each training invocation can
run 1 to 10,000 updates. The cumulative limit is 1,000,000 updates.

The `ldp.neural-checkpoint.v2` JSON file records the dimensions and binary64
values of each parameter and Adam moment, the training environment identities,
and a SHA-256 checksum of the contents. Files are replaced atomically after
successful updates and evaluation. Use `--checkpoint-every` to save during
training, or omit it to save after all requested steps. For bit-for-bit
training comparison, keep the PyTorch build, CPU architecture, and thread
configuration fixed. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

`neural-sample` and `replay-neural` use the same seeded policy JSONL format as
scalar policies. The trace's `graph_sha256` identifies the actor architecture
and weights. Resume state and optimizer settings are kept in the checkpoint.

### Train from the actor's own rollouts

`neural-policy-train` samples from a frozen actor for each training minibatch.
The manifest declares the trainer, training and holdout environments, epochs,
repetitions, and a rollout step cap. Per-state `available_actions` may restrict
the actor's choices. Empty action masks are invalid.

```sh
ldp neural-policy-train examples/service.neural-on-policy.json policy.sqlite3 run.json --max-new-jobs 7
ldp neural-policy-train examples/service.neural-on-policy.json policy.sqlite3 run.json --actor actor.json
ldp replay-neural-policy-train examples/service.neural-on-policy.json run.json
```

The sampled update weights each chosen action's log probability by its reward
to go, discounted from the start of the episode and averaged across episodes.
Adam and gradient clipping use the neural trainer configuration. This objective
requires an entropy weight of zero. The SQLite checkpoint commits one verified
episode at a time, so a restart can resume within a minibatch. The report records
the completed updates and can be rebuilt from the traced seeds.

After training, the initial and final actors use the same holdout seeds. The
report includes sampled returns and separate exact finite-environment returns.
The optional actor export uses the ordinary neural checkpoint format. Apply
the manifest's action masks when replaying its masked policies.

Set `value_baseline` to `true` to center each training return with the frozen
behavior policy's expected value for the visited state and remaining horizon.
The baseline respects action masks and the declared transition weights. The
optimizer treats it as fixed during differentiation. The report and SQLite
checkpoint bind this objective to the training manifest. The baseline adds
at most two million Bellman transition terms per training plan.

```sh
ldp neural-policy-train examples/service.neural-value-baseline.json centered.sqlite3 centered.report.json \
  --max-new-jobs 7
ldp neural-policy-train examples/service.neural-value-baseline.json centered.sqlite3 centered.report.json \
  --actor centered.actor.json
ldp replay-neural-policy-train examples/service.neural-value-baseline.json centered.report.json
```

The training environment in this example adds 1,000 to either initial action.
The centered update uses the difference between the observed trajectory and
the behavior policy's expected return. With seed 21, the frozen actor's
held-out expected return rises from about 0.685 to 1.307 in eight updates.

### Reuse a frozen rollout batch

`rollout_reuse` sets the number of optimizer updates per sampled batch, from
two to eight, and a `clip_ratio` between zero and one. Each update compares
its selected-action probabilities with those of the actor that sampled the
batch. The objective caps the contribution of a positive advantage when its
probability ratio is too high, and a negative advantage when its ratio is too
low. An enabled value baseline is computed once from the frozen actor.

```sh
python - <<'PY'
import json
from pathlib import Path

settings = json.loads(
    Path("examples/service.neural-value-baseline.json").read_text(encoding="utf-8")
)
settings["rollout_reuse"] = {"updates": 3, "clip_ratio": 0.2}
Path("rollout-reuse.json").write_text(json.dumps(settings), encoding="utf-8")
PY
ldp neural-policy-train rollout-reuse.json reuse.sqlite3 reuse.report.json --max-new-jobs 3
ldp neural-policy-train rollout-reuse.json reuse.sqlite3 reuse.report.json
ldp replay-neural-policy-train rollout-reuse.json reuse.report.json
```

The example reuses eight training episodes for 24 optimizer updates. The
SQLite log keeps one entry per episode, and resume rebuilds every optimizer
pass from those entries. The CLI summarizes how many decision terms were
clipped and the observed range of log probability ratios. The report records
those diagnostics per update. The training plan caps the total number of
decision terms processed by all reuse passes.

### Compare paired holdout returns

Use `--paired-holdout` with scalar or neural training and replay. The CLI
pairs the baseline and trained episodes by environment, repetition, and
seed. It reports each return change, the mean change, and the standard
error of that mean when at least two pairs exist.

```sh
ldp replay-policy-train examples/service.policy-training.json scalar.report.json --paired-holdout
ldp replay-neural-policy-train rollout-reuse.json reuse.report.json --paired-holdout
```

If a run pauses during holdout, unpaired episodes appear in separate counts
and complete pairs contribute to the statistics. For a completed neural run,
the summary also includes the exact expected return change in the declared
environment. Replay derives these summaries from the saved observations.

### Train from recorded experience

Create a behavior checkpoint and log its sampled decisions on the two-step
example. The replay buffer verifies the environment and behavior fingerprint,
then checks each saved action, probability, transition draw and reward.

```sh
ldp neural-train examples/service.neural.trainer.json behavior.json \
  examples/service.replay.environment.json --steps 1
ldp neural-sample behavior.json examples/service.replay.environment.json \
  behavior.trace.jsonl --count 16 --seed 20
ldp replay-buffer-init replay.sqlite3 --capacity 16
ldp replay-buffer-add replay.sqlite3 behavior.json \
  examples/service.replay.environment.json behavior.trace.jsonl
ldp replay-buffer-status replay.sqlite3
ldp neural-replay-train examples/service.neural.trainer.json replay.sqlite3 \
  offline.json examples/service.replay.environment.json --steps 8 --priority-alpha 0.6
ldp neural-replay-evaluate offline.json examples/service.replay.environment.json
ldp neural-replay-train examples/service.neural.trainer.json replay.sqlite3 \
  resumed.json examples/service.replay.environment.json --steps 4 --resume offline.json
```

The local SQLite buffer retains the newest entries up to its declared
capacity. Actor fingerprint, environment fingerprint and seed identify an
experience. An append commits as a single transaction. The buffer keeps the
behavior checkpoints needed to verify retained trajectories again before
training. Behavior policies must assign positive probability to each action
of the recorded environment.

Replay updates maximize a discounted return estimate. Each logged reward
is weighted by the product of the target-to-behavior action probabilities
through that step. With a positive `--priority-alpha`, a partial batch favors
episodes whose recorded return differs more from their behavior policy's
expected return. A uniform portion of sampling preserves coverage of every
entry. Training corrects each sampled episode by its selection probability.
Replay training uses a zero `entropy_weight` setting.

An `ldp.neural-replay-checkpoint.v2` records the buffer fingerprint, sampler
configuration and optimizer state. Resume requires the same ordered buffer
snapshot and environment identities. A resumed run inherits the saved
priority setting unless given the same value explicitly. Sampling is
derived from the saved update count, so a split run reproduces the sequence
of minibatches. `neural-replay-evaluate` calculates exact rewards for the
specified finite environments.

### Refresh replay priorities from the current actor

Use an existing verified experience buffer and a trainer configuration.

```sh
ldp neural-adaptive-replay-train examples/service.neural.trainer.json \
  examples/service.adaptive-replay.json replay.sqlite3 adaptive.json \
  examples/service.replay.environment.json --steps 8
ldp neural-adaptive-replay-evaluate adaptive.json examples/service.replay.environment.json
```

The sampler refreshes priorities from each logged return and the actor's exact
environment return. It targets equal weight across environments, uses a
positive uniform probability floor, and applies an importance coefficient
computed from the same integer proposal masses used for the draw. The CLI
reports the next sampling round and the checkpoint binds the ordered replay
buffer and settings. Pass `--resume adaptive.json` to continue training on the
same experience. The Python entry point is `AdaptiveReplayTrainer`.

### Constrain replay updates on training environments

Use the conservative trainer when a sparse replay buffer favors one training
environment at the expense of another. It proposes Adam updates from the same
importance-corrected batches and checks them on the declared training models.

```sh
ldp neural-conservative-replay-train examples/service.neural.trainer.json \
  examples/service.adaptive-replay.json examples/service.conservative-replay.json \
  replay.sqlite3 conservative.json examples/service.replay.environment.json --steps 8
ldp neural-conservative-replay-evaluate conservative.json examples/service.replay.shifted-holdout.json
```

Each accepted update preserves the expected return in every training
environment within numerical tolerance and increases their combined return.
The guard also caps the statewise KL divergence from the preceding actor and
the seeded starting actor. It backtracks the replay proposal and two variants
that account for the training gradients. Among acceptable proposals, it
prefers the largest minimum normalized training gain. This comparison uses
only the environments supplied to training.

When every candidate fails a bound, training stops and the report identifies
the rejected attempt. The rejected attempt leaves the actor, Adam state, and
update count intact. The checkpoint binds both the sampler and guard settings.
Use `--resume conservative.json` with the same ordered buffer and training
environments to continue. The Python entry point is `ConservativeReplayTrainer`.

With six logged episodes from one training environment and two from the other,
the fixed-seed regression test measured these expected returns on two held-out
environments. All modes received a budget of eight updates. Conservative
replay accepted four before the next proposal failed its guards.

| Held-out environment | Initial actor | Static replay | Adaptive replay | Conservative replay |
| --- | ---: | ---: | ---: | ---: |
| Service | −0.2864 | −0.4803 | −0.7340 | −0.2218 |
| Shifted service | 0.2705 | 0.0382 | −0.0525 | 0.2862 |

### Learn from weighted action demonstrations

`ImitationTrainer` trains a neural actor on labeled states from supplied local
environments. Run the service example to score independent holdout states before
and after training. The saved checkpoint can resume the same minibatch sequence.

```sh
python examples/neural_imitation.py --steps 24 --save imitation.json
python examples/neural_imitation.py --steps 8 --resume imitation.json
```

Load an `ImitationDataset` from a `ldp.neural-demonstrations.v2` document. Each
case has an `id`, an `environment_sha256`, a `state`, a `target` mapping of
actions to probabilities that sum to one, and an optional nonnegative `weight`.
An action omitted from `target` is masked. An action listed with probability
zero remains available. Positive-weight cases with a choice between at least two
actions provide the training minibatches.

The actor applies softmax over each case's available actions. The loss sums
weighted squared probability residuals and divides by the total weight of the
included action entries. `evaluate_holdout` requires input state encodings
disjoint from the training set. Its top-action agreement compares the largest
probabilities using the actor's action order to resolve ties.

`gradient_report()` records the unclipped gradient of the next minibatch's
positive loss, in named parameter order, with the actor, trainer, and dataset
fingerprints. Use `verify_gradient_report()` on the same training step to
recompute and compare it. `ImitationCheckpoint` binds the demonstrations, actor,
Adam moments, and completed step count in portable JSON.

### Select a checkpoint on validation data

`ValidatedImitationTrainer` evaluates a separate set of demonstrations before
training, at `eval_every` updates, and at `max_steps` if it falls between checks.
It updates the selection when validation loss improves by more than `min_delta`.
Training stops after `patience` checks without such an improvement. Equal scores
retain the earlier actor.

```sh
python examples/neural_imitation_validation.py --steps 7 --save selection.json
python examples/neural_imitation_validation.py --resume selection.json --verify-resume
```

The checkpoint stores both the current training cursor and the selected actor
with their optimizer states. Resume continues from the current cursor and
recomputes the validation scores for the retained snapshots. `verify_checkpoint`
also replays the full training history from the seed and compares the scores,
weights, and optimizer moments. Use `evaluate_selected` to score a third set of
demonstrations. Its encoded inputs must be disjoint from both training and
validation. The example reports this score after training stops.

### Batch concurrent neural requests

Run typed inference for the service states with the optional neural extra.
Pass `--checkpoint actor.json` to serve a checkpoint made by `neural-train`.

```sh
python examples/neural_async.py
```

`AsyncNeuralActor` freezes the supplied actor when constructed. Use it as an
async context manager on one event loop. `await worker.predict(state.inputs,
timeout=0.5)` returns its own CPU float64 logit vector in `worker.spec.actions`
order. `predict_encoded` accepts one dense CPU float64 feature vector and copies
it on admission, so callers can reuse the input after it has been enqueued.

By default the worker sends the requests already queued when it wakes, up to
`max_batch_size`, without arming a batching timer. This serves isolated requests
promptly and batches bursts or requests admitted during a forward pass. One
event-loop wake can yield a partial batch even when another request is arriving
soon. Set `max_wait_seconds=0.001` to collect requests for up to one millisecond
after the oldest has arrived. A full batch or an earlier request deadline can
flush that window early. Set `preferred_batch_size=4` with `max_batch_size=16`
to also flush as soon as four rows are ready, while allowing up to sixteen
rows in a forward pass. The preferred size defaults to the maximum. Both modes
serve admitted requests in arrival order.
`max_pending` bounds queued plus active rows.
The optional timeout includes waiting for capacity and for the result. Cancelling
an admitted request drops its result. A native forward already running keeps
its capacity until completion. Failed rows raise `EvaluationError` without
discarding other results in the group.

When the caller already has an encoded matrix, `await worker.predict_encoded_batch(
matrix, timeout=0.5)` takes a dense CPU float64 matrix with one feature vector
per row. It waits for enough slots to admit the whole matrix and copies it at
admission. The number of rows must fit `max_pending`. The worker can use more
than one forward to return a tuple of independent logit vectors in input order.
The timeout applies to the whole call. If it fails or is cancelled, the worker
drops the remaining queued rows for that call and keeps any active rows counted
until the forward finishes. The statistics count rows for both APIs.

`drain()` waits for accepted work to become idle. `close()` stops admission and
flushes the queue. `close(drain=False)` rejects undelivered requests and waits for
any native forward in progress. `stats()` reports request outcomes, peak pending
rows, batch sizes and native forward calls, including retries to isolate errors.
Set `track_timing=True` to read `batch_timing()`. It counts dispatches by reason
and reports mean and maximum queue wait per dispatched row and service time per
finished batch. Service time includes the executor handoff. The counters retain
no individual inputs or timestamps.

## Run a text and tool episode

```sh
ldp tool-run examples/catalog.tool-episode.json catalog.trace.json \
  --fixture examples/catalog.tool-fixture.json
ldp replay-tools examples/catalog.tool-episode.json catalog.trace.json
```

The catalog example looks up a unit price and multiplies it by six. It uses
three model turns, makes two tool calls, and returns a total of 72. The
fixture pins each reply to the SHA-256 fingerprint of its expected request.

An `ldp.tool-episode.v2` document gives the model name, initial text messages,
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

`tool-run` writes one atomic `ldp.tool-transcript.v2` document and reports its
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
ldp tool-stage examples/catalog.tool-episode.json catalog.checkpoint.json \
  --fixture examples/catalog.tool-fixture.json
ldp tool-stage examples/catalog.tool-episode.json catalog.checkpoint.json \
  --fixture examples/catalog.tool-fixture.json --resume --max-new-attempts 2
ldp replay-tool-stage examples/catalog.tool-episode.json catalog.checkpoint.json \
  --fixture examples/catalog.tool-fixture.json --trace catalog.trace.json
```

### Run from actual local tool observations

An `ldp.tool-workflow.v2` program supplies a local controller for a tool
episode. It declares typed inputs, a starting step, and an acyclic sequence of
tool calls and final answers. A step can read a successful earlier result,
branch on a scalar value, or follow its `on_error` destination. Tool names and
arguments are validated against the episode's declarations. The controller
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
ldp tool-workflow-run "$episode" "$workflow" "$inputs" inventory.trace.json
ldp replay-tool-workflow "$episode" "$workflow" "$inputs" inventory.trace.json
ldp tool-workflow-stage "$episode" "$workflow" "$inputs" inventory.checkpoint.json
ldp tool-workflow-stage "$episode" "$workflow" "$inputs" inventory.checkpoint.json \
  --resume --max-new-attempts 4
ldp replay-tool-workflow-stage "$episode" "$workflow" "$inputs" \
  inventory.checkpoint.json --trace inventory.recovered.json
```

Workflow replay binds the episode, program, and input values and reconstructs
the choices from actual local tool observations. Staged runs atomically save
each verified attempt. Resume replays the saved prefix to recover controller
state. All tools in these workflows are local, deterministic operations.

#### Group independent tool calls

A step can contain `calls` with 2 to 32 distinct call IDs. The calls share
one turn and can use inputs or results from completed preceding steps. On
success, later steps can refer to each result by its call ID. If any member
fails and the episode can continue, the group takes its `on_error` path. The
whole group must fit the remaining call budget, and a tool error limit can
stop dispatch partway through the group.

```sh
ldp tool-workflow-run examples/delivery.workflow-episode.json \
  examples/delivery.batch.tool-workflow.json examples/delivery.workflow-inputs.json \
  delivery.trace.json
ldp replay-tool-workflow examples/delivery.workflow-episode.json \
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

An `ldp.tool-workflow-suite.v2` document supplies up to 32 ordered task cases
with typed inputs, an expected stop and final answer, and the expected ordered
list of dispatched tool names and error codes. Reports count outcome matches,
call sequence matches, and cases meeting both checks. They also give actual
turns, tool calls, errors, and the caps reserved per suite. For a budget stop,
the case supplies `expected_stop` and omits `expected_final`.

```sh
suite=examples/inventory.tool-workflow-suite.json
ldp tool-workflow-evaluate "$episode" "$workflow" "$suite" inventory.report.json
ldp replay-tool-workflow-evaluation "$episode" "$workflow" "$suite" inventory.report.json
ldp tool-workflow-evaluate "$episode" examples/inventory.quote-only.workflow.json \
  "$suite" quote-only.report.json
ldp tool-workflow-evaluate-stage "$episode" "$workflow" "$suite" suite.checkpoint.json \
  --max-new-attempts 7
ldp tool-workflow-evaluate-stage "$episode" "$workflow" "$suite" suite.checkpoint.json \
  --resume --max-new-attempts 14
ldp replay-tool-workflow-evaluation-stage "$episode" "$workflow" "$suite" \
  suite.checkpoint.json --report inventory.recovered.report.json
```

The inventory suite contains two valid orders, an out-of-stock product, an
oversized quantity, an unknown product, and a product without a price. The
inventory workflow matches all six outcomes and call sequences with 15 tool
calls. The price-only baseline matches three outcomes with nine calls and
skips the required inventory checks. The suite checkpoint saves both completed
cases and the current case's attempts. A verified complete checkpoint produces
the same report as a single run.

### Bind a decision graph as a tool

A `graph` tool declares an `ldp.graph.v2` document, a selected `output`, and a
model-visible `description`. The model receives the description and the graph's
typed parameter names. LDP evaluates the graph locally and returns the selected
number, boolean, or string. Graph tools accept up to 128 nodes and 64 KiB of
graph JSON. Invalid arguments, evaluation errors, and oversized result strings
produce typed tool failures that count against the episode's budget.

```sh
ldp tool-run examples/quote.graph-tool.episode.json quote.trace.json \
  --fixture examples/quote.graph-tool.fixture.json
ldp replay-tools examples/quote.graph-tool.episode.json quote.trace.json
```

The quote graph computes a total of 39 for four units, a membership discount,
and local delivery. The trace binds the original graph declaration. Learning
from the quote binds the selected graph output, and recall rechecks the result
against that binding before inserting a historical example.

`tool-bind-graph` can attach a standalone or compiled graph to another episode.

```sh
ldp compile-modules examples/shared.modules.json score.graph.json
ldp tool-bind-graph examples/quote.graph-tool.episode.json score.graph.json with-score.episode.json \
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

`iter_tool_fixture_async` accepts the same `ToolFixtureProgress` documents as
`iter_tool_fixture`. It verifies saved attempts with local replay and uses the
async executor only for new attempts. The following example saves the first
catalog turn and verifies the resumed result.

```python
import asyncio
import json
from contextlib import aclosing
from pathlib import Path

from ldp.tooling import (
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
ldp tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-search-fixtures.json examples/catalog.tool-search.json search.json
ldp replay-tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-search-fixtures.json examples/catalog.tool-search.json search.json
```

Every branch owns its message history. The runner expands bounded fixture
replies and executes only the episode's local, side-effect-free tools. The score
adds declared edge scores and successful numeric results from configured reward
tools. Beam selection ranks by descending score and then lexical path. Reports
record candidate evaluations, prune decisions, and the chosen completed
transcript. Replay checks the entire report against the original inputs.

Use `ldp.tool-search.v3` with `strategy: "branch_and_bound"` to prioritize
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
ldp tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-bounded-search-fixtures.json examples/catalog.tool-bounded-search.json bounded.json
ldp replay-tool-search examples/catalog.tool-episode.json \
  examples/catalog.tool-bounded-search-fixtures.json examples/catalog.tool-bounded-search.json bounded.json
ldp tool-search examples/catalog.tool-episode.json \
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
ldp memory-learn catalog.memory.sqlite3 examples/catalog.tool-episode.json \
  catalog.trace.json examples/catalog.tool-feedback.json
ldp memory-search catalog.memory.sqlite3 examples/catalog.heldout.tool-episode.json
ldp tool-run examples/catalog.heldout.tool-episode.json heldout.trace.json \
  --memory catalog.memory.sqlite3 --fixture examples/catalog.heldout.tool-fixture.json
ldp replay-tools examples/catalog.heldout.tool-episode.json heldout.trace.json \
  --memory catalog.memory.sqlite3
```

The held-out fixture verifies three requests containing the retrieved example
and returns `The total is 96.` after two local tool calls. It uses 8 as the
quantity and looks up the current price. The historical example is the
six-kit quote for 72.

A feedback file uses `ldp.tool-feedback.v2`, a stable `id`, a finite `reward`
between -1 and 1, and an optional `expected_final` string. Positive feedback
with a reference answer requires an exact text match. `memory-learn` replays
the transcript before updating SQLite. It accepts completed episodes and stores
their original user text, final answer, successful tool calls and results, and
source hashes. Each demonstration can carry up to 64 ratings. Repeating the
same label is idempotent. Changing that label's content produces an error.
The store accepts up to 512 demonstrations of at most 64 KiB each.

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
`tool-run --fixture`. The table uses `ldp.tool-memory-embeddings.v1` with an
encoder `model` identifier, 1 to 128 `dimensions`, and up to 1,024 `vectors`.
Each row has `input_sha256` and a nonzero `vector` of signed integers from
−32,767 through 32,767. Generate each key with
`ldp.tooling.memory_input_fingerprint` on the ordered user messages, or hash
their compact ASCII JSON array. Use the same encoder and quantization for
history and queries. The command loads vectors from the table without invoking
an encoder.

```sh
ldp tool-run examples/catalog.heldout.tool-episode.json semantic.trace.json \
  --memory catalog.memory.sqlite3 --memory-embeddings examples/catalog.memory-embeddings.json \
  --fixture examples/catalog.heldout.tool-fixture.json
ldp replay-tools examples/catalog.heldout.tool-episode.json semantic.trace.json \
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
ldp tool-evaluate examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json baseline.report.json
ldp replay-tool-evaluation examples/catalog.training.tool-suite.json baseline.report.json \
  --fixtures examples/catalog.tool-reply-cache.json
ldp prompt-search examples/catalog.prompt-search.json examples/catalog.training.tool-suite.json \
  examples/catalog.holdout.tool-suite.json examples/catalog.tool-reply-cache.json search.report.json \
  --workers 2 --max-in-flight 4
ldp replay-prompt-search examples/catalog.prompt-search.json examples/catalog.training.tool-suite.json \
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

An `ldp.tool-suite.v2` document contains 1 to 32 cases with unique episode IDs.
Each case provides a tool episode and its expected final string. A match
requires completion and exact text equality. Use `expected_tools` to also
require an exact sequence of successful tool calls. A specified empty list
requires a conversation without tool calls. The report records model attempts,
model errors, dispatched tools, tool errors, and each stopping reason. Every
case contributes to the accuracy denominator, including exhausted budgets.

The `ldp.tool-reply-cache.v2` file maps effective episode hashes to fixture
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
ldp tool-evaluate-stage examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json evaluation.checkpoint.json
ldp tool-evaluate-stage examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json evaluation.checkpoint.json --resume
ldp replay-tool-evaluation-stage examples/catalog.training.tool-suite.json \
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
ldp prompt-optimize examples/catalog.prompt-utility.graph.json \
  examples/catalog.prompt-search.json examples/catalog.training.tool-suite.json \
  examples/catalog.holdout.tool-suite.json examples/catalog.tool-reply-cache.json objective.report.json
ldp replay-prompt-optimization examples/catalog.prompt-utility.graph.json \
  examples/catalog.prompt-search.json examples/catalog.training.tool-suite.json \
  examples/catalog.holdout.tool-suite.json examples/catalog.tool-reply-cache.json objective.report.json
```

The example rewards each exact match with 1 and charges 0.75 per tool call.
`use-catalog` matches both training cases and uses two calls per case, for
mean utility −0.5. The baseline has mean utility 0 and is selected under
this objective. The report contains conversations, case-level graph traces,
and eligibility decisions. Replay uses the original graph, suites, settings,
and reply cache to recompute the complete report.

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
ldp tool-evaluate examples/catalog.training.tool-suite.json \
  examples/catalog.tool-reply-cache.json history.json
ldp prompt-propose examples/catalog.prompt-repair.json examples/catalog.training.tool-suite.json \
  history.json examples/catalog.tool-reply-cache.json proposals.json
ldp prompt-repair examples/catalog.prompt-repair.json examples/catalog.training.tool-suite.json \
  history.json examples/catalog.tool-reply-cache.json examples/catalog.holdout.tool-suite.json \
  examples/catalog.prompt-repair-replies.json repair.json
ldp replay-prompt-repair examples/catalog.prompt-repair.json examples/catalog.training.tool-suite.json \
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

### Use a Chat Completions server

For a caller-selected server that supports text messages and function tools,
set the episode's `model` to a model served at the selected base URL.

```sh
ldp tool-run episode.json conversation.trace.json --base-url "$LDP_MODEL_BASE_URL" \
  --api-key-env LDP_MODEL_API_KEY
```

The transport appends `/chat/completions` to the explicit base URL and
requests a single non-streaming choice. It accepts HTTPS or plain HTTP on a
literal loopback IP address. `--api-key-env` reads only the named environment
variable and may be omitted for an unauthenticated server. Redirect responses
end the current attempt. The client leaves authorization headers and failure
bodies out of the transcript. The HTTP socket timeout defaults to 20 seconds. Each
request and response has a 512 KiB limit. The transport serializes text
messages, modern function calls, and associated tool results. [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat)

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

For a stochastic policy, parse the environment with
`PolicyEnvironment.from_dict(environment)` and construct
`CategoricalPolicy(graph, environment)`. Call `policy.objective(["gain"])`
for a return and gradient, or `policy.sample("example", seed=42)` followed by
`policy.verify(trace)` for replay. `optimize_policy(graph_declaration,
environment, settings)` returns the structured training report.

With PyTorch installed, import `TrainerSpec`, `PolicyTrainer`, and
`NeuralCheckpoint` from `ldp.neural`. Construct a trainer with
`PolicyTrainer(TrainerSpec.from_dict(settings), environments)`. Use
`trainer.fit(steps)` to update it, `trainer.evaluate()` to score it, and
`trainer.checkpoint().save(path)` to persist it. Pass a loaded checkpoint
as the trainer's `checkpoint` argument to continue training, or use
`checkpoint.actor()` and `evaluate_actor(actor, environments)` for evaluation.

Import `ToolEpisode`, `FixtureTransport`, `run_tool_episode`, and
`verify_tool_episode` from `ldp.tooling`. Parse the episode and fixture with
`from_dict`, pass them to `run_tool_episode`, then pass the episode and trace
to `verify_tool_episode`. A caller can inspect the immutable wire requests in
a custom model transport without changing the episode's local tool allowlist.

For a recorded episode that needs a durable pause point, use `ToolFixture`
and `iter_tool_fixture` from `ldp.tooling`. A checkpoint records the complete
prefix after each attempt, including errors that can be retried. Save its
`to_dict()` value as JSON and load it with `ToolFixtureProgress.from_dict`.
Resuming verifies the fixture, episode, optional memory selection, and every
saved attempt before advancing. This repeats earlier pure tool operations
locally to verify their results. A checkpoint with no stop reason can resume.
A completed checkpoint provides the existing `ToolTranscript` format.

```python
from ldp.tooling import ToolFixture, ToolFixtureProgress, iter_tool_fixture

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
`ldp.tooling.evaluation` to load the offline evaluation inputs. Call
`evaluate_tools(suite, fixtures)` for a baseline or
`search_tool_prompts(settings, training, holdout, fixtures)` to rank prompts.
Pass the report's serialized document to `verify_tool_evaluation` or
`verify_tool_prompt_search` with the corresponding input declarations.

## Version boundary

The pre-v2 Git archive preserves the original LDP and LMI packages and the replay-buffer work. LDP v2 replaces their Python APIs, command-line contract, and record formats. The neural backend optimizes dense actors for declarative finite environments. The tool runtime supports local declarative functions and the text/function subset of Chat Completions. Provider-specific adapters, rollout servers, language model training, and v1 trajectory conversion are outside the v2 implementation.

```sh
python -m pip install '.[test]'
python -m pytest
```

Original LDP research and code are credited to FutureHouse and contributors. [Citation](CITATION.cff) · [Apache-2.0 license](LICENSE)
