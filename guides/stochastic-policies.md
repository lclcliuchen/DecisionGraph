# Stochastic policies and decision environments

Run the examples from the repository root. [Start here](../README.md)

## Train a stochastic policy

Each output of a policy graph is the numeric logit for an action. A local
environment provides typed graph inputs for each state and declares the rewards
and next states for every action. Softmax turns the logits for a state into
action probabilities.

```sh
decisiongraph policy-evaluate examples/service.policy.graph.json \
  examples/service.policy.environment.json --parameter gain --parameter bias
decisiongraph policy-optimize examples/service.policy.graph.json \
  examples/service.policy.environment.json examples/service.policy.optimizer.json > service.fit.json
python -c 'import json, sys; json.dump(json.load(sys.stdin)["graph"], sys.stdout)' \
  < service.fit.json > service.trained.json
decisiongraph policy-sample service.trained.json examples/service.policy.environment.json \
  service.trace.jsonl --seed 42 --count 10
decisiongraph replay-policy service.trained.json examples/service.policy.environment.json service.trace.jsonl
```

The service example starts with an expected discounted reward of -0.3.
Sixty accepted updates raise it to about 1.382 on the declared environment.
The exported graph can run in `policy-evaluate`, `policy-sample`, or the
ordinary `run` command with suitable cases.

### Optimize in a KL trust region

```sh
decisiongraph policy-trust-region examples/service.policy.graph.json examples/service.policy.environment.json \
  examples/service.policy.trust-region.json service.trust.json
decisiongraph replay-policy-trust-region examples/service.policy.graph.json examples/service.policy.environment.json \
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

The `decisiongraph.policy-environment.v2` document declares an initial state, a horizon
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

An `decisiongraph.policy-optimizer.v2` document names the trainable literals and gives a
positive learning rate, 1 to 1,000 iterations, and an optional nonnegative
`gradient_tolerance` (default `1e-12`). Gradient ascent halves the step size
up to 15 times when an update is invalid or fails to improve the objective.
The report contains both fingerprints, the baseline, every accepted update,
the stopping reason, and the selected graph. An iteration limit or a
stationary point can end the search before a global optimum.

### Sample and replay

`policy-sample` writes 1 to 4,096 episodes atomically, using consecutive
unsigned 64-bit seeds starting at `--seed`. It samples actions in alphabetical
order and outcomes in declaration order. Each `decisiongraph.policy-trace.v2` JSONL record
stores the graph and environment fingerprints, seed, sampled actions and
outcomes, their draws and probabilities, the transitions, and the discounted
return. `replay-policy` recomputes the trajectory and checks each recorded
value. A sampled return describes one path. Optimization uses the value
table over the entire model of the environment.

`replay-policy` checks the input file's identity and revision after
reading all episodes. Supply `--expected-source-sha256` to verify a
previously recorded hash of the raw JSONL. Each record supports up to
64 MiB excluding its LF or CRLF line ending. The source must resolve to
a regular file.

### Inspect standalone policy traces

Use the graph and environment that produced a `policy-sample` JSONL file.
The trace corpus verifies every episode, reports repeated starting seeds,
and shows the distribution of returns and sampled actions. Keep the first
matching episode per starting seed with `--unique-seeds`.

```sh
decisiongraph policy-sample examples/service.policy.graph.json examples/service.policy.environment.json \
  sampled-service.trace.jsonl --seed 0 --count 10
python -m decisiongraph.policy_trace_corpus inspect examples/service.policy.graph.json \
  examples/service.policy.environment.json sampled-service.trace.jsonl
python -m decisiongraph.policy_trace_corpus select examples/service.policy.graph.json \
  examples/service.policy.environment.json sampled-service.trace.jsonl low-return.trace.jsonl \
  --max-return 0 --unique-seeds
decisiongraph replay-policy examples/service.policy.graph.json examples/service.policy.environment.json \
  low-return.trace.jsonl
```

The audit includes the source JSONL SHA-256 and a deterministic SHA-256
for the selection. Run `inspect` with the same filters and seed option to
compute the export hash before writing a file. Inspection tallies statistics
and hashes selected episodes during replay. Episode IDs must be unique
within the source. Repeated seeds with distinct episode IDs are valid and
appear in the diagnostics. The same inclusive seed and return limits,
terminal or horizon rules, and state-action predicates apply as in batch
inspection below.

File-based replay verifies and hashes each JSONL record. The source hash
includes whitespace and line endings.
`select` writes canonical JSONL to a temporary file in the destination
directory during replay. It publishes the selection after checking the
entire source, file identity, and any requested digest. Replay accepts up
to 4,096 records and 32 MiB of source bytes.

Pass the previously recorded `source_trace_sha256` to
`--expected-source-sha256` to require the same raw bytes on a later run.
Changing LF to CRLF or adding JSON whitespace changes this hash, even when
the selected canonical episodes are identical. A mismatch stops the
command before emitting a report or replacing an existing selection.
`compare` applies this option to the baseline and accepts
`--expected-candidate-source-sha256` for the candidate. Python's
`PolicyTraceCorpus.from_file` and `from_payload` take the matching
`expected_source_sha256` keyword.

### Explain one sampled decision

```sh
python -m decisiongraph.policy_trace_corpus explain examples/service.policy.graph.json \
  examples/service.policy.environment.json sampled-service.trace.jsonl \
  --episode episode-1 --step 1
```

The command retains the requested episode as it replays the entire source
and checks the file's identity and requested digest. For the requested visit, it
computes the exact expected discounted return for each available first
action, averaging over its outcomes and following the original policy for
the rest of the configured horizon. The action gap compares the chosen
action with the best first action. The advantage compares it with the
policy's expected return at the same state. This expectation averages the
action values using the policy's action probabilities.

The realized branch value conditions on the sampled outcome and again
uses the policy to compute the remaining expected return. Its delta from
the chosen action value measures the effect of seeing that outcome. The
observed step separately records the reward, outcome and random draws, and
the report includes the source and episode fingerprints. Omit `--step` to
explain every visited step. At the horizon the action value includes only
the immediate reward. A candidate value outside binary64 range is null,
and the best action and gap are left undefined for that decision.

### Compare recorded visits with model coverage

```sh
python -m decisiongraph.policy_trace_corpus coverage examples/service.policy.graph.json \
  examples/service.policy.environment.json sampled-service.trace.jsonl
python -m decisiongraph.policy_trace_corpus coverage examples/service.policy.graph.json \
  examples/service.policy.environment.json sampled-service.trace.jsonl --state request
```

Coverage follows the frozen policy's action and transition probabilities
from the initial state. It stops on a terminal outcome or at the declared
horizon. Each decision visit contributes one count, including revisits to
the same state, regardless of reward or discount. The final outcome also counts.
The horizon cutoff records a final outcome that still has a successor.

Each row reports the expected count per episode, total recorded count, and
recorded count per included episode. Terminal and cutoff counts each have a
maximum of one per episode. A legal action with a positive policy probability
at a reachable state is `unobserved` when the corpus recorded no visits to it.
The report separately identifies unavailable mask arms, zero-probability
legal actions, and states without a supported path within the horizon.
Expected counts use binary64. A reachable path's mass can round to zero.

The command tallies visits during full-source replay and checks the requested
digest before printing. By default, it counts the first record for each
starting seed. Use `--include-repeated-seeds` to count repeated
records as written. `--state` limits displayed rows and uses the same full
corpus and policy for the totals. A report supports up to 16,384 action and
outcome rows. These counts describe the supplied seeds and declared model.
Use `--neural` or `--neural-domain` for the corresponding [neural inputs](neural-policies.md).

### Measure modeled return spread

```sh
python -m decisiongraph.policy_moments examples/service.policy.graph.json \
  examples/service.policy.environment.json
```

Use `--neural` with a neural checkpoint and policy environment. Use
`--neural-domain` with a neural checkpoint and a rollout domain that declares
available actions. Both flags use the same policy binding as trace replay.

The Python API returns the same numeric report.

```python
from pathlib import Path

from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import decode
from decisiongraph.policy import CategoricalPolicy, PolicyEnvironment
from decisiongraph.policy_moments import policy_return_moments

environment = PolicyEnvironment.from_dict(
    decode(Path("examples/service.policy.environment.json").read_bytes())
)
policy = CategoricalPolicy(
    DecisionGraph.load("examples/service.policy.graph.json"), environment
)
print(policy_return_moments(policy).to_dict())
```

The result gives the mean, population variance, and standard deviation of
one discounted return under the supplied policy and environment. An outcome
with no successor contributes its immediate reward, as does the final
outcome at the horizon. Action probabilities and hidden transition weights
both contribute to the spread. The same API accepts a frozen neural
`PolicyDistribution`, including one with unavailable actions set to zero.

The calculation combines conditional variances and squared deviations
with decimal working precision, then rounds the reported numbers to
binary64. A finite standard deviation can appear even when a small
variance rounds to zero. A mean or variance outside the finite binary64
range raises an evaluation error.

`max_transition_terms` bounds the number of supported outcomes evaluated
across reachable state and step pairs. The default and maximum are
1,000,000. A zero discount restricts the calculation to the initial reward.
The report includes the policy and environment fingerprints and the
actual number of evaluated terms.

### Inspect exact return probabilities

```sh
python -m decisiongraph.policy_return_distribution examples/service.policy.graph.json \
  examples/service.policy.environment.json --at-or-below 0 --lower-tail 1/4
```

Use `policy_return_distribution(policy)` from
`decisiongraph.policy_return_distribution` when individual return probabilities
matter. The report's ordered `atoms` pair each possible discounted return
with its probability. Python exposes both as `Fraction` values.
`report.to_dict()` uses rational strings such as `"3/4"` and `"1"`
so another process can reconstruct them exactly.

`--at-or-below` measures the cumulative probability through the given
return. `--lower-tail` gives the return quantile and the mean of the
requested lowest probability mass. The quantile is the first return
that reaches that mass. If the boundary atom straddles the requested
mass, the mean includes only the required fraction of the atom.
For example, a 10% lower tail takes half of a 20% atom at the lowest
return. The Python methods `probability_at_or_below` and `lower_tail`
perform the same calculations. CLI arguments accept integers, decimals,
and fractions. Use `--neural` or `--neural-domain` for frozen actors.

The calculation uses the stored binary64 rewards, discount, and
probabilities as exact ratios. Action and outcome rows are normalized
before computing joint mass. Paths with the same state and exact partial
return share a frontier entry. Completed returns combine across all
terminal outcomes and horizon cutoffs. A zero discount uses just the
first reward.

`max_atoms` caps the combined number of active state-and-return pairs and
completed returns in a layer, up to 4,096. `max_expansions` caps evaluated
outcomes across those pairs, up to 262,144. A numerator or denominator
larger than 4,096 bits also raises a format error. Use the moments API for
models whose exact support exceeds these limits.

### Bound a return probability on a grid

```sh
python -m decisiongraph.policy_risk_bounds examples/service.policy.graph.json \
  examples/service.policy.environment.json --grid-step 1/8 --threshold 0 --threshold 1/2
```

Each threshold receives its own report. With a single threshold the command
emits that report directly. Use `--threshold=-1/2` for a negative fraction.
Use `--neural` or `--neural-domain` to bind
the same calculation to a local actor checkpoint and its environment.

```python
from fractions import Fraction

from decisiongraph.policy_risk_bounds import bound_return_cdf

report = bound_return_cdf(policy, 0, grid_step=Fraction(1, 4))
print(report.to_dict())
```

The grid produces lower and upper bounds on the probability of a return
at or below the threshold. Each discounted reward rounds down for the
lower endpoint and up for the upper endpoint. Equal interval endpoints at
the same state share a frontier entry. The bounds keep exact path weights
and count a trajectory when its upper endpoint is at or below
the threshold. A lower endpoint strictly above
the threshold counts as known above. The remaining probability is unresolved
because its interval spans the threshold.

Use a finer grid to shrink the rounding intervals. Halving the step gives
nested intervals, although the finer grid may need more frontier entries.
`max_atoms` limits the active state-and-interval pairs in one layer, and
`max_expansions` limits the evaluated outcomes. The returned numbers
describe the supplied finite model and its discount and horizon.

`bound_return_cdf_many(policy, thresholds, grid_step=...)` computes the
same bounds for up to 256 thresholds in one traversal. Results follow
the supplied order, including repeated thresholds. Each result reports
the same count of shared outcome expansions.

### Compare two standalone trace files

Sample the original graph over the seeds used above for `service.trace.jsonl`.
Supply each policy with its own trace file and use the same environment.

```sh
decisiongraph policy-sample examples/service.policy.graph.json examples/service.policy.environment.json \
  baseline.service.trace.jsonl --seed 42 --count 10
python -m decisiongraph.policy_trace_corpus compare examples/service.policy.graph.json \
  examples/service.policy.environment.json baseline.service.trace.jsonl \
  service.trained.json service.trace.jsonl
```

The command replays both complete files before reporting a result. It retains
the first baseline episode for each seed until paired, and records pair summaries
as it replays the candidate file. It lists duplicate IDs and unmatched seeds.
Each pair records both returns,
their difference, and the first changed state, action, outcome, or path
length. The mean uses the matched pairs. With at least two pairs, the
standard error is the sample standard deviation of the differences divided
by the square root of the pair count. Empty overlap leaves both statistics
null. Overflowing differences preserve both recorded returns and leave the
difference and aggregate statistics null.

Use `--neural` for two frozen checkpoints or `--neural-domain` to bind both
checkpoints to an on-policy rollout domain with action masks. Each trace then
has to match its own actor and the shared domain.

### Collect and resume policy batches

Use `policy-batch` to compare fixed graph policies on seeded training
rollouts and then evaluate the winner on separate holdout environments.
The `decisiongraph.policy-batch.v2` manifest declares ordered policy graphs, named
training and holdout environments, a root seed, repetitions, batch size,
and a total trajectory-step budget. The first policy is the baseline.
Give training and holdout environments distinct names and fingerprints.

```sh
decisiongraph policy-batch examples/service.policy-batch.json service.batch.sqlite3 service.batch.json \
  --max-new-jobs 7
decisiongraph policy-batch examples/service.policy-batch.json service.batch.sqlite3 service.batch.json \
  --workers 2 --max-in-flight 4
decisiongraph replay-policy-batch examples/service.policy-batch.json service.batch.json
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

### Inspect and export verified rollouts

Run the corpus commands on a saved policy batch and its original manifest.
The inspector replays every saved trajectory before filtering and reports
whether the batch is complete. It groups selected episodes by split, policy,
and environment, with discounted return statistics, termination counts,
action counts, and the minimum probability of a sampled action.

```sh
python -m decisiongraph.policy_corpus inspect examples/service.policy-batch.json service.batch.json \
  --split holdout --policy baseline --environment weekend
python -m decisiongraph.policy_corpus select examples/service.policy-batch.json service.batch.json \
  weekend.selection.json --split holdout --policy baseline --environment weekend \
  --termination terminal --state waiting --action defer --max-return 0
python -m decisiongraph.policy_corpus export examples/service.policy-batch.json service.batch.json \
  weekend.selection.json weekend.trace.jsonl
```

The complete service fixture selects one baseline episode in which the
policy deferred while waiting and returned −0.6. Seed and return bounds are
inclusive. When supplied together, `--state`, `--action`, and
`--max-action-probability` apply to the same visited decision. `terminal`
means the final observed transition ended the episode. `horizon` means the
episode used its full step allowance and still had a successor state.

The selection receipt binds the filters and selected episode identities to
the canonical manifest and report hashes. A resumed run with additional
observations produces a different report hash. Export reconstructs the
selection before writing the original trace records as JSONL. Select a
single graph and environment to use the output with `replay-policy`.
For the example, extract the matching graph and environment from the batch
manifest and verify the exported trace.

```sh
python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("examples/service.policy-batch.json").read_text())
graph = next(item["graph"] for item in manifest["policies"] if item["id"] == "baseline")
environment = next(item["environment"] for item in manifest["holdout"] if item["id"] == "weekend")
Path("weekend.graph.json").write_text(json.dumps(graph))
Path("weekend.environment.json").write_text(json.dumps(environment))
PY
decisiongraph replay-policy weekend.graph.json weekend.environment.json weekend.trace.jsonl
```

### Compare named policies on matched rollouts

```sh
python -m decisiongraph.policy_corpus compare examples/service.policy-batch.json service.batch.json \
  --split holdout --baseline baseline --candidate load-aware --environment weekend
```

The comparison pairs policies by environment, replicate, and starting seed
within the requested split. Each environment reports its observed pairs,
unmatched episodes, return changes, and the standard error of the mean
paired change when at least two changes are available. The service holdout
has three improvements and one tie, for a mean change of 0.9.

Open a pair to see the trace IDs and the first different state, action, or
sampled outcome. The corresponding step records show both sampled decisions,
including probabilities and rewards. Matching trajectories have a null
`first_divergence` value. Starting seeds match even when later actions use
different outcome draws.

An incomplete batch reports the pairs already observed. Until the winner is
frozen, a nonbaseline holdout policy's scheduling status is null. Once the
winner is known, only the baseline and winner are scheduled for holdout, so
other requested policies have zero expected holdout pairs. A return change
that exceeds the binary64 range is counted and represented by null. The
comparison retains its improved or regressed classification and leaves the
aggregate change and standard error undefined for that environment.

### Compare policies across separate batches

`compare-runs` independently replays both batches. It pairs episodes with
the same split, environment name, environment fingerprint, and starting
seed. A policy name can occur in both runs with a different graph. The
comparison records each graph fingerprint and both source report hashes.

```sh
python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("examples/service.policy-batch.json").read_text())
manifest["policies"][0]["graph"] = manifest["policies"][1]["graph"]
manifest["repetitions"] = 3
Path("service.updated.manifest.json").write_text(json.dumps(manifest))
PY
decisiongraph policy-batch service.updated.manifest.json service.updated.sqlite3 service.updated.batch.json
python -m decisiongraph.policy_corpus compare-runs \
  examples/service.policy-batch.json service.batch.json \
  service.updated.manifest.json service.updated.batch.json \
  --split holdout --baseline baseline --candidate baseline --environment weekend
```

This example pairs three weekend seeds and lists the fourth seed only on the
baseline side. The report distinguishes expected pairs from observed pairs
and gives each cohort's planned and observed episode counts. Expected pairs
use the overlap of the manifest-generated seeds. When a holdout schedule is
still undecided, its expected count and any unresolved overlap are null.
If an environment changes under the same name, the report still gives the
observed seed overlap and listing of unmatched episodes. The changed
environment produces zero pairs.

### Train graph literals on seeded rollouts

`policy-train` uses the current graph to sample a fresh training batch at
each epoch, then updates named numeric literals using the sampled
reward-to-go gradient. The `decisiongraph.policy-training.v2` manifest includes a graph,
parameters, disjoint training and holdout environments, a seed, epochs,
repetitions, a step budget, and a learning rate. Set `value_baseline` to use
the current policy's action-independent state value to reduce gradient
variance. The optional `max_gradient_norm` caps the applied update.

```sh
decisiongraph policy-train examples/service.policy-training.json service.train.sqlite3 service.train.json \
  --max-new-jobs 5
decisiongraph policy-train examples/service.policy-training.json service.train.sqlite3 service.train.json \
  --workers 2
decisiongraph replay-policy-train examples/service.policy-training.json service.train.json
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
decisiongraph policy-sample examples/service.policy.graph.json examples/service.neural.uncertain.json \
  behavior.jsonl --count 256 --seed 50
decisiongraph policy-off-policy examples/service.policy.graph.json examples/service.off-policy.target.graph.json \
  examples/service.neural.uncertain.json behavior.jsonl examples/service.off-policy.json off-policy.json
decisiongraph replay-policy-off-policy examples/service.policy.graph.json examples/service.off-policy.target.graph.json \
  examples/service.neural.uncertain.json behavior.jsonl examples/service.off-policy.json off-policy.json
```

The report includes ordinary, per-decision, and normalized importance-weighted
estimates, along with effective sample sizes and support diagnostics. Episodes
that end early contribute zero future rewards while retaining their last
prefix weight for normalization. A structural support gap makes the estimates
unavailable. An empty empirical weight makes the normalized estimate undefined.
Enable `model_reference` for a separately computed exact-return reference.

Both scalar estimators stream the behavior JSONL and check the opened file's
revision and path identity after replay. A source change during replay stops
evaluation before replacing the report. Each raw record can occupy up to
64 MiB excluding its line ending. The 64 MiB aggregate estimator limit
counts canonical episode encodings, so JSON whitespace does not change the
seal of a valid report.

All four commands accept `--expected-source-sha256` to require a specific
raw behavior log. The raw hash includes JSON whitespace and line endings.
The command checks it before writing a sealed report or confirming replay.

### Correct a working model with observed residuals

```sh
decisiongraph policy-doubly-robust examples/service.policy.graph.json examples/service.off-policy.target.graph.json \
  examples/service.neural.uncertain.json examples/service.doubly-robust.model.json \
  behavior.jsonl examples/service.doubly-robust.json doubly-robust.json
decisiongraph replay-policy-doubly-robust examples/service.policy.graph.json examples/service.off-policy.target.graph.json \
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
decisiongraph policy-search examples/service.policy.environment.json \
  examples/service.policy.search.json service.search.json
decisiongraph replay-policy-search examples/service.policy.environment.json \
  examples/service.policy.search.json service.search.json
decisiongraph policy-search examples/service.policy.environment.json \
  examples/service.policy.narrow-search.json service.narrow-search.json
```

Width two finds `allocate`, then `defer`, for expected return 1.4. Width one
retains the stronger immediate prefix `defer`, then chooses `allocate` for
0.8. Beam pruning can discard an action sequence with a better later return.

An `decisiongraph.policy-search.v2` document gives a beam `width` from 1 to 128,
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
decisiongraph policy-solve examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json
decisiongraph replay-policy-solve examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json
```

The weighted service example chooses `allocate` first. At the next step it
chooses `defer` if the observed state is `served` and `allocate` if it is
`waiting`. The resulting expected return is 0.94. On the same environment,
the best fixed action sequence returns 0.8.

An `decisiongraph.adaptive-policy.v2` document sets `max_depth`, `max_state_steps`,
and `max_transition_terms`. Depth is capped at the environment's horizon.
The solver visits each reachable state and step once, pooling repeated
arrivals. It includes transitions under every eligible action, with at most
16,384 state-step pairs and 1,000,000 outcome terms. Exceeding a configured
budget raises an error before the value calculations.

Use an optional `"available_actions": {"request": ["allocate"], "waiting": ["defer"]}`
in the settings to restrict the eligible actions at named states. Each list
must contain distinct declared actions. Unlisted states use all actions.
Reachability and solver budgets follow the eligible transitions, and the
settings fingerprint binds the action sets.

To restrict one decision step, use
`"available_actions_by_step": {"1": {"waiting": ["allocate"]}}`.
The keys are zero-based steps within the solved horizon. Each step mask
must be a subset of the state's available actions. Other states and steps
inherit the state mask, or all declared actions when none is specified.

The report records each eligible action's expected return, probability of termination,
and probability of reaching the horizon with a live state. The score uses
immediate rewards through termination or the horizon. Alphabetical action
order resolves ties in `comparison_value`, the decimal value used to choose
an action. A SHA-256 seal binds the policy and its inputs. Replay checks the
seal and recomputes the decisions. From Python, use `solve_adaptive_policy`
and `verify_adaptive_policy` in `decisiongraph.adaptive`, then call `policy.action(state,
step)` with an observed state and zero-based step.

`AdaptiveRolloutPolicy(environment, settings, saved_report)` from
`decisiongraph.adaptive_rollouts` validates a saved plan before using it.
`policy.sample("trial-1", seed=18)` then executes the selected actions
at their observed states and steps, sampling weighted outcomes with the
seeded trace format. `policy.verify(episode)` recomputes the draws, actions,
and return. In these traces, `graph_sha256` contains the verified plan's
seal. The run stops at a terminal outcome or the solved depth, including
the final reward in either case.

After saving the adaptive report, record or replay trajectories from the
same environment and settings.

```sh
python -m decisiongraph.adaptive_rollouts sample examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json service.adaptive.trace.jsonl \
  --seed 10 --count 8
python -m decisiongraph.adaptive_rollouts verify examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json service.adaptive.trace.jsonl
```

The sampler accepts consecutive unsigned 64-bit seeds and writes up to
4,096 episodes. Verification supports the same episode count and accepts
`--expected-source-sha256` for the raw JSONL.

To compare two saved plans, run
`python -m decisiongraph.adaptive_rollouts compare ENV BASE_SETTINGS BASE_REPORT BASE_TRACE CANDIDATE_SETTINGS CANDIDATE_REPORT CANDIDATE_TRACE`.
The plans must verify against the same environment and have the same
effective horizon. Each trace is replayed with its own plan and eligible
actions. The comparison pairs the first episode for each shared seed,
reports repeated and unmatched seeds, and measures candidate minus
baseline return. It retains the first baseline episode per seed and records
comparison rows as it replays the candidate file. Pass `--expected-source-sha256` and
`--expected-candidate-source-sha256` to pin the two original files.

Append `--report comparison.json` to save the comparison atomically. Run
`verify-comparison` with the same seven paths and `--report comparison.json`
to check it. Verification checks the report seal, pins both raw JSONL
digests, recomputes each plan, and repeats the pairing and return
calculation. Both commands print the comparison JSON.

Use `adaptive_action_divergence(baseline, candidate)` from
`decisiongraph.adaptive_divergence` to measure where two verified plans first select
different actions under the same environment and horizon. The calculation
shares each modeled outcome while the actions agree and stops that path at
its first different action. The report assigns exact probability mass to
each resulting state and step. It also records the mass reaching a terminal
outcome or the horizon while both plans continue to choose the same actions.
These three categories account for the entire modeled episode.

The audit uses rational weights from normalized binary64 transition
probabilities, including events absent from a trace sample. It requires at
most 16,384 state steps and 1,000,000 transition terms. The caller can lower
either limit. Rational mass is limited to 4,096 bits per numerator and
denominator, and first-difference row JSON is limited to 16 MiB.

Starting from `service.adaptive.json`, restrict `waiting` to `defer` at
step 1 and audit the difference.

```sh
python - <<'PY'
import json
from pathlib import Path

settings = json.loads(Path("examples/service.policy.adaptive.json").read_bytes())
settings["available_actions_by_step"] = {"1": {"waiting": ["defer"]}}
Path("service.scheduled.settings.json").write_text(json.dumps(settings) + "\n", encoding="utf-8")
PY
decisiongraph policy-solve examples/service.neural.uncertain.json \
  service.scheduled.settings.json service.scheduled.json
python -m decisiongraph.adaptive_divergence examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json --report divergence.json
python -m decisiongraph.adaptive_divergence examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json --verify-report divergence.json
```

`--verify-report` recomputes the divergence, including both sealed plans,
and checks the saved report. Both commands print the computed result.
`--max-state-steps` and `--max-transition-terms` set lower limits for the
comparison.

Use `adaptive_reward_bounds(baseline, candidate, reward_radius=...)` from
`decisiongraph.adaptive_reward_bounds` to measure how bounded reward changes affect the
return difference between two verified plans. Each plan keeps its selected
actions and transition probabilities over the common horizon. A reward field
is one environment state, action, and outcome ordinal. The same field uses one
reward adjustment across all steps and both plans. Different fields may vary
independently within the supplied radius.

The comparison sums the discounted probability of visiting each field for
each plan. Its coefficient is the candidate's sum minus the baseline's sum.
A shared field cancels when both sums are equal. The exact expected change
interval uses the nominal gap and the radius times the sum of absolute
coefficients. A nonnegative lower endpoint certifies that the candidate's
expected return stays at least as high throughout those reward intervals.

The audit allows up to 32,768 state steps and 2,000,000 transition terms
across the two plans. It limits accumulated reward fields to 16,384 and
coefficient row JSON to 16 MiB. Rational numerators and denominators can each
use up to 4,096 bits.

The service plans above can be compared with a reward radius of 1/2.

```sh
python -m decisiongraph.adaptive_reward_bounds examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json --reward-radius 1/2 --report reward-bounds.json
python -m decisiongraph.adaptive_reward_bounds examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json --reward-radius 1/2 --verify-report reward-bounds.json
```

Replay checks both verified plans and the supplied reward radius, then
recomputes the coefficients and bounds before accepting the report.

Use `--reward-intervals` when a field has its own additive lower and upper
reward changes. Each field takes its specified interval. Fields absent from
the document continue to use the supplied radius. Endpoints are exact
fraction strings, and outcome ordinals start at zero. The report binds all
declared intervals, including those for fields where both plans have the
same discounted visit count.

```sh
cat > service.reward-intervals.json <<'JSON'
{
  "schema": "decisiongraph.reward-change-intervals.v2",
  "intervals": [
    {"state": "waiting", "action": "defer", "outcome": 0, "lower": "0", "upper": "1/4"}
  ]
}
JSON
python -m decisiongraph.adaptive_reward_bounds examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json --reward-radius 1/2 \
  --reward-intervals service.reward-intervals.json --report service.reward-intervals-report.json
python -m decisiongraph.adaptive_reward_bounds examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json --reward-radius 1/2 \
  --reward-intervals service.reward-intervals.json --verify-report service.reward-intervals-report.json
```

Apply `--total-reward-budget` to cap the sum of absolute changes across all
reward fields. An interval that excludes zero uses budget for its smallest
permitted change, including when the field has no visit difference. The
calculation spends the remaining budget within the intervals in decreasing
order of absolute visit coefficient. Equal coefficients use state, action,
and outcome order. The report includes a feasible reward assignment for each
endpoint. Replay recomputes both assignments with the supplied budget.

```sh
python -m decisiongraph.adaptive_reward_bounds examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json --reward-radius 1/2 \
  --reward-intervals service.reward-intervals.json --total-reward-budget 1/4
```

For several uncertainty settings on the same pair, pass a sequence of
`RewardBoundQuery` values to `adaptive_reward_bounds_many` in
`decisiongraph.adaptive_reward_bounds`. The function computes discounted visit
coefficients once. Its `queries` list follows input order, including
repeated settings. The common fields include the nominal change and
discounted visit coefficients. A group supports up to 64 queries and
16 MiB of query rows. Errors in a query identify its one-based position.

The standalone command accepts the same requests in a local JSON file.
Each query declares `reward_radius` and can include `total_reward_budget`
or an embedded `decisiongraph.reward-change-intervals.v2` document under `reward_intervals`.

```sh
cat > service.reward-queries.json <<'JSON'
{
  "schema": "decisiongraph.adaptive-reward-queries.v2",
  "queries": [
    {"reward_radius": "0"},
    {"reward_radius": "1/2", "total_reward_budget": "1/4"},
    {"reward_radius": "0"}
  ]
}
JSON
python -m decisiongraph.adaptive_reward_bounds examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json \
  --queries service.reward-queries.json --report service.reward-queries-report.json
python -m decisiongraph.adaptive_reward_bounds examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json \
  service.scheduled.settings.json service.scheduled.json \
  --queries service.reward-queries.json --verify-report service.reward-queries-report.json
```

Use `python -m decisiongraph.adaptive_rollouts explain ENV SETTINGS REPORT TRACE --episode episode-1 --step 0`
to inspect one decision after replaying the entire trace file. The command
keeps the requested episode while verifying the rest of the file and
checking the source identity. Steps are zero-based.
The action values and their gaps come from the verified plan. The observed
outcome's value combines its immediate reward with the discounted plan
value at its successor. The successor contributes zero for terminal
outcomes and for the final step. The outcome deviation is that outcome's
value minus the chosen action's modeled value. These fields use decimal
strings from the plan's arithmetic.

Use `audit_adaptive_rollouts(policy, trace_path)` from `decisiongraph.adaptive_coverage`
to compare observed visits with the plan's predicted visits at each state
and step. The report covers the selected action and its outcomes for every
decision in the plan. `reachable` marks a decision with positive modeled
mass. A reachable decision can have zero recorded visits. Terminal
outcomes at the final step count as terminations. The remaining live mass
is the horizon cutoff.

The report uses exact fractions of normalized binary64 transition
probabilities for modeled visits per episode. The audit tallies visits one
episode at a time and returns a result after checking the entire file.
It replays every episode and counts the first episode per seed by default.
Set `include_repeated_seeds=True` to count all episodes. Supply
`expected_source_sha256` to require the original JSONL bytes. The audit
limits selected-outcome rows to 16,384, cumulative decision row JSON to
16 MiB, and fraction numerators and denominators to 4,096 bits.

The same audit is available from the command line after sampling a plan.

```sh
python -m decisiongraph.adaptive_coverage examples/service.neural.uncertain.json \
  examples/service.policy.adaptive.json service.adaptive.json service.adaptive.trace.jsonl
```

Pass `--expected-source-sha256` to require a raw trace digest,
`--include-repeated-seeds` to count every verified trace, or `--max-outcomes`
to lower the selected-outcome limit. The command prints the audit after
replaying the entire trace file and checking the requested digest.

Pass the verified `AdaptiveRolloutPolicy` to
`policy_return_distribution` to inspect the exact return probabilities
and lower tail of the plan. The calculation follows its selected action
at each state and step and uses its solved depth.
The same adaptive policy can be passed to `bound_return_cdf` or
`bound_return_cdf_many` to bound probabilities on a grid.

The return analysis commands also accept a sealed report as the policy input
when you supply its settings.

```sh
python -m decisiongraph.policy_moments service.adaptive.json \
  examples/service.neural.uncertain.json --adaptive-settings examples/service.policy.adaptive.json
python -m decisiongraph.policy_return_distribution service.adaptive.json \
  examples/service.neural.uncertain.json --adaptive-settings examples/service.policy.adaptive.json \
  --at-or-below 0 --lower-tail 1/4
python -m decisiongraph.policy_risk_bounds service.adaptive.json \
  examples/service.neural.uncertain.json --adaptive-settings examples/service.policy.adaptive.json \
  --grid-step 1/8 --threshold 0
```
