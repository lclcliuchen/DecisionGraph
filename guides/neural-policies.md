# Neural policy training and inference

Run the examples from the repository root. [Start here](../README.md)

## Train a neural policy

Install the optional PyTorch backend to replace the scalar policy graph with
a dense actor. It evaluates a batch of environment states in CPU float64.
The hidden layers use tanh and the final layer supplies one logit per action.

```sh
python -m pip install '.[neural]'
decisiongraph neural-train examples/service.neural.trainer.json actor.json \
  examples/service.policy.environment.json examples/service.neural.uncertain.json \
  --steps 80 --checkpoint-every 20
decisiongraph neural-evaluate actor.json examples/service.neural.uncertain.json
decisiongraph neural-sample actor.json examples/service.neural.uncertain.json neural.trace.jsonl \
  --seed 21 --count 10
decisiongraph replay-neural actor.json examples/service.neural.uncertain.json neural.trace.jsonl
```

On the two service environments, the example's mean expected return rises
from about -0.52125 to 1.16989 in 80 updates with seed 21. The two final returns
are about 1.39988 and 0.93991. These are exact finite-model expectations for the
declared environments in binary64 arithmetic.

### Features and training

The `decisiongraph.neural-trainer.v2` settings include an `decisiongraph.neural-actor.v2` declaration.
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

The `decisiongraph.neural-checkpoint.v2` JSON file records the dimensions and binary64
values of each parameter and Adam moment, the training environment identities,
and a SHA-256 checksum of the contents. Files are replaced atomically after
successful updates and evaluation. Use `--checkpoint-every` to save during
training, or omit it to save after all requested steps. For bit-for-bit
training comparison, keep the PyTorch build, CPU architecture, and thread
configuration fixed. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

`neural-sample` and `replay-neural` use the same seeded policy JSONL format as
scalar policies. The trace's `graph_sha256` identifies the actor architecture
and weights. Resume state and optimizer settings are kept in the checkpoint.
Use `replay-neural --expected-source-sha256` with the hash of the
original JSONL to verify its exact bytes along with the actor replay.

### Inspect recorded neural policy traces

Use `--neural` with the saved checkpoint and the environment passed to
`neural-sample`. Corpus commands restore the actor and freeze its CPU
float64 action probabilities using the same path as neural replay.

```sh
python -m decisiongraph.policy_trace_corpus inspect actor.json examples/service.neural.uncertain.json \
  neural.trace.jsonl --neural
python -m decisiongraph.policy_trace_corpus select actor.json examples/service.neural.uncertain.json \
  neural.trace.jsonl neural.selected.jsonl --neural --min-seed 21 --max-seed 23
decisiongraph replay-neural actor.json examples/service.neural.uncertain.json neural.selected.jsonl
python -m decisiongraph.policy_trace_corpus explain actor.json examples/service.neural.uncertain.json \
  neural.trace.jsonl --neural --episode episode-1 --step 1
```

Inspection reports starting seeds, returns, terminations, and the selected
trace hash. Explanation retains the requested episode during full source
verification, including for a masked rollout domain. It compares the sampled
action with the available first actions when the actor follows its fixed
policy through the remaining horizon.
[Standalone trace options](stochastic-policies.md#inspect-standalone-policy-traces).

### Train from the actor's own rollouts

`neural-policy-train` samples from a frozen actor for each training minibatch.
The manifest declares the trainer, training and holdout environments, epochs,
repetitions, and a rollout step cap. Per-state `available_actions` may restrict
the actor's choices. Empty action masks are invalid.

```sh
decisiongraph neural-policy-train examples/service.neural-on-policy.json policy.sqlite3 run.json --max-new-jobs 7
decisiongraph neural-policy-train examples/service.neural-on-policy.json policy.sqlite3 run.json --actor actor.json
decisiongraph replay-neural-policy-train examples/service.neural-on-policy.json run.json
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
decisiongraph neural-policy-train examples/service.neural-value-baseline.json centered.sqlite3 centered.report.json \
  --max-new-jobs 7
decisiongraph neural-policy-train examples/service.neural-value-baseline.json centered.sqlite3 centered.report.json \
  --actor centered.actor.json
decisiongraph replay-neural-policy-train examples/service.neural-value-baseline.json centered.report.json
```

The training environment in this example adds 1,000 to either initial action.
The centered update uses the difference between the observed trajectory and
the behavior policy's expected return. With seed 21, the frozen actor's
held-out expected return rises from about 0.685 to 1.307 in eight updates.

### Inspect masked holdout traces

For a trained holdout cohort, extract the exact domain from its manifest and
its traces from the report. The saved actor from the completed run binds this
cohort. Baseline and training traces can have different frozen actor identities.

```sh
episode_id=$(python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("examples/service.neural-on-policy.json").read_bytes())
report = json.loads(Path("run.json").read_bytes())
holdout = manifest["holdout"][0]
Path("holdout.domain.json").write_text(json.dumps(holdout["domain"]), encoding="utf-8")
traces = [
    row["trace"] for row in report["observations"]
    if (row["split"], row["policy"], row["environment"])
    == ("holdout", "trained", holdout["id"])
]
Path("holdout.trace.jsonl").write_text(
    "".join(json.dumps(trace) + "\n" for trace in traces), encoding="utf-8"
)
print(traces[0]["id"])
PY
)
python -m decisiongraph.policy_trace_corpus inspect actor.json holdout.domain.json \
  holdout.trace.jsonl --neural-domain
python -m decisiongraph.policy_trace_corpus select actor.json holdout.domain.json \
  holdout.trace.jsonl holdout.selected.jsonl --neural-domain --unique-seeds
python -m decisiongraph.policy_trace_corpus explain actor.json holdout.domain.json \
  holdout.trace.jsonl --neural-domain --episode "$episode_id"
```

Receipts include the canonical `domain_sha256`. Each restricted trace binds
its actor, environment, and action availability. Explanation compares legal
first actions, including those with an action probability rounded to zero,
under the original masked policy for the rest of the horizon.

For `policy_trace_corpus compare --neural-domain`, both actors are bound
to the supplied domain before either trace file is replayed. The baseline
records are paired with candidate records as the candidate file is read.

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
decisiongraph neural-policy-train rollout-reuse.json reuse.sqlite3 reuse.report.json --max-new-jobs 3
decisiongraph neural-policy-train rollout-reuse.json reuse.sqlite3 reuse.report.json
decisiongraph replay-neural-policy-train rollout-reuse.json reuse.report.json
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
decisiongraph policy-train examples/service.policy-training.json scalar.sqlite3 scalar.report.json --paired-holdout
decisiongraph replay-policy-train examples/service.policy-training.json scalar.report.json --paired-holdout
decisiongraph replay-neural-policy-train rollout-reuse.json reuse.report.json --paired-holdout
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
decisiongraph neural-train examples/service.neural.trainer.json behavior.json \
  examples/service.replay.environment.json --steps 1
decisiongraph neural-sample behavior.json examples/service.replay.environment.json \
  behavior.trace.jsonl --count 16 --seed 20
decisiongraph replay-buffer-init replay.sqlite3 --capacity 16
decisiongraph replay-buffer-add replay.sqlite3 behavior.json \
  examples/service.replay.environment.json behavior.trace.jsonl
decisiongraph replay-buffer-status replay.sqlite3
decisiongraph neural-replay-train examples/service.neural.trainer.json replay.sqlite3 \
  offline.json examples/service.replay.environment.json --steps 8 --priority-alpha 0.6
decisiongraph neural-replay-evaluate offline.json examples/service.replay.environment.json
decisiongraph neural-replay-train examples/service.neural.trainer.json replay.sqlite3 \
  resumed.json examples/service.replay.environment.json --steps 4 --resume offline.json
```

The local SQLite buffer retains the newest entries up to its declared
capacity. Actor fingerprint, environment fingerprint and seed identify an
experience. An append commits as a single transaction. The buffer keeps the
behavior checkpoints needed to verify retained trajectories again before
training. Behavior policies must assign positive probability to each action
of the recorded environment.

Python callers can ingest a local JSONL file with
`buffer.append_file(behavior_checkpoint, environment, path)`. The Python
method defaults to a 64 MiB source limit. The `replay-buffer-add` command
streams the full file using the same 64 MiB limit for each JSONL record.
Both check the final source revision within the append transaction.
Late parser, replay, or source changes roll back the inserts and evictions
made by that append.

An append checks episode ID uniqueness across the entire source, including
records already evicted from the buffer during that transaction. It keeps
up to 4,096 entries or 1 MiB of encoded ID bytes in memory. Larger imports
use a temporary SQLite index removed after successful or failed ingestion.

Pass `--expected-source-sha256` to `replay-buffer-add` or
`expected_source_sha256=...` to `append_file` when importing an exact
source revision. The comparison uses the raw JSONL bytes, including
whitespace and line endings. A SHA-256 mismatch rolls back the same
transaction, including inserts that were already verified and written.

Replay updates maximize a discounted return estimate. Each logged reward
is weighted by the product of the target-to-behavior action probabilities
through that step. With a positive `--priority-alpha`, a partial batch favors
episodes whose recorded return differs more from their behavior policy's
expected return. A uniform portion of sampling preserves coverage of every
entry. Training corrects each sampled episode by its selection probability.
Replay training uses a zero `entropy_weight` setting.

An `decisiongraph.neural-replay-checkpoint.v2` records the buffer fingerprint, sampler
configuration and optimizer state. Resume requires the same ordered buffer
snapshot and environment identities. A resumed run inherits the saved
priority setting unless given the same value explicitly. Sampling is
derived from the saved update count, so a split run reproduces the sequence
of minibatches. `neural-replay-evaluate` calculates exact rewards for the
specified finite environments.

### Estimate a frozen target from behavior traces

Use the behavior checkpoint and JSONL from the preceding example. Train a
second checkpoint as the target, then estimate its returns from the recorded
behavior episodes and save a report that can be replayed.

```sh
decisiongraph neural-train examples/service.neural.trainer.json target.json \
  examples/service.replay.environment.json --steps 1 --resume behavior.json
python -m decisiongraph.neural_off_policy estimate behavior.json target.json \
  examples/service.replay.environment.json behavior.trace.jsonl \
  examples/service.off-policy.json neural.off-policy.json
python -m decisiongraph.neural_off_policy verify behavior.json target.json \
  examples/service.replay.environment.json behavior.trace.jsonl \
  examples/service.off-policy.json neural.off-policy.json
```

Both commands restore the frozen actors in CPU float64 and replay every
behavior trajectory. The report includes ordinary and per-decision importance
estimates, their normalized counterparts, effective sample size, and a scan
of the target's reachable actions. Settings bound the data and support scan.
When `model_reference` is enabled, the report also computes the target's exact
expected return in the declared finite environment. Each starting seed occurs
once in an accepted source.

Replay checks the behavior trace's opened file revision and its path at the
end of the read. If either changes while the episode records are verified,
the command stops before writing an estimate. This applies to importance
sampling and working-model estimates.

Both `estimate` and `verify` accept `--expected-source-sha256` for the raw
behavior JSONL. A mismatch stops the command before it prints or replaces
a report. The raw hash includes whitespace and line endings. The saved
report's dataset hash binds the canonical replayed episodes.

For masked traces, pass the extracted rollout domain as the environment
argument with `--behavior-domain`. Both checkpoints use that domain by
default. Supply a separate `--target-domain` JSON file to evaluate a revised
action mask in the same environment. The CLI prints both domain fingerprints.
If a reachable target action has zero behavior probability, the estimates
receive `missing_policy_support` and the report records the state and action.

Add `--support-witness` to `estimate` or `verify` to trace a route to a
structural support gap. The command finds the earliest unsupported decision
and selects the most probable target path through that action at that depth.
The preceding actions have positive probability under both policies,
and each transition identifies its outcome and probability. Step numbers
start at zero. The witness reports the log probability of the prefix and
of the prefix including the final action.

This route comes from the declared policy and environment model. Its
transitions may be absent from the recorded trajectories. The command's JSON
summary includes `support_witness` when requested. It is null if the behavior
policy supports every reachable target action.

### Correct a neural estimate with a working model

Add `--working-model` and supply doubly robust settings to use a separate
finite model. It shares the logged environment's initial state, state inputs,
actions, horizon, and discount. Rewards and transitions can differ. This
example shifts the model reward for allocating at the initial state.

```sh
python - <<'PY'
import json
from pathlib import Path

model = json.loads(Path("examples/service.replay.environment.json").read_bytes())
model["states"][model["initial"]]["actions"]["allocate"]["reward"] += 0.5
Path("neural.working-model.json").write_text(json.dumps(model), encoding="utf-8")
PY
python -m decisiongraph.neural_off_policy estimate behavior.json target.json \
  examples/service.replay.environment.json behavior.trace.jsonl \
  examples/service.doubly-robust.json neural.dr.json --working-model neural.working-model.json
python -m decisiongraph.neural_off_policy verify behavior.json target.json \
  examples/service.replay.environment.json behavior.trace.jsonl \
  examples/service.doubly-robust.json neural.dr.json --working-model neural.working-model.json
```

The report records the working model's expected return and adds a correction
from the logged rewards and transitions weighted by each policy ratio
prefix. `model_reference` separately evaluates the target's exact return
under the declared logging environment. Verification binds the working model,
both checkpoint identities, and the replayed behavior traces.

### Refresh replay priorities from the current actor

Use an existing verified experience buffer and a trainer configuration.

```sh
decisiongraph neural-adaptive-replay-train examples/service.neural.trainer.json \
  examples/service.adaptive-replay.json replay.sqlite3 adaptive.json \
  examples/service.replay.environment.json --steps 8
decisiongraph neural-adaptive-replay-evaluate adaptive.json examples/service.replay.environment.json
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
decisiongraph neural-conservative-replay-train examples/service.neural.trainer.json \
  examples/service.adaptive-replay.json examples/service.conservative-replay.json \
  replay.sqlite3 conservative.json examples/service.replay.environment.json --steps 8
decisiongraph neural-conservative-replay-evaluate conservative.json examples/service.replay.shifted-holdout.json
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

Load an `ImitationDataset` from a `decisiongraph.neural-demonstrations.v2` document. Each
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
Calls waiting for capacity get their turns in arrival order. An encoded matrix
at the front waits for its full row count before later calls can enter. A timeout
or cancellation removes the waiting call and releases its turn.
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

`drain()` waits for accepted work to become idle. Use `drain(admitted_only=True)`
to wait through the last row admitted when that call starts. All rows of an
admitted matrix are part of that prefix, including rows queued for a later
forward. Later producers can continue to submit requests while the caller waits.
`close()` stops admission and flushes the queue. `close(drain=False)` rejects
undelivered requests and waits for any native forward in progress.
`stats()` reports request outcomes, peak pending
rows, batch sizes and native forward calls, including retries to isolate errors.
Set `track_timing=True` to read `batch_timing()`. It counts dispatches by reason
and reports mean and maximum queue wait per dispatched row and service time per
finished batch. Service time includes the executor handoff. The counters retain
no individual inputs or timestamps.
