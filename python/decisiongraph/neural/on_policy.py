"""Resumable score-function training for local neural decision policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
from torch.func import functional_call

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, fields
from decisiongraph.policy import PolicyDistribution
from decisiongraph.policy_batch import (
    PolicyBatchObservation,
    _collect,
    _Job,
    _metrics,
    _seed,
    _verify_job,
)
from decisiongraph.policy_batch_checkpoint import MAX_BATCH_EPISODES, PolicyBatchCheckpoint
from decisiongraph.policy_pairing import PairedHoldoutReturns, pair_holdout_returns
from decisiongraph.policy_records import PolicyEpisode
from decisiongraph.values import FormatError, number

from .actor import NeuralActor, _masked_action_logits
from .checkpoint import NeuralCheckpoint
from .on_policy_math import _rollout_credits, _sampled_objective
from .on_policy_plan import NeuralOnPolicyManifest, PreparedDomain
from .rollout_reuse import ClippedRolloutMetrics, _ClippedBatch
from .training import PolicyTrainer

_REPORT_SCHEMA = "decisiongraph.neural-on-policy-report.v2"


def _append_wave(
    jobs: list[_Job],
    manifest: NeuralOnPolicyManifest,
    phase: str,
    batch: int,
    names: tuple[str, ...],
    policies: tuple[str, ...],
    prefix: str,
) -> None:
    seed_split = f"neural-training:{batch}" if phase == "training" else "neural-holdout"
    for policy in policies:
        for replicate in range(manifest.repetitions):
            for name in names:
                ordinal = len(jobs)
                last = (
                    replicate == manifest.repetitions - 1
                    and name == names[-1]
                    and policy == policies[-1]
                )
                jobs.append(
                    _Job(
                        ordinal,
                        f"{prefix}-{ordinal}",
                        phase,
                        batch,
                        last,
                        policy,
                        name,
                        replicate,
                        _seed(manifest.spec.seed, seed_split, name, replicate),
                    )
                )


def _plan(manifest: NeuralOnPolicyManifest) -> tuple[_Job, ...]:
    jobs: list[_Job] = []
    prefix = manifest.fingerprint[:16]
    batch, size = 0, manifest.spec.batch_size
    for epoch in range(manifest.epochs):
        order = tuple(
            sorted(
                manifest.training,
                key=lambda name: (
                    document_hash([
                        manifest.spec.seed,
                        "neural-minibatch-order",
                        epoch,
                        name,
                    ]),
                    name,
                ),
            )
        )
        for block in range(0, len(order), size):
            _append_wave(
                jobs,
                manifest,
                "training",
                batch,
                order[block : block + size],
                ("current",),
                prefix,
            )
            batch += 1
    _append_wave(
        jobs,
        manifest,
        "holdout",
        0,
        tuple(manifest.holdout),
        ("baseline", "trained"),
        prefix,
    )
    return tuple(jobs)


@dataclass(frozen=True, slots=True)
class NeuralOnPolicyUpdate:
    step: int
    behavior_fingerprint: str
    updated_fingerprint: str
    episodes: int
    mean_return: float
    surrogate: float
    reuse_iteration: int | None = None
    clipping: ClippedRolloutMetrics | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "step": self.step,
            "behavior_actor_sha256": self.behavior_fingerprint,
            "updated_actor_sha256": self.updated_fingerprint,
            "episodes": self.episodes,
            "mean_discounted_return": self.mean_return,
            "sampled_surrogate": self.surrogate,
        }
        if self.clipping is not None:
            result["rollout_reuse"] = {
                "iteration": self.reuse_iteration,
                **self.clipping.to_dict(),
            }
        return result


@dataclass(frozen=True, slots=True)
class NeuralOnPolicyReport:
    manifest: NeuralOnPolicyManifest
    observations: tuple[PolicyBatchObservation, ...]
    updates: tuple[NeuralOnPolicyUpdate, ...]
    actor_checkpoint: NeuralCheckpoint
    exact_holdout: tuple[dict[str, object], ...]
    complete: bool

    def _paired_holdout(self) -> tuple[PairedHoldoutReturns, ...]:
        exact_returns = None
        if self.complete:
            values = {
                (row["environment"], row["policy"]): number(
                    row["expected_return"], "exact holdout return"
                )
                for row in self.exact_holdout
            }
            exact_returns = {
                name: (values[name, "baseline"], values[name, "trained"])
                for name in self.manifest.holdout
            }
        return pair_holdout_returns(
            self.observations,
            self.manifest.holdout,
            self.manifest.repetitions,
            exact_returns=exact_returns,
        )

    def summary(
        self,
        *,
        include_reuse_diagnostics: bool = False,
        include_holdout_pairs: bool = False,
    ) -> dict[str, object]:
        result: dict[str, object] = {
            "complete": self.complete,
            "updates": len(self.updates),
            "committed_episodes": len(self.observations),
            "observed_steps": sum(len(item.trace.steps) for item in self.observations),
            "reserved_episodes": self.manifest.reserved_episodes,
            "reserved_steps": self.manifest.reserved_steps,
            "holdout": [
                item.to_dict() for item in _metrics(self.observations, "holdout")
            ],
            "exact_holdout": list(self.exact_holdout),
        }
        settings = self.manifest.rollout_reuse
        if settings is not None:
            result["reserved_updates"] = self.manifest.reserved_updates
            if include_reuse_diagnostics:
                metrics = [
                    item.clipping for item in self.updates if item.clipping is not None
                ]
                decisions = sum(item.decisions for item in metrics)
                clipped = sum(item.clipped for item in metrics)
                result["rollout_reuse"] = {
                    **settings.to_dict(),
                    "decisions": decisions,
                    "clipped": clipped,
                    "clip_fraction": clipped / decisions if decisions else None,
                    "min_log_ratio": min(
                        (item.min_log_ratio for item in metrics), default=None
                    ),
                    "max_log_ratio": max(
                        (item.max_log_ratio for item in metrics), default=None
                    ),
                }
        if include_holdout_pairs:
            result["paired_holdout"] = [row.to_dict() for row in self._paired_holdout()]
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "manifest_sha256": self.manifest.fingerprint,
            "bindings": self.manifest.bindings(),
            "summary": self.summary(),
            "observations": [item.to_dict() for item in self.observations],
            "updates": [item.to_dict() for item in self.updates],
            "checkpoint": self.actor_checkpoint.to_dict(),
        }


class _NeuralOnPolicyRun:
    def __init__(self, manifest: NeuralOnPolicyManifest):
        manifest.validate()
        self.manifest = manifest
        self.jobs = _plan(manifest)
        self._ends = {
            (job.split, job.batch): job.ordinal + 1
            for job in self.jobs
            if job.batch_end
        }
        self.trainer = PolicyTrainer(
            manifest.spec, [item.environment for item in manifest.training.values()]
        )
        self.domains = {
            name: PreparedDomain.compile(item, manifest.spec.actor)
            for name, item in (*manifest.training.items(), *manifest.holdout.items())
        }
        self.baseline = NeuralActor(manifest.spec.actor, seed=manifest.spec.seed)
        self._policies: dict[tuple[str, str], PolicyDistribution] = {}
        self.observations: list[PolicyBatchObservation] = []
        self.updates: list[NeuralOnPolicyUpdate] = []
        self._batch_start = 0

    def _actor(self, policy: str) -> NeuralActor:
        return self.baseline if policy == "baseline" else self.trainer.actor

    def policy(self, job: _Job) -> PolicyDistribution:
        key = (job.environment, job.policy)
        if key not in self._policies:
            self._policies[key] = self.domains[job.environment].distribution(
                self._actor(job.policy)
            )
        return self._policies[key]

    def pending(self) -> tuple[_Job, ...]:
        offset = len(self.observations)
        if offset == len(self.jobs):
            return ()
        job = self.jobs[offset]
        return self.jobs[offset : self._ends[job.split, job.batch]]

    def _validate_weights(
        self, weights: Mapping[str, torch.Tensor]
    ) -> Mapping[str, torch.Tensor]:
        parameters = dict(weights)
        for name in self.manifest.training:
            domain = self.domains[name]
            logits = functional_call(
                self.trainer.actor, parameters, (domain.batch.features,)
            )
            _masked_action_logits(logits, domain.available)
        return weights

    def _update(self) -> None:
        batch = self.observations[self._batch_start :]
        before = self.trainer.actor.fingerprint
        samples = [(item.job.environment, item.trace) for item in batch]
        baselines = None
        if self.manifest.value_baseline:
            policies = {item.job.environment: self.policy(item.job) for item in batch}
            baselines = {
                name: policy._value_table() for name, policy in policies.items()
            }
        actor = self.trainer.actor
        credit_batches = _rollout_credits(
            actor, self.domains, samples, baseline_values=baselines
        )
        mean_return = mean(trace.discounted_return for _, trace in samples)
        settings = self.manifest.rollout_reuse
        reuse = (
            None
            if settings is None
            else _ClippedBatch.freeze(actor, credit_batches, settings.clip_ratio)
        )
        steps = 1 if settings is None else settings.updates
        for iteration in range(1, steps + 1):
            if reuse is None:
                clipping = None
                surrogate = self.trainer._train_step(
                    lambda: _sampled_objective(actor, credit_batches),
                    select_weights=self._validate_weights,
                )
            else:
                with torch.enable_grad():
                    objective, clipping = reuse.objective(actor)
                surrogate = self.trainer._train_step(
                    objective, select_weights=self._validate_weights
                )
            self.updates.append(
                NeuralOnPolicyUpdate(
                    self.trainer.completed_steps,
                    before,
                    actor.fingerprint,
                    len(samples),
                    mean_return,
                    surrogate,
                    iteration if clipping is not None else None,
                    clipping,
                )
            )
        self._batch_start = len(self.observations)
        self._policies.clear()

    def accept(self, job: _Job, trace: PolicyEpisode) -> None:
        self.observations.append(PolicyBatchObservation(job, trace))
        if job.split == "training" and job.batch_end:
            self._update()

    def restore(self, traces: tuple[PolicyEpisode, ...]) -> None:
        for trace in traces:
            if not (pending := self.pending()):
                raise ReplayMismatchError(
                    "neural on-policy checkpoint contains episodes beyond its plan"
                )
            job = pending[0]
            _verify_job(self.policy(job), job, trace)
            self.accept(job, trace)

    def report(self) -> NeuralOnPolicyReport:
        complete = not self.pending()
        exact = (
            tuple(
                {
                    "policy": policy,
                    "environment": name,
                    "expected_return": self.domains[name].expected_return(
                        self._actor(policy)
                    ),
                }
                for policy in ("baseline", "trained")
                for name in self.manifest.holdout
            )
            if complete
            else ()
        )
        return NeuralOnPolicyReport(
            self.manifest,
            tuple(self.observations),
            tuple(self.updates),
            self.trainer.checkpoint(),
            exact,
            complete,
        )


def run_neural_on_policy_training(
    manifest: NeuralOnPolicyManifest,
    checkpoint: str | Path,
    *,
    workers: int = 1,
    max_in_flight: int | None = None,
    max_new_jobs: int = MAX_BATCH_EPISODES,
) -> NeuralOnPolicyReport:
    """Resume a verified rollout prefix before committing new neural experience."""
    campaign = _NeuralOnPolicyRun(manifest)
    _collect(
        campaign,
        PolicyBatchCheckpoint(checkpoint, manifest.fingerprint),
        workers=workers,
        max_in_flight=max_in_flight,
        max_new_jobs=max_new_jobs,
        verify_live=True,
    )
    return campaign.report()


def verify_neural_on_policy_training(
    manifest: NeuralOnPolicyManifest, raw: object
) -> NeuralOnPolicyReport:
    """Rebuild exact updates and the frozen holdout from a reported episode prefix."""
    document = fields(
        raw,
        "neural on-policy report",
        required={
            "schema",
            "manifest_sha256",
            "bindings",
            "summary",
            "observations",
            "updates",
            "checkpoint",
        },
    )
    if (
        document["schema"] != _REPORT_SCHEMA
        or document["manifest_sha256"] != manifest.fingerprint
    ):
        raise ReplayMismatchError(
            "neural on-policy report has a different manifest identity"
        )
    rows = document["observations"]
    if not isinstance(rows, list) or len(rows) > manifest.reserved_episodes:
        raise FormatError(
            "neural on-policy report observations exceed the reserved episode count"
        )
    traces = tuple(
        PolicyEpisode.from_dict(
            fields(
                row,
                "neural on-policy observation",
                required={
                    "ordinal",
                    "split",
                    "batch",
                    "policy",
                    "environment",
                    "replicate",
                    "seed",
                    "trace",
                },
            )["trace"]
        )
        for row in rows
    )
    campaign = _NeuralOnPolicyRun(manifest)
    campaign.restore(traces)
    report = campaign.report()
    if document_hash(document) != document_hash(report.to_dict()):
        raise ReplayMismatchError(
            "neural on-policy report differs from its deterministic replay"
        )
    return report
