"""Replayable on-policy training for typed graph literals."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from types import MappingProxyType
from typing import Any

from .decision import DecisionGraph, EvaluationError
from .experiment import ReplayMismatch
from .formats import decode, document_hash, encode, fields
from .gradients import LiteralGradient
from .policy import CategoricalPolicy, PolicyEnvironment
from .policy_batch import (
    _MAX_ENVIRONMENTS,
    _MAX_GRAPH_EVALUATION_CELLS,
    _MAX_STEPS,
    BatchEvent,
    PolicyBatchObservation,
    _assets,
    _collect,
    _distinct_environments,
    _Job,
    _metrics,
    _seed,
    _verify_job,
)
from .policy_batch_checkpoint import MAX_BATCH_EPISODES, PolicyBatchCheckpoint
from .policy_optimizer import _with_literals
from .policy_pairing import pair_holdout_returns
from .policy_records import MAX_POLICY_SEED, PolicyEpisode
from .policy_training_math import clip_gradient, sampled_gradient
from .values import FormatError, Kind, identifier, integer, number

_MANIFEST_SCHEMA = "decisiongraph.policy-training.v2"
_REPORT_SCHEMA = "decisiongraph.policy-training-report.v2"
_MAX_PARAMETERS = 32
_MAX_ACTIONS = 32
_VALIDITY_TRIES = 8


@dataclass(frozen=True, slots=True)
class PolicyTrainingManifest:
    graph: DecisionGraph
    graph_document: bytes
    parameters: tuple[str, ...]
    training: Mapping[str, PolicyEnvironment]
    holdout: Mapping[str, PolicyEnvironment]
    seed: int
    epochs: int
    repetitions: int
    max_total_steps: int
    learning_rate: float
    max_gradient_norm: float
    value_baseline: bool

    @classmethod
    def from_dict(cls, raw: object) -> PolicyTrainingManifest:
        data = fields(
            raw,
            "policy training manifest",
            required={
                "schema",
                "graph",
                "parameters",
                "training",
                "holdout",
                "seed",
                "epochs",
                "repetitions",
                "max_total_steps",
                "learning_rate",
            },
            optional={"max_gradient_norm", "value_baseline"},
        )
        if data["schema"] != _MANIFEST_SCHEMA:
            raise FormatError(f"policy training schema must be {_MANIFEST_SCHEMA!r}")
        parameters = data["parameters"]
        if (
            not isinstance(parameters, list)
            or not 1 <= len(parameters) <= _MAX_PARAMETERS
        ):
            raise FormatError(
                f"policy training requires 1 to {_MAX_PARAMETERS} parameters"
            )
        rate = number(data["learning_rate"], "policy training learning rate")
        clip = number(
            data.get("max_gradient_norm", 10), "policy training max_gradient_norm"
        )
        if rate <= 0 or clip <= 0:
            raise FormatError(
                "policy training learning rate and gradient norm limit must be positive"
            )
        baseline = data.get("value_baseline", False)
        if not isinstance(baseline, bool):
            raise FormatError("policy training value_baseline must be a boolean")
        result = cls(
            DecisionGraph.from_dict(data["graph"]),
            encode(data["graph"]).encode("ascii"),
            tuple(
                sorted(identifier(name, "training parameter ID") for name in parameters)
            ),
            _assets(
                data["training"],
                "environment",
                _MAX_ENVIRONMENTS,
                PolicyEnvironment.from_dict,
            ),
            _assets(
                data["holdout"],
                "environment",
                _MAX_ENVIRONMENTS,
                PolicyEnvironment.from_dict,
            ),
            integer(data["seed"], "policy training seed", 0, MAX_POLICY_SEED),
            integer(data["epochs"], "policy training epochs", 1, 64),
            integer(data["repetitions"], "policy training repetitions", 1, 64),
            integer(
                data["max_total_steps"],
                "policy training max_total_steps",
                1,
                _MAX_STEPS,
            ),
            rate,
            clip,
            baseline,
        )
        result._validate()
        return result

    def _validate(self) -> None:
        environments = _distinct_environments(self.training, self.holdout)
        LiteralGradient(self.graph, self.parameters)
        if len(self.graph.output_kinds) > _MAX_ACTIONS or any(
            kind is not Kind.NUMBER for kind in self.graph.output_kinds.values()
        ):
            raise FormatError(
                f"policy training requires up to {_MAX_ACTIONS} numeric action logits"
            )
        if any(
            set(self.graph.output_kinds) != set(environment.actions)
            for environment in environments
        ):
            raise FormatError(
                "policy training graph outputs must match every environment's actions"
            )
        if self.reserved_episodes > MAX_BATCH_EPISODES:
            raise FormatError(
                f"policy training reserves more than {MAX_BATCH_EPISODES} episodes"
            )
        if self.reserved_steps > self.max_total_steps:
            raise FormatError(
                f"policy training reserves {self.reserved_steps} steps beyond its declared budget"
            )
        cells = len(self.graph._nodes) * (
            self.epochs
            * (_VALIDITY_TRIES + 1)
            * sum(len(item.states) for item in self.training.values())
            + 2 * sum(len(item.states) for item in self.holdout.values())
        )
        if self.value_baseline:
            cells += self.epochs * sum(
                environment.horizon
                * sum(
                    len(edges)
                    for state in environment.states.values()
                    for edges in state.actions.values()
                )
                for environment in self.training.values()
            )
        if cells > _MAX_GRAPH_EVALUATION_CELLS:
            raise FormatError(
                f"policy training evaluation exceeds {_MAX_GRAPH_EVALUATION_CELLS:,} cells"
            )

    @property
    def epoch_size(self) -> int:
        return len(self.training) * self.repetitions

    @property
    def reserved_episodes(self) -> int:
        return self.epochs * self.epoch_size + 2 * len(self.holdout) * self.repetitions

    @property
    def reserved_steps(self) -> int:
        return self.repetitions * (
            self.epochs * sum(item.horizon for item in self.training.values())
            + 2 * sum(item.horizon for item in self.holdout.values())
        )

    def bindings(self) -> dict[str, object]:
        return {
            "schema": _MANIFEST_SCHEMA,
            "graph_sha256": self.graph.fingerprint,
            "parameters": list(self.parameters),
            "training": [
                {"id": name, "environment_sha256": env.fingerprint}
                for name, env in self.training.items()
            ],
            "holdout": [
                {"id": name, "environment_sha256": env.fingerprint}
                for name, env in self.holdout.items()
            ],
            "seed": self.seed,
            "epochs": self.epochs,
            "repetitions": self.repetitions,
            "max_total_steps": self.max_total_steps,
            "learning_rate": self.learning_rate,
            "max_gradient_norm": self.max_gradient_norm,
            "value_baseline": self.value_baseline,
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.bindings())


def _training_jobs(manifest: PolicyTrainingManifest) -> tuple[_Job, ...]:
    names = tuple(manifest.training)
    prefix = manifest.fingerprint[:16]
    jobs: list[_Job] = []
    for epoch in range(manifest.epochs):
        for replicate in range(manifest.repetitions):
            for environment in names:
                ordinal = len(jobs)
                last = (
                    replicate == manifest.repetitions - 1 and environment == names[-1]
                )
                jobs.append(
                    _Job(
                        ordinal,
                        f"{prefix}-{ordinal}",
                        "training",
                        epoch,
                        last,
                        "current",
                        environment,
                        replicate,
                        _seed(
                            manifest.seed, f"training:{epoch}", environment, replicate
                        ),
                    )
                )
    return tuple(jobs)


def _holdout_jobs(manifest: PolicyTrainingManifest, offset: int) -> tuple[_Job, ...]:
    names = tuple(manifest.holdout)
    prefix = manifest.fingerprint[:16]
    jobs: list[_Job] = []
    for policy in ("baseline", "trained"):
        for replicate in range(manifest.repetitions):
            for environment in names:
                ordinal = offset + len(jobs)
                last = (
                    policy == "trained"
                    and replicate == manifest.repetitions - 1
                    and environment == names[-1]
                )
                jobs.append(
                    _Job(
                        ordinal,
                        f"{prefix}-{ordinal}",
                        "holdout",
                        0,
                        last,
                        policy,
                        environment,
                        replicate,
                        _seed(manifest.seed, "holdout", environment, replicate),
                    )
                )
    return tuple(jobs)


@dataclass(frozen=True, slots=True)
class TrainingUpdate:
    epoch: int
    before: str
    after: str
    parameters: Mapping[str, float]
    gradient: Mapping[str, float]
    applied_gradient: Mapping[str, float]
    gradient_norm: float
    sample_mean: float
    step_size: float | None
    status: str

    def to_dict(self) -> dict[str, object]:
        return {
            "epoch": self.epoch,
            "before_graph_sha256": self.before,
            "after_graph_sha256": self.after,
            "parameters": dict(self.parameters),
            "gradient": dict(self.gradient),
            "applied_gradient": dict(self.applied_gradient),
            "gradient_norm": self.gradient_norm,
            "sample_mean": self.sample_mean,
            "step_size": self.step_size,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class PolicyTrainingReport:
    manifest: PolicyTrainingManifest
    observations: tuple[PolicyBatchObservation, ...]
    updates: tuple[TrainingUpdate, ...]
    events: tuple[BatchEvent, ...]
    graph: dict[str, Any]
    graph_fingerprint: str
    complete: bool

    def summary(self, *, include_holdout_pairs: bool = False) -> dict[str, object]:
        result: dict[str, object] = {
            "complete": self.complete,
            "committed_episodes": len(self.observations),
            "reserved_episodes": self.manifest.reserved_episodes,
            "reserved_steps": self.manifest.reserved_steps,
            "trained_epochs": len(self.updates),
            "graph_sha256": self.graph_fingerprint,
            "holdout": [
                metric.to_dict() for metric in _metrics(self.observations, "holdout")
            ],
        }
        if include_holdout_pairs:
            result["paired_holdout"] = [
                row.to_dict()
                for row in pair_holdout_returns(
                    self.observations, self.manifest.holdout, self.manifest.repetitions
                )
            ]
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "manifest_sha256": self.manifest.fingerprint,
            "bindings": self.manifest.bindings(),
            "summary": self.summary(),
            "observations": [item.to_dict() for item in self.observations],
            "updates": [update.to_dict() for update in self.updates],
            "events": [event.to_dict() for event in self.events],
            "graph": self.graph,
        }


class _TrainingRun:
    def __init__(self, manifest: PolicyTrainingManifest):
        self.manifest = manifest
        self.training = _training_jobs(manifest)
        self.holdout = _holdout_jobs(manifest, len(self.training))
        seeds = {
            (job.split, job.batch, job.environment, job.replicate): job.seed
            for job in (*self.training, *self.holdout)
        }
        if len(seeds) != len(set(seeds.values())):
            raise FormatError(
                "policy training replicate seeds collide; choose a different root seed"
            )
        self.graph = manifest.graph
        self.graph_document: dict[str, Any] = decode(manifest.graph_document)
        self.compiled: dict[tuple[str, str], CategoricalPolicy] = {}
        self.observations: list[PolicyBatchObservation] = []
        self.updates: list[TrainingUpdate] = []
        self.events = [BatchEvent("phase_started", "training", 0)]

    def pending(self) -> tuple[_Job, ...]:
        count = len(self.observations)
        if count < len(self.training):
            end = (count // self.manifest.epoch_size + 1) * self.manifest.epoch_size
            return self.training[count:end]
        return self.holdout[count - len(self.training) :]

    def policy(self, job: _Job) -> CategoricalPolicy:
        key = (job.policy, job.environment)
        if key not in self.compiled:
            group = (
                self.manifest.training
                if job.split == "training"
                else self.manifest.holdout
            )
            graph = self.manifest.graph if job.policy == "baseline" else self.graph
            self.compiled[key] = CategoricalPolicy(graph, group[job.environment])
        return self.compiled[key]

    def _propose(
        self, literals: Mapping[str, float], gradient: Mapping[str, float]
    ) -> tuple[Mapping[str, float], float | None, str]:
        if not any(gradient.values()):
            return literals, None, "stationary"
        rate = self.manifest.learning_rate
        for _ in range(_VALIDITY_TRIES):
            updated = {
                name: value + rate * gradient[name] for name, value in literals.items()
            }
            if updated == literals:
                return literals, None, "stationary"
            if all(math.isfinite(value) for value in updated.values()):
                candidate = _with_literals(self.graph_document, updated)
                graph = DecisionGraph.from_dict(candidate)
                try:
                    checked = {
                        ("current", name): CategoricalPolicy(graph, environment)
                        for name, environment in self.manifest.training.items()
                    }
                except EvaluationError:
                    pass
                else:
                    self.graph_document, self.graph, self.compiled = (
                        candidate,
                        graph,
                        checked,
                    )
                    return MappingProxyType(updated), rate, "updated"
            rate /= 2
        return literals, None, "invalid_step"

    def _update(self, job: _Job) -> None:
        batch = self.observations[-self.manifest.epoch_size :]
        before = self.graph.fingerprint
        literals = LiteralGradient(self.graph, self.manifest.parameters)
        policies = {
            name: self.compiled["current", name] for name in self.manifest.training
        }
        gradient = sampled_gradient(
            batch, policies, literals, value_baseline=self.manifest.value_baseline
        )
        applied, norm = clip_gradient(gradient, self.manifest.max_gradient_norm)
        parameters, rate, status = self._propose(literals.initial, applied)
        self.updates.append(
            TrainingUpdate(
                job.batch,
                before,
                self.graph.fingerprint,
                parameters,
                MappingProxyType(gradient),
                MappingProxyType(applied),
                norm,
                mean(item.trace.discounted_return for item in batch),
                rate,
                status,
            )
        )
        committed = len(self.observations)
        self.events.append(
            BatchEvent("epoch_completed", "training", committed, job.batch)
        )
        if committed == len(self.training):
            self.events.append(
                BatchEvent("policy_frozen", "training", committed, policy="trained")
            )
            self.events.append(BatchEvent("phase_started", "holdout", committed))

    def accept(self, job: _Job, trace: PolicyEpisode) -> None:
        self.observations.append(PolicyBatchObservation(job, trace))
        if job.batch_end:
            if job.split == "training":
                self._update(job)
            else:
                self.events.append(
                    BatchEvent("run_completed", "holdout", len(self.observations))
                )

    def restore(self, traces: tuple[PolicyEpisode, ...]) -> None:
        for trace in traces:
            todo = self.pending()
            if not todo:
                raise ReplayMismatch(
                    "policy training checkpoint contains episodes beyond its plan"
                )
            job = todo[0]
            _verify_job(self.policy(job), job, trace)
            self.accept(job, trace)

    def report(self) -> PolicyTrainingReport:
        return PolicyTrainingReport(
            self.manifest,
            tuple(self.observations),
            tuple(self.updates),
            tuple(self.events),
            self.graph_document,
            self.graph.fingerprint,
            not self.pending(),
        )


def run_policy_training(
    manifest: PolicyTrainingManifest,
    checkpoint: str | Path,
    *,
    workers: int = 1,
    max_in_flight: int | None = None,
    max_new_jobs: int = MAX_BATCH_EPISODES,
) -> PolicyTrainingReport:
    """Collect and apply on-policy training epochs from a durable trace prefix."""
    campaign = _TrainingRun(manifest)
    _collect(
        campaign,
        PolicyBatchCheckpoint(checkpoint, manifest.fingerprint),
        workers=workers,
        max_in_flight=max_in_flight,
        max_new_jobs=max_new_jobs,
    )
    return campaign.report()


def verify_policy_training(
    manifest: PolicyTrainingManifest, raw_report: object
) -> PolicyTrainingReport:
    """Rebuild each graph update and holdout observation from original seeds."""
    document = fields(
        raw_report,
        "policy training report",
        required={
            "schema",
            "manifest_sha256",
            "bindings",
            "summary",
            "observations",
            "updates",
            "events",
            "graph",
        },
    )
    if (
        document["schema"] != _REPORT_SCHEMA
        or document["manifest_sha256"] != manifest.fingerprint
    ):
        raise ReplayMismatch("policy training report has a different manifest identity")
    raw = document["observations"]
    if not isinstance(raw, list) or len(raw) > manifest.reserved_episodes:
        raise FormatError(
            "policy training report observations exceed the reserved episode count"
        )
    traces = tuple(
        PolicyEpisode.from_dict(
            fields(
                row,
                "policy training observation",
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
        for row in raw
    )
    run = _TrainingRun(manifest)
    run.restore(traces)
    expected = run.report()
    try:
        saved = encode(raw_report)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatch(
            "policy training report is not a finite JSON document"
        ) from error
    if saved != encode(expected.to_dict()):
        raise ReplayMismatch("policy training report differs from deterministic replay")
    return expected
