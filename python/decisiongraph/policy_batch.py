"""Seeded, resumable rollout batches with frozen holdout evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from types import MappingProxyType
from typing import Protocol, TypeVar

from .decision import DecisionGraph
from .experiment import ReplayMismatch
from .formats import document_hash, encode, fields
from .policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from .policy_batch_checkpoint import MAX_BATCH_EPISODES, PolicyBatchCheckpoint
from .policy_records import MAX_POLICY_SEED, PolicyEpisode
from .values import FormatError, Kind, identifier, integer

_MANIFEST_SCHEMA = "decisiongraph.policy-batch.v2"
_REPORT_SCHEMA = "decisiongraph.policy-batch-report.v2"
_MAX_POLICIES = 8
_MAX_ENVIRONMENTS = 16
_MAX_STEPS = 256_000
_MAX_GRAPH_EVALUATION_CELLS = 2_000_000
_MAX_NAME_BYTES = 64
_MAX_WORKERS = 16
_MAX_WINDOW = 64
_T = TypeVar("_T")


def _assets(
    raw: object, label: str, maximum: int, parse: Callable[[object], _T]
) -> Mapping[str, _T]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= maximum:
        raise FormatError(f"policy batch {label} must contain 1 to {maximum} entries")
    assets: dict[str, _T] = {}
    for item in raw:
        entry = fields(item, f"policy batch {label} entry", required={"id", label})
        name = identifier(entry["id"], f"policy batch {label} ID")
        if len(name) > _MAX_NAME_BYTES or name in assets:
            raise FormatError(
                f"policy batch {label} IDs must be unique and at most {_MAX_NAME_BYTES} characters"
            )
        assets[name] = parse(entry[label])
    return MappingProxyType(assets)


def _seed(root: int, split: str, environment: str, replicate: int) -> int:
    return int(document_hash([root, split, environment, replicate])[:16], 16)


def _distinct_environments(
    training: Mapping[str, PolicyEnvironment], holdout: Mapping[str, PolicyEnvironment]
) -> tuple[PolicyEnvironment, ...]:
    if training.keys() & holdout.keys():
        raise FormatError("training and holdout environment IDs must be distinct")
    environments = (*training.values(), *holdout.values())
    if len({item.fingerprint for item in environments}) != len(environments):
        raise FormatError(
            "training and holdout require distinct environment fingerprints"
        )
    return environments


@dataclass(frozen=True, slots=True)
class PolicyBatchManifest:
    seed: int
    repetitions: int
    batch_size: int
    max_total_steps: int
    shuffle: bool
    policies: Mapping[str, DecisionGraph]
    training: Mapping[str, PolicyEnvironment]
    holdout: Mapping[str, PolicyEnvironment]

    @classmethod
    def from_dict(cls, raw: object) -> PolicyBatchManifest:
        document = fields(
            raw,
            "policy batch manifest",
            required={
                "schema",
                "seed",
                "repetitions",
                "batch_size",
                "max_total_steps",
                "policies",
                "training",
                "holdout",
            },
            optional={"shuffle"},
        )
        if document["schema"] != _MANIFEST_SCHEMA:
            raise FormatError(
                f"policy batch manifest schema must be {_MANIFEST_SCHEMA!r}"
            )
        shuffle = document.get("shuffle", False)
        if not isinstance(shuffle, bool):
            raise FormatError("policy batch shuffle must be a boolean")
        result = cls(
            integer(document["seed"], "policy batch seed", 0, MAX_POLICY_SEED),
            integer(document["repetitions"], "policy batch repetitions", 1, 128),
            integer(document["batch_size"], "policy batch size", 1, _MAX_ENVIRONMENTS),
            integer(
                document["max_total_steps"],
                "policy batch max_total_steps",
                1,
                _MAX_STEPS,
            ),
            shuffle,
            _assets(
                document["policies"], "graph", _MAX_POLICIES, DecisionGraph.from_dict
            ),
            _assets(
                document["training"],
                "environment",
                _MAX_ENVIRONMENTS,
                PolicyEnvironment.from_dict,
            ),
            _assets(
                document["holdout"],
                "environment",
                _MAX_ENVIRONMENTS,
                PolicyEnvironment.from_dict,
            ),
        )
        result._validate()
        return result

    @property
    def baseline(self) -> str:
        return next(iter(self.policies))

    def _validate(self) -> None:
        environments = _distinct_environments(self.training, self.holdout)
        if self.reserved_episodes > MAX_BATCH_EPISODES:
            raise FormatError(
                f"policy batch reserves more than {MAX_BATCH_EPISODES} episodes"
            )
        if self.reserved_steps > self.max_total_steps:
            raise FormatError(
                f"policy batch reserves {self.reserved_steps} steps beyond its declared budget"
            )
        sizes = sorted(
            (len(graph._nodes) for graph in self.policies.values()), reverse=True
        )
        cells = sum(sizes) * sum(len(item.states) for item in self.training.values())
        cells += sum(sizes[:2]) * sum(
            len(item.states) for item in self.holdout.values()
        )
        if cells > _MAX_GRAPH_EVALUATION_CELLS:
            raise FormatError(
                f"policy batch graph evaluation exceeds {_MAX_GRAPH_EVALUATION_CELLS:,} cells"
            )
        self._validate_logits(environments)
        seeds = [
            _seed(self.seed, split, name, replicate)
            for split, group in (("training", self.training), ("holdout", self.holdout))
            for name in group
            for replicate in range(self.repetitions)
        ]
        if len(seeds) != len(set(seeds)):
            raise FormatError(
                "policy batch replicate seeds collide; choose a different root seed"
            )

    def _validate_logits(self, environments: tuple[PolicyEnvironment, ...]) -> None:
        for name, graph in self.policies.items():
            if any(kind is not Kind.NUMBER for kind in graph.output_kinds.values()):
                raise FormatError(
                    f"policy batch graph {name!r} requires numeric logit outputs"
                )
            for environment in environments:
                if set(graph.output_kinds) != set(environment.actions):
                    raise FormatError(
                        f"policy batch graph {name!r} outputs must match every environment's actions"
                    )

    @property
    def reserved_episodes(self) -> int:
        return self.repetitions * (
            len(self.policies) * len(self.training)
            + min(2, len(self.policies)) * len(self.holdout)
        )

    @property
    def reserved_steps(self) -> int:
        return self.repetitions * (
            len(self.policies) * sum(item.horizon for item in self.training.values())
            + min(2, len(self.policies))
            * sum(item.horizon for item in self.holdout.values())
        )

    def bindings(self) -> dict[str, object]:
        return {
            "schema": _MANIFEST_SCHEMA,
            "seed": self.seed,
            "repetitions": self.repetitions,
            "batch_size": self.batch_size,
            "max_total_steps": self.max_total_steps,
            "shuffle": self.shuffle,
            "policies": [
                {"id": name, "graph_sha256": item.fingerprint}
                for name, item in self.policies.items()
            ],
            "training": [
                {"id": name, "environment_sha256": item.fingerprint}
                for name, item in self.training.items()
            ],
            "holdout": [
                {"id": name, "environment_sha256": item.fingerprint}
                for name, item in self.holdout.items()
            ],
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.bindings())


@dataclass(frozen=True, slots=True)
class _Job:
    ordinal: int
    episode_id: str
    split: str
    batch: int
    batch_end: bool
    policy: str
    environment: str
    replicate: int
    seed: int

    def to_dict(self) -> dict[str, object]:
        return {
            "ordinal": self.ordinal,
            "split": self.split,
            "batch": self.batch,
            "policy": self.policy,
            "environment": self.environment,
            "replicate": self.replicate,
            "seed": self.seed,
        }


def _jobs(
    manifest: PolicyBatchManifest,
    split: str,
    policies: tuple[str, ...],
    offset: int,
) -> tuple[_Job, ...]:
    group = manifest.training if split == "training" else manifest.holdout
    names = list(group)
    if manifest.shuffle:
        names.sort(
            key=lambda name: (
                document_hash([manifest.seed, split, "order", name]),
                name,
            )
        )
    fingerprint = manifest.fingerprint[:16]
    jobs: list[_Job] = []
    for index in range(0, len(names), manifest.batch_size):
        batch = names[index : index + manifest.batch_size]
        for policy in policies:
            for replicate in range(manifest.repetitions):
                for environment in batch:
                    ordinal = offset + len(jobs)
                    last = (
                        policy == policies[-1]
                        and replicate == manifest.repetitions - 1
                        and environment == batch[-1]
                    )
                    jobs.append(
                        _Job(
                            ordinal,
                            f"{fingerprint}-{ordinal}",
                            split,
                            index // manifest.batch_size,
                            last,
                            policy,
                            environment,
                            replicate,
                            _seed(manifest.seed, split, environment, replicate),
                        )
                    )
    return tuple(jobs)


@dataclass(frozen=True, slots=True)
class PolicyBatchObservation:
    job: _Job
    trace: PolicyEpisode

    def to_dict(self) -> dict[str, object]:
        return {**self.job.to_dict(), "trace": self.trace.to_dict()}


@dataclass(frozen=True, slots=True)
class PolicyBatchMetrics:
    policy: str
    episodes: int
    steps: int
    mean_return: float
    terminated: int

    def to_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "episodes": self.episodes,
            "steps": self.steps,
            "mean_discounted_return": self.mean_return,
            "terminated": self.terminated,
        }


def _metrics(
    observations: tuple[PolicyBatchObservation, ...], split: str
) -> tuple[PolicyBatchMetrics, ...]:
    groups: dict[str, list[PolicyEpisode]] = {}
    for item in observations:
        if item.job.split == split:
            groups.setdefault(item.job.policy, []).append(item.trace)
    return tuple(
        PolicyBatchMetrics(
            name,
            len(traces),
            sum(len(trace.steps) for trace in traces),
            mean(trace.discounted_return for trace in traces),
            sum(trace.terminated for trace in traces),
        )
        for name, traces in groups.items()
    )


@dataclass(frozen=True, slots=True)
class BatchEvent:
    event: str
    split: str
    committed: int
    batch: int | None = None
    policy: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "event": self.event,
            "split": self.split,
            "committed": self.committed,
            "batch": self.batch,
            "policy": self.policy,
        }


@dataclass(frozen=True, slots=True)
class PolicyBatchReport:
    manifest: PolicyBatchManifest
    observations: tuple[PolicyBatchObservation, ...]
    events: tuple[BatchEvent, ...]
    winner: str | None
    complete: bool

    def summary(self) -> dict[str, object]:
        return {
            "complete": self.complete,
            "committed_episodes": len(self.observations),
            "reserved_episodes": self.manifest.reserved_episodes,
            "reserved_steps": self.manifest.reserved_steps,
            "observed_steps": sum(len(item.trace.steps) for item in self.observations),
            "winner": self.winner,
            "training": [
                metric.to_dict() for metric in _metrics(self.observations, "training")
            ],
            "holdout": [
                metric.to_dict() for metric in _metrics(self.observations, "holdout")
            ],
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "manifest_sha256": self.manifest.fingerprint,
            "bindings": self.manifest.bindings(),
            "summary": self.summary(),
            "events": [event.to_dict() for event in self.events],
            "observations": [item.to_dict() for item in self.observations],
        }


class _Campaign:
    def __init__(self, manifest: PolicyBatchManifest):
        self.manifest = manifest
        self.training = _jobs(manifest, "training", tuple(manifest.policies), 0)
        self.holdout: tuple[_Job, ...] = ()
        self.compiled: dict[tuple[str, str, str], CategoricalPolicy] = {}
        self.observations: list[PolicyBatchObservation] = []
        self.events = [BatchEvent("phase_started", "training", 0)]
        self.winner: str | None = None

    def policy(self, job: _Job) -> CategoricalPolicy:
        key = (job.split, job.environment, job.policy)
        if key not in self.compiled:
            group = (
                self.manifest.training
                if job.split == "training"
                else self.manifest.holdout
            )
            self.compiled[key] = CategoricalPolicy(
                self.manifest.policies[job.policy], group[job.environment]
            )
        return self.compiled[key]

    def pending(self) -> tuple[_Job, ...]:
        count = len(self.observations)
        return (
            self.training[count:]
            if count < len(self.training)
            else self.holdout[count - len(self.training) :]
        )

    def accept(self, job: _Job, trace: PolicyEpisode) -> None:
        self.observations.append(PolicyBatchObservation(job, trace))
        committed = len(self.observations)
        if job.batch_end:
            self.events.append(
                BatchEvent("batch_completed", job.split, committed, job.batch)
            )
        if committed == len(self.training):
            self._freeze()
        if self.winner is not None and not self.pending():
            self.events.append(BatchEvent("run_completed", "holdout", committed))

    def _freeze(self) -> None:
        metrics = _metrics(tuple(self.observations), "training")
        winner = max(metrics, key=lambda item: item.mean_return).policy
        self.winner = winner
        order = tuple(dict.fromkeys((self.manifest.baseline, winner)))
        length = len(self.training)
        self.holdout = _jobs(self.manifest, "holdout", order, length)
        self.events.append(
            BatchEvent("winner_frozen", "training", length, policy=winner)
        )
        self.events.append(BatchEvent("phase_started", "holdout", length))

    def restore(self, traces: tuple[PolicyEpisode, ...]) -> None:
        for trace in traces:
            remaining = self.pending()
            if not remaining:
                raise ReplayMismatch(
                    "policy batch checkpoint contains episodes beyond its plan"
                )
            job = remaining[0]
            _verify_job(self.policy(job), job, trace)
            self.accept(job, trace)

    def report(self) -> PolicyBatchReport:
        return PolicyBatchReport(
            self.manifest,
            tuple(self.observations),
            tuple(self.events),
            self.winner,
            self.winner is not None and not self.pending(),
        )


def _verify_job(
    policy: CategoricalPolicy | PolicyDistribution, job: _Job, trace: PolicyEpisode
) -> None:
    if trace.id != job.episode_id or trace.seed != job.seed:
        raise ReplayMismatch(
            f"policy batch episode {job.ordinal} differs from its assigned ID or seed"
        )
    expected = policy.sample(job.episode_id, seed=job.seed)
    if encode(trace.to_dict()) != encode(expected.to_dict()):
        policy.verify(trace)
        raise ReplayMismatch(
            f"policy batch episode {job.ordinal} differs from its canonical seeded trace"
        )


class _RolloutCampaign(Protocol):
    def restore(self, traces: tuple[PolicyEpisode, ...]) -> None: ...
    def pending(self) -> tuple[_Job, ...]: ...
    def accept(self, job: _Job, trace: PolicyEpisode) -> None: ...
    def policy(self, job: _Job) -> CategoricalPolicy | PolicyDistribution: ...


def _commit(
    checkpoint: PolicyBatchCheckpoint,
    campaign: _RolloutCampaign,
    job: _Job,
    trace: PolicyEpisode,
    *,
    verify_live: bool,
) -> None:
    if verify_live:
        _verify_job(campaign.policy(job), job, trace)
    checkpoint.append(job.ordinal, trace)
    campaign.accept(job, trace)


def _dispatch(
    checkpoint: PolicyBatchCheckpoint,
    campaign: _RolloutCampaign,
    jobs: tuple[_Job, ...],
    executor: ThreadPoolExecutor | None,
    window: int,
    *,
    verify_live: bool,
) -> None:
    if executor is None:
        for job in jobs:
            policy = campaign.policy(job)
            _commit(
                checkpoint,
                campaign,
                job,
                policy.sample(job.episode_id, seed=job.seed),
                verify_live=verify_live,
            )
        return

    for index in range(0, len(jobs), window):
        chunk = jobs[index : index + window]
        futures = [
            executor.submit(campaign.policy(job).sample, job.episode_id, seed=job.seed)
            for job in chunk
        ]
        for job, future in zip(chunk, futures, strict=True):
            _commit(checkpoint, campaign, job, future.result(), verify_live=verify_live)


def run_policy_batch(
    manifest: PolicyBatchManifest,
    checkpoint_path: str | Path,
    *,
    workers: int = 1,
    max_in_flight: int | None = None,
    max_new_jobs: int = MAX_BATCH_EPISODES,
) -> PolicyBatchReport:
    """Resume a manifest-bound prefix and commit new seeds in declared order."""
    campaign = _Campaign(manifest)
    _collect(
        campaign,
        PolicyBatchCheckpoint(checkpoint_path, manifest.fingerprint),
        workers=workers,
        max_in_flight=max_in_flight,
        max_new_jobs=max_new_jobs,
    )
    return campaign.report()


def _collect(
    campaign: _RolloutCampaign,
    store: PolicyBatchCheckpoint,
    *,
    workers: int,
    max_in_flight: int | None,
    max_new_jobs: int,
    verify_live: bool = False,
) -> None:
    workers = integer(workers, "policy batch workers", 1, _MAX_WORKERS)
    window = (
        workers
        if max_in_flight is None
        else integer(max_in_flight, "policy batch max_in_flight", workers, _MAX_WINDOW)
    )
    remaining = integer(
        max_new_jobs, "policy batch max_new_jobs", 0, MAX_BATCH_EPISODES
    )
    campaign.restore(store.load())
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        while remaining and (pending := campaign.pending()):
            selected = pending[:remaining]
            _dispatch(
                store, campaign, selected, executor, window, verify_live=verify_live
            )
            remaining -= len(selected)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def verify_policy_batch(
    manifest: PolicyBatchManifest, raw_report: object
) -> PolicyBatchReport:
    """Independently replay a complete report or a valid committed prefix."""
    document = fields(
        raw_report,
        "policy batch report",
        required={
            "schema",
            "manifest_sha256",
            "bindings",
            "summary",
            "events",
            "observations",
        },
    )
    if (
        document["schema"] != _REPORT_SCHEMA
        or document["manifest_sha256"] != manifest.fingerprint
    ):
        raise ReplayMismatch("policy batch report has a different manifest identity")
    raw = document["observations"]
    if not isinstance(raw, list) or len(raw) > manifest.reserved_episodes:
        raise FormatError(
            "policy batch report observations exceed the reserved episode count"
        )
    traces = tuple(
        PolicyEpisode.from_dict(
            fields(
                row,
                "policy batch observation",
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
    campaign = _Campaign(manifest)
    campaign.restore(traces)
    replayed = campaign.report()
    try:
        recorded = encode(raw_report)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatch(
            "policy batch report is not a finite JSON document"
        ) from error
    if recorded != encode(replayed.to_dict()):
        raise ReplayMismatch("policy batch report differs from deterministic replay")
    return replayed
