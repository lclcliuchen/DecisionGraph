"""Align independently replayed rollouts without mixing environment revisions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .experiment import ReplayMismatch
from .policy_batch import PolicyBatchObservation, _seed
from .policy_corpus_compare import _comparison_group, _scheduled_policy
from .values import FormatError, identifier

if TYPE_CHECKING:
    from .policy import PolicyEnvironment
    from .policy_corpus import PolicyCorpus


@dataclass(frozen=True, slots=True)
class _RunCohort:
    corpus: PolicyCorpus
    split: str
    policy: str
    scheduled: bool | None
    environments: Mapping[str, PolicyEnvironment]
    observed: dict[str, dict[int, PolicyBatchObservation]]

    @classmethod
    def index(cls, corpus: PolicyCorpus, split: str, policy: str) -> _RunCohort:
        manifest = corpus.report.manifest
        identifier(policy, "corpus comparison policy")
        if policy not in manifest.policies:
            raise FormatError(f"unknown corpus policy {policy!r} in selected run")
        environments = manifest.training if split == "training" else manifest.holdout
        observed: dict[str, dict[int, PolicyBatchObservation]] = {
            name: {} for name in environments
        }
        for item in corpus.report.observations:
            if item.job.split != split or item.job.policy != policy:
                continue
            group = observed[item.job.environment]
            if item.trace.seed in group:
                raise ReplayMismatch("duplicate starting seed in corpus run cohort")
            group[item.trace.seed] = item
        return cls(
            corpus,
            split,
            policy,
            _scheduled_policy(corpus, split, policy),
            environments,
            observed,
        )

    def binding(self) -> dict[str, object]:
        manifest = self.corpus.report.manifest
        return {
            "manifest_sha256": manifest.fingerprint,
            "report_sha256": self.corpus.report_sha256,
            "graph_sha256": manifest.policies[self.policy].fingerprint,
            "policy": self.policy,
            "complete": self.corpus.report.complete,
            "scheduled": self.scheduled,
        }

    def planned_seeds(self, name: str) -> frozenset[int] | None:
        if name not in self.environments or self.scheduled is False:
            return frozenset()
        if self.scheduled is None:
            return None
        manifest = self.corpus.report.manifest
        return frozenset(
            _seed(manifest.seed, self.split, name, index)
            for index in range(manifest.repetitions)
        )


def _alignment(baseline_digest: str | None, candidate_digest: str | None) -> str:
    if baseline_digest is None:
        return "candidate_only"
    if candidate_digest is None:
        return "baseline_only"
    if baseline_digest == candidate_digest:
        return "same_environment"
    return "different_environment"


def _planned_overlap(
    baseline: frozenset[int] | None, candidate: frozenset[int] | None, aligned: bool
) -> int | None:
    if not aligned or baseline == frozenset() or candidate == frozenset():
        return 0
    if baseline is None or candidate is None:
        return None
    return len(baseline & candidate)


def _aligned_slots(
    baseline: dict[int, PolicyBatchObservation],
    candidate: dict[int, PolicyBatchObservation],
    *,
    aligned: bool,
) -> dict[int, dict[str, PolicyBatchObservation]]:
    if not aligned:
        unmatched = [{"baseline": item} for _, item in sorted(baseline.items())]
        unmatched.extend({"candidate": item} for _, item in sorted(candidate.items()))
        return dict(enumerate(unmatched))
    slots = {seed: {"baseline": item} for seed, item in baseline.items()}
    for seed, item in candidate.items():
        slots.setdefault(seed, {})["candidate"] = item
    return slots


def _compare_environment(
    baseline: _RunCohort, candidate: _RunCohort, name: str
) -> dict[str, object]:
    left = baseline.environments.get(name)
    right = candidate.environments.get(name)
    baseline_digest = None if left is None else left.fingerprint
    candidate_digest = None if right is None else right.fingerprint
    alignment = _alignment(baseline_digest, candidate_digest)
    aligned = alignment == "same_environment"
    baseline_rows = baseline.observed.get(name, {})
    candidate_rows = candidate.observed.get(name, {})
    baseline_seeds = baseline.planned_seeds(name)
    candidate_seeds = candidate.planned_seeds(name)
    slots = _aligned_slots(baseline_rows, candidate_rows, aligned=aligned)
    return {
        "environment": name,
        "alignment": alignment,
        "baseline_environment_sha256": baseline_digest,
        "candidate_environment_sha256": candidate_digest,
        "baseline_expected_episodes": None
        if baseline_seeds is None
        else len(baseline_seeds),
        "candidate_expected_episodes": None
        if candidate_seeds is None
        else len(candidate_seeds),
        "baseline_observed_episodes": len(baseline_rows),
        "candidate_observed_episodes": len(candidate_rows),
        "observed_seed_overlap": len(baseline_rows.keys() & candidate_rows.keys()),
        **_comparison_group(
            slots,
            "baseline",
            "candidate",
            _planned_overlap(baseline_seeds, candidate_seeds, aligned),
        ),
    }


def compare_policy_runs(
    baseline_corpus: PolicyCorpus,
    candidate_corpus: PolicyCorpus,
    *,
    split: str,
    baseline: str,
    candidate: str,
    environment: str | None = None,
) -> dict[str, object]:
    """Compare two independently verified batches on shared seed and environment keys."""
    if not isinstance(split, str) or split not in {"training", "holdout"}:
        raise FormatError("corpus comparison split must be training or holdout")
    left = _RunCohort.index(baseline_corpus, split, baseline)
    right = _RunCohort.index(candidate_corpus, split, candidate)
    environments = left.environments.keys() | right.environments.keys()
    if environment is not None:
        identifier(environment, "corpus comparison environment")
        if environment not in environments:
            raise FormatError(
                f"unknown corpus environment {environment!r} in both runs"
            )
        environments = {environment}
    return {
        "schema": "decisiongraph.policy-corpus-run-comparison.v2",
        "split": split,
        "baseline": left.binding(),
        "candidate": right.binding(),
        "environments": [
            _compare_environment(left, right, name) for name in sorted(environments)
        ],
    }
