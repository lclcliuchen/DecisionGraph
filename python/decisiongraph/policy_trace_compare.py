"""Pair independently verified policy episodes by their starting seeds."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from statistics import mean
from typing import TYPE_CHECKING

from .experiment import ReplayMismatch
from .policy_corpus_compare import _first_divergence
from .policy_pairing import _standard_error
from .policy_records import PolicyEpisode

if TYPE_CHECKING:
    from .policy_trace_corpus import PolicyTraceCorpus


@dataclass(slots=True)
class _SeedIndex:
    first: dict[int, str] = field(default_factory=dict)
    repeated: dict[int, list[str]] = field(default_factory=lambda: defaultdict(list))
    verified: int = 0

    def admit(self, episode: PolicyEpisode) -> bool:
        self.verified += 1
        if episode.seed in self.first:
            self.repeated[episode.seed].append(episode.id)
            return False
        self.first[episode.seed] = episode.id
        return True

    def binding(self, source: dict[str, object]) -> dict[str, object]:
        return {
            **source,
            "verified_episodes": self.verified,
            "distinct_seeds": len(self.first),
            "repeated_seeds": [
                {"seed": seed, "included_id": self.first[seed], "excluded_ids": ids}
                for seed, ids in sorted(self.repeated.items())
            ],
        }

    def unmatched(self, other: _SeedIndex) -> list[dict[str, object]]:
        return [
            {"seed": seed, "id": self.first[seed]}
            for seed in sorted(self.first.keys() - other.first.keys())
        ]


def _pair(
    baseline: PolicyEpisode, candidate: PolicyEpisode, difference: float
) -> dict[str, object]:
    return {
        "seed": baseline.seed,
        "baseline_id": baseline.id,
        "candidate_id": candidate.id,
        "baseline_return": baseline.discounted_return,
        "candidate_return": candidate.discounted_return,
        "return_change": difference if isfinite(difference) else None,
        "first_divergence": _first_divergence(baseline, candidate),
    }


@dataclass(slots=True)
class _PairedTraces:
    baseline: _SeedIndex = field(default_factory=_SeedIndex)
    candidate: _SeedIndex = field(default_factory=_SeedIndex)
    pending: dict[int, PolicyEpisode] = field(default_factory=dict)
    pairs: dict[int, tuple[float, dict[str, object]]] = field(default_factory=dict)

    def add_baseline(self, episode: PolicyEpisode) -> None:
        if self.baseline.admit(episode):
            self.pending[episode.seed] = episode

    def add_candidate(self, episode: PolicyEpisode) -> None:
        if self.candidate.admit(episode):
            baseline = self.pending.pop(episode.seed, None)
            if baseline is not None:
                difference = episode.discounted_return - baseline.discounted_return
                self.pairs[episode.seed] = (
                    difference,
                    _pair(baseline, episode, difference),
                )

    def report(
        self,
        *,
        environment_sha256: str,
        baseline_source: dict[str, object],
        candidate_source: dict[str, object],
    ) -> dict[str, object]:
        self.pending.clear()
        pairs = tuple(row for _, row in sorted(self.pairs.items()))
        differences = tuple(change for change, _ in pairs)
        unrepresentable = sum(not isfinite(change) for change in differences)
        measured = () if unrepresentable else differences
        return {
            "schema": "decisiongraph.policy-trace-comparison.v2",
            "environment_sha256": environment_sha256,
            "baseline": self.baseline.binding(baseline_source),
            "candidate": self.candidate.binding(candidate_source),
            "paired_episodes": len(pairs),
            "baseline_only": self.baseline.unmatched(self.candidate),
            "candidate_only": self.candidate.unmatched(self.baseline),
            "improved": sum(change > 0 for change in differences),
            "regressed": sum(change < 0 for change in differences),
            "tied": sum(change == 0 for change in differences),
            "unrepresentable_return_changes": unrepresentable,
            "mean_return_change": mean(measured) if measured else None,
            "standard_error": _standard_error(measured),
            "pairs": [row for _, row in pairs],
        }


def compare_policy_traces(
    baseline: PolicyTraceCorpus, candidate: PolicyTraceCorpus
) -> dict[str, object]:
    """Compare verified corpora on one environment and their shared distinct seeds."""
    if baseline.environment_sha256 != candidate.environment_sha256:
        raise ReplayMismatch("paired traces have different environment fingerprints")
    if (baseline._domain_sha256, baseline._masks) != (
        candidate._domain_sha256,
        candidate._masks,
    ):
        raise ReplayMismatch("paired traces have different rollout domains")

    return _compare_verified(
        baseline.episodes,
        candidate.episodes,
        environment_sha256=baseline.environment_sha256,
        baseline_source={
            "graph_sha256": baseline.graph_sha256,
            **baseline._source_binding(),
        },
        candidate_source={
            "graph_sha256": candidate.graph_sha256,
            **candidate._source_binding(),
        },
    )


def _compare_verified(
    baseline: Sequence[PolicyEpisode],
    candidate: Sequence[PolicyEpisode],
    *,
    environment_sha256: str,
    baseline_source: dict[str, object],
    candidate_source: dict[str, object],
) -> dict[str, object]:
    pairing = _PairedTraces()
    for episode in baseline:
        pairing.add_baseline(episode)
    for episode in candidate:
        pairing.add_candidate(episode)
    return pairing.report(
        environment_sha256=environment_sha256,
        baseline_source=baseline_source,
        candidate_source=candidate_source,
    )
