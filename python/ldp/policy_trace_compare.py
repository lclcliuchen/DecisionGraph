"""Pair independently verified policy episodes by their starting seeds."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from math import isfinite
from statistics import mean
from typing import TYPE_CHECKING

from .experiment import ReplayMismatch
from .policy_corpus_compare import _first_divergence
from .policy_pairing import _standard_error
from .policy_records import PolicyEpisode

if TYPE_CHECKING:
    from .policy_trace_corpus import PolicyTraceCorpus


def _index(
    episodes: Sequence[PolicyEpisode], source: dict[str, object]
) -> tuple[dict[int, PolicyEpisode], dict[str, object]]:
    first: dict[int, PolicyEpisode] = {}
    repeated: dict[int, list[str]] = defaultdict(list)
    for episode in episodes:
        if episode.seed in first:
            repeated[episode.seed].append(episode.id)
        else:
            first[episode.seed] = episode
    binding = {
        **source,
        "verified_episodes": len(episodes),
        "distinct_seeds": len(first),
        "repeated_seeds": [
            {
                "seed": seed,
                "included_id": first[seed].id,
                "excluded_ids": ids,
            }
            for seed, ids in sorted(repeated.items())
        ],
    }
    return first, binding


def _unmatched(
    source: dict[int, PolicyEpisode], other: dict[int, PolicyEpisode]
) -> list[dict[str, object]]:
    return [
        {"seed": seed, "id": source[seed].id}
        for seed in sorted(source.keys() - other.keys())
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
    left, left_binding = _index(baseline, baseline_source)
    right, right_binding = _index(candidate, candidate_source)
    pairs = tuple(
        (left[seed], right[seed]) for seed in sorted(left.keys() & right.keys())
    )
    differences = tuple(
        after.discounted_return - before.discounted_return for before, after in pairs
    )
    unrepresentable = sum(not isfinite(change) for change in differences)
    measured = () if unrepresentable else differences
    return {
        "schema": "ldp.policy-trace-comparison.v2",
        "environment_sha256": environment_sha256,
        "baseline": left_binding,
        "candidate": right_binding,
        "paired_episodes": len(pairs),
        "baseline_only": _unmatched(left, right),
        "candidate_only": _unmatched(right, left),
        "improved": sum(change > 0 for change in differences),
        "regressed": sum(change < 0 for change in differences),
        "tied": sum(change == 0 for change in differences),
        "unrepresentable_return_changes": unrepresentable,
        "mean_return_change": mean(measured) if measured else None,
        "standard_error": _standard_error(measured),
        "pairs": [
            _pair(before, after, difference)
            for (before, after), difference in zip(pairs, differences, strict=True)
        ],
    }
