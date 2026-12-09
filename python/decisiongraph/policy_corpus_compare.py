"""Compare verified policy rollouts on matched environments and starting seeds."""

from __future__ import annotations

from itertools import zip_longest
from math import isfinite
from statistics import mean
from typing import TYPE_CHECKING

from .experiment import ReplayMismatch
from .policy_batch import PolicyBatchObservation
from .policy_pairing import _standard_error
from .policy_records import PolicyEpisode
from .values import FormatError, identifier

if TYPE_CHECKING:
    from .policy_corpus import PolicyCorpus


def _scheduled_policy(corpus: PolicyCorpus, split: str, policy: str) -> bool | None:
    if split == "training" or policy == corpus.report.manifest.baseline:
        return True
    winner = corpus.report.winner
    return None if winner is None else winner == policy


def _replicate_groups(
    corpus: PolicyCorpus, split: str, policies: set[str], environments: tuple[str, ...]
) -> dict[str, dict[int, dict[str, PolicyBatchObservation]]]:
    groups: dict[str, dict[int, dict[str, PolicyBatchObservation]]] = {
        name: {} for name in environments
    }
    for item in corpus.report.observations:
        job = item.job
        if (
            job.split != split
            or job.policy not in policies
            or job.environment not in groups
        ):
            continue
        entries = groups[job.environment].setdefault(job.replicate, {})
        if job.policy in entries:
            raise ReplayMismatch("duplicate policy in corpus comparison replicate")
        entries[job.policy] = item
    return groups


def _first_divergence(
    baseline: PolicyEpisode, candidate: PolicyEpisode
) -> dict[str, object] | None:
    for index, (left, right) in enumerate(
        zip_longest(baseline.steps, candidate.steps), 1
    ):
        if left is None or right is None:
            reason = "length"
        elif left.state != right.state:
            reason = "state"
        elif left.action != right.action:
            reason = "action"
        elif left.outcome != right.outcome:
            reason = "outcome"
        else:
            continue
        return {
            "step": index,
            "reason": reason,
            "baseline": None if left is None else left.to_dict(),
            "candidate": None if right is None else right.to_dict(),
        }
    return None


def _unpaired(item: PolicyBatchObservation) -> dict[str, object]:
    return {
        "replicate": item.job.replicate,
        "seed": item.trace.seed,
        "id": item.trace.id,
    }


def _comparison_group(
    slots: dict[int, dict[str, PolicyBatchObservation]],
    baseline: str,
    candidate: str,
    expected_pairs: int | None,
) -> dict[str, object]:
    pairs = []
    changes = []
    baseline_only = []
    candidate_only = []
    improved = regressed = tied = 0
    for _, entries in sorted(slots.items()):
        left = entries.get(baseline)
        right = entries.get(candidate)
        if left is None:
            assert right is not None
            candidate_only.append(_unpaired(right))
            continue
        if right is None:
            baseline_only.append(_unpaired(left))
            continue
        earlier, later = left.trace, right.trace
        if (
            earlier.seed != later.seed
            or earlier.environment_fingerprint != later.environment_fingerprint
        ):
            raise ReplayMismatch(
                "paired corpus observations have different seeds or environments"
            )
        old, new = earlier.discounted_return, later.discounted_return
        improved += new > old
        regressed += new < old
        tied += new == old
        difference = new - old
        finite = isfinite(difference)
        if finite:
            changes.append(difference)
        pair = {
            "replicate": left.job.replicate,
            "seed": earlier.seed,
            "baseline_id": earlier.id,
            "candidate_id": later.id,
            "baseline_return": old,
            "candidate_return": new,
            "return_change": difference if finite else None,
            "first_divergence": _first_divergence(earlier, later),
        }
        if right.job.replicate != left.job.replicate:
            pair["candidate_replicate"] = right.job.replicate
        pairs.append(pair)
    unrepresentable = len(pairs) - len(changes)
    measured = tuple(changes) if not unrepresentable else ()
    return {
        "expected_pairs": expected_pairs,
        "paired_episodes": len(pairs),
        "baseline_only": baseline_only,
        "candidate_only": candidate_only,
        "improved": improved,
        "regressed": regressed,
        "tied": tied,
        "unrepresentable_return_changes": unrepresentable,
        "mean_return_change": mean(measured) if measured else None,
        "standard_error": _standard_error(measured),
        "pairs": pairs,
    }


def compare_policy_cohorts(
    corpus: PolicyCorpus,
    *,
    split: str,
    baseline: str,
    candidate: str,
    environment: str | None = None,
) -> dict[str, object]:
    """Compare two named policies on their observed pairs in one batch split."""
    manifest = corpus.report.manifest
    if not isinstance(split, str) or split not in {"training", "holdout"}:
        raise FormatError("corpus comparison split must be training or holdout")
    for name in (baseline, candidate):
        identifier(name, "corpus comparison policy")
        if name not in manifest.policies:
            raise FormatError(f"unknown corpus policy {name!r}")
    if baseline == candidate:
        raise FormatError("corpus comparison requires two distinct policies")

    environments = manifest.training if split == "training" else manifest.holdout
    if environment is not None:
        identifier(environment, "corpus comparison environment")
        if environment not in environments:
            raise FormatError(
                f"unknown corpus environment {environment!r} in selected split"
            )
    selected = (
        (environment,) if environment is not None else tuple(sorted(environments))
    )
    groups = _replicate_groups(corpus, split, {baseline, candidate}, selected)
    scheduled = {
        name: _scheduled_policy(corpus, split, name) for name in (baseline, candidate)
    }
    if False in scheduled.values():
        expected_pairs = 0
    elif None in scheduled.values():
        expected_pairs = None
    else:
        expected_pairs = manifest.repetitions

    return {
        "schema": "decisiongraph.policy-corpus-comparison.v2",
        "manifest_sha256": manifest.fingerprint,
        "report_sha256": corpus.report_sha256,
        "split": split,
        "complete": corpus.report.complete,
        "baseline": baseline,
        "candidate": candidate,
        "scheduled": scheduled,
        "environments": [
            {
                "environment": name,
                **_comparison_group(slots, baseline, candidate, expected_pairs),
            }
            for name, slots in groups.items()
        ],
    }
