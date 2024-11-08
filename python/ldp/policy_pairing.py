"""Compare baseline and trained returns on paired held-out episode seeds."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import sqrt
from statistics import mean, stdev

from .experiment import ReplayMismatchError
from .policy import _finite_sum
from .policy_batch import PolicyBatchObservation
from .policy_batch_checkpoint import MAX_BATCH_EPISODES
from .values import FormatError, integer, number

_MIN_STANDARD_ERROR_SAMPLES = 2


@dataclass(frozen=True, slots=True)
class HoldoutReturnPair:
    replicate: int
    seed: int
    baseline: float
    trained: float

    @property
    def change(self) -> float:
        return _finite_sum(
            (self.trained, -self.baseline), "paired holdout return change"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "replicate": self.replicate,
            "seed": self.seed,
            "baseline_return": self.baseline,
            "trained_return": self.trained,
            "return_change": self.change,
        }


def _standard_error(changes: tuple[float, ...]) -> float | None:
    if len(changes) < _MIN_STANDARD_ERROR_SAMPLES:
        return None
    scale = max(map(abs, changes))
    if not scale:
        return 0.0
    return scale * (stdev(value / scale for value in changes) / sqrt(len(changes)))


@dataclass(frozen=True, slots=True)
class PairedHoldoutReturns:
    environment: str
    expected_pairs: int
    pairs: tuple[HoldoutReturnPair, ...]
    baseline_unpaired: int
    trained_unpaired: int
    exact_change: float | None

    def to_dict(self) -> dict[str, object]:
        changes = tuple(pair.change for pair in self.pairs)
        return {
            "environment": self.environment,
            "expected_pairs": self.expected_pairs,
            "paired_episodes": len(self.pairs),
            "baseline_unpaired": self.baseline_unpaired,
            "trained_unpaired": self.trained_unpaired,
            "mean_return_change": mean(changes) if changes else None,
            "standard_error": _standard_error(changes),
            "improved": sum(value > 0 for value in changes),
            "regressed": sum(value < 0 for value in changes),
            "tied": sum(value == 0 for value in changes),
            "exact_return_change": self.exact_change,
            "pairs": [pair.to_dict() for pair in self.pairs],
        }


def _make_pair(
    baseline: PolicyBatchObservation, trained: PolicyBatchObservation
) -> HoldoutReturnPair:
    if baseline.trace.seed != trained.trace.seed:
        raise ReplayMismatchError("paired holdout observations have different seeds")
    return HoldoutReturnPair(
        baseline.job.replicate,
        baseline.trace.seed,
        baseline.trace.discounted_return,
        trained.trace.discounted_return,
    )


def pair_holdout_returns(
    observations: Sequence[PolicyBatchObservation],
    environments: Iterable[str],
    repetitions: int,
    *,
    exact_returns: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[PairedHoldoutReturns, ...]:
    """Group verified observations by environment and replicate, including partial pairs."""
    repetitions = integer(repetitions, "holdout repetitions", 1, MAX_BATCH_EPISODES)
    if len(observations) > MAX_BATCH_EPISODES:
        raise FormatError("paired holdout comparison exceeds its observation limit")
    by_environment: dict[str, dict[int, dict[str, PolicyBatchObservation]]] = {
        name: {} for name in environments
    }
    fingerprints: dict[str, str] = {}
    seed_replicates: dict[tuple[str, int], int] = {}
    for item in observations:
        job = item.job
        if job.split != "holdout":
            continue
        if (
            job.environment not in by_environment
            or job.policy not in {"baseline", "trained"}
            or not 0 <= job.replicate < repetitions
            or job.seed != item.trace.seed
        ):
            raise ReplayMismatchError(
                "holdout observation differs from its declared pairing"
            )
        identity = item.trace.environment_fingerprint
        if fingerprints.setdefault(job.environment, identity) != identity:
            raise ReplayMismatchError(
                "holdout observations have different environment fingerprints"
            )
        if (
            seed_replicates.setdefault((job.environment, job.seed), job.replicate)
            != job.replicate
        ):
            raise ReplayMismatchError(
                "holdout seed was assigned to multiple replicates"
            )
        slot = by_environment[job.environment].setdefault(job.replicate, {})
        if job.policy in slot:
            raise ReplayMismatchError(
                "duplicate holdout observation for the same policy and replicate"
            )
        slot[job.policy] = item

    summaries = []
    for environment, slots in sorted(by_environment.items()):
        pairs = tuple(
            _make_pair(slot["baseline"], slot["trained"])
            for _, slot in sorted(slots.items())
            if slot.keys() == {"baseline", "trained"}
        )
        exact_change = None
        if (
            exact_returns is not None
            and (expected := exact_returns.get(environment)) is not None
        ):
            baseline, trained = (
                number(value, "exact holdout return") for value in expected
            )
            exact_change = _finite_sum(
                (trained, -baseline), "exact holdout return change"
            )
        summaries.append(
            PairedHoldoutReturns(
                environment,
                repetitions,
                pairs,
                sum("baseline" in slot for slot in slots.values()) - len(pairs),
                sum("trained" in slot for slot in slots.values()) - len(pairs),
                exact_change,
            )
        )
    return tuple(summaries)
