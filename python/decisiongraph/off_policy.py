"""Sealed off-policy estimates from verified categorical-policy episodes."""

from __future__ import annotations

import hashlib
import operator
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from itertools import accumulate, repeat

from ._importance import (
    ONE,
    WEIGHT_CONTEXT,
    ZERO,
    EstimateStatus,
    ReturnEstimate,
    SignedSum,
    WeightDiagnostics,
    WeightTally,
    log_weight,
)
from .experiment import ReplayMismatchError
from .formats import encode, fields
from .policy import CategoricalPolicy, PolicyDistribution
from .policy_records import MAX_POLICY_SEED, PolicyEpisode
from .records import record_id
from .values import FormatError, integer

_SETTINGS_SCHEMA = "decisiongraph.off-policy-settings.v2"
_REPORT_SCHEMA = "decisiongraph.off-policy-report.v2"
_MAX_EPISODES = 4096
_MAX_STEPS = 131_072
_MAX_SUPPORT_TERMS = 1_000_000
_MAX_GAP_EXAMPLES = 64
_MAX_TRACE_BYTES = 64 * 1024 * 1024
_MAX_REPORT_BYTES = 16 * 1024 * 1024
_SEAL_BYTES = len(encode({"sha256": "0" * 64})) - 1
_FrozenPolicy = CategoricalPolicy | PolicyDistribution


def _digest(document: object, *, report: bool = False) -> str:
    payload = encode(document).encode("ascii")
    if report and len(payload) + _SEAL_BYTES > _MAX_REPORT_BYTES:
        raise FormatError(f"off-policy report exceeds {_MAX_REPORT_BYTES:,} bytes")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class OffPolicySettings:
    max_episodes: int
    max_steps: int
    max_support_terms: int
    model_reference: bool = False

    def __post_init__(self) -> None:
        integer(self.max_episodes, "off-policy episode limit", 1, _MAX_EPISODES)
        integer(self.max_steps, "off-policy step limit", 1, _MAX_STEPS)
        integer(
            self.max_support_terms,
            "off-policy support term limit",
            1,
            _MAX_SUPPORT_TERMS,
        )
        if not isinstance(self.model_reference, bool):
            raise FormatError("off-policy model_reference must be boolean")

    @classmethod
    def from_dict(cls, raw: object) -> OffPolicySettings:
        value = fields(
            raw,
            "off-policy settings",
            required={"schema", "max_episodes", "max_steps", "max_support_terms"},
            optional={"model_reference"},
        )
        if value["schema"] != _SETTINGS_SCHEMA:
            raise FormatError(
                f"off-policy settings schema must be {_SETTINGS_SCHEMA!r}"
            )
        return cls(
            value["max_episodes"],
            value["max_steps"],
            value["max_support_terms"],
            value.get("model_reference", False),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SETTINGS_SCHEMA,
            "max_episodes": self.max_episodes,
            "max_steps": self.max_steps,
            "max_support_terms": self.max_support_terms,
            "model_reference": self.model_reference,
        }


@dataclass(frozen=True, slots=True)
class SupportGap:
    step: int
    state: str
    action: str
    target_probability: float
    first_missing_log_mass: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "step": self.step,
            "state": self.state,
            "action": self.action,
            "target_probability": self.target_probability,
            "first_missing_log_mass": self.first_missing_log_mass,
        }


@dataclass(frozen=True, slots=True)
class SupportDiagnostics:
    transition_terms: int
    missing_actions: int
    missing_target_mass: float
    examples: tuple[SupportGap, ...]

    def summary(self) -> dict[str, object]:
        return {
            "transition_terms": self.transition_terms,
            "missing_actions": self.missing_actions,
            "missing_target_mass": self.missing_target_mass,
            "examples_shown": len(self.examples),
        }


class _SupportScan:
    def __init__(self, behavior: _FrozenPolicy, target: _FrozenPolicy, limit: int):
        self.behavior = behavior
        self.target = target
        self.limit = limit
        self.transition_terms = 0
        self.missing_actions = 0
        self.missing_mass = ZERO
        self.examples: list[SupportGap] = []

    def _state(
        self,
        step: int,
        state: str,
        supported_mass: Decimal,
        reachable: set[str],
        masses: dict[str, Decimal],
    ) -> None:
        environment = self.target.environment
        transitions = environment.states[state].actions
        proposals = {
            action: Decimal(prob)
            for action, prob in self.target.probabilities[state].items()
            if prob
        }
        normalizer = sum(proposals.values(), ZERO)
        for action, probability in proposals.items():
            edges = transitions[action]
            self.transition_terms += len(edges)
            if self.transition_terms > self.limit:
                raise FormatError(
                    f"off-policy support scan exceeds {self.limit:,} transition terms"
                )
            action_mass = supported_mass * probability / normalizer
            if not self.behavior.probabilities[state][action]:
                self.missing_actions += 1
                self.missing_mass += action_mass
                if len(self.examples) < _MAX_GAP_EXAMPLES:
                    self.examples.append(
                        SupportGap(
                            step,
                            state,
                            action,
                            float(probability),
                            log_weight(action_mass),
                        )
                    )
                action_mass = ZERO
            if step + 1 < environment.horizon:
                outcome_mass = sum((Decimal(edge.probability) for edge in edges), ZERO)
                for edge in edges:
                    successor = edge.next_state
                    if successor is not None:
                        reachable.add(successor)
                        masses[successor] += (
                            action_mass * Decimal(edge.probability) / outcome_mass
                        )

    def run(self) -> SupportDiagnostics:
        environment = self.target.environment
        reachable = {environment.initial}
        masses = {environment.initial: ONE}
        for step in range(environment.horizon):
            if not reachable:
                break
            successors: set[str] = set()
            next_masses: dict[str, Decimal] = defaultdict(Decimal)
            for state in sorted(reachable):
                self._state(
                    step, state, masses.get(state, ZERO), successors, next_masses
                )
            reachable, masses = successors, next_masses
        return SupportDiagnostics(
            self.transition_terms,
            self.missing_actions,
            float(min(ONE, self.missing_mass)),
            tuple(self.examples),
        )


@dataclass(frozen=True, slots=True)
class _VerifiedEpisode:
    episode: PolicyEpisode
    fingerprint: str


def _verified_episodes(
    behavior: _FrozenPolicy,
    episodes: Iterable[PolicyEpisode],
    settings: OffPolicySettings,
) -> tuple[_VerifiedEpisode, ...]:
    records: list[_VerifiedEpisode] = []
    ids: set[str] = set()
    seeds: set[int] = set()
    total_steps = payload_bytes = 0
    for episode in episodes:
        if len(records) >= settings.max_episodes:
            raise FormatError(
                f"off-policy data exceeds {settings.max_episodes:,} episodes"
            )
        identifier = record_id(episode.id)
        seed = integer(episode.seed, "off-policy episode seed", 0, MAX_POLICY_SEED)
        if identifier in ids or seed in seeds:
            raise FormatError("off-policy episodes require unique IDs and seeds")
        ids.add(identifier)
        seeds.add(seed)
        total_steps += len(episode.steps)
        if total_steps > settings.max_steps:
            raise FormatError(f"off-policy data exceeds {settings.max_steps:,} steps")
        recorded = encode(episode.to_dict()).encode("ascii")
        payload_bytes += len(recorded)
        if payload_bytes > _MAX_TRACE_BYTES:
            raise FormatError(f"off-policy data exceeds {_MAX_TRACE_BYTES:,} bytes")
        replayed = behavior.sample(identifier, seed=seed)
        if recorded != encode(replayed.to_dict()).encode("ascii"):
            raise ReplayMismatchError(
                f"off-policy episode {identifier!r} differs from behavior replay"
            )
        records.append(_VerifiedEpisode(replayed, hashlib.sha256(recorded).hexdigest()))
    if not records:
        raise FormatError("off-policy evaluation requires at least one episode")
    return tuple(sorted(records, key=lambda item: item.episode.id))


@dataclass(frozen=True, slots=True)
class EpisodeWeight:
    id: str
    seed: int
    fingerprint: str
    steps: int
    terminated: bool
    logged_return: float
    log_weight: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "seed": self.seed,
            "trace_sha256": self.fingerprint,
            "steps": self.steps,
            "terminated": self.terminated,
            "logged_return": self.logged_return,
            "log_weight": self.log_weight,
        }


@dataclass(frozen=True, slots=True)
class PrefixWeights:
    step: int
    observed_at_risk: int
    absorbed_episodes: int
    live_positive_weights: int
    weights: WeightDiagnostics

    def to_dict(self) -> dict[str, object]:
        return {
            "step": self.step,
            "observed_at_risk": self.observed_at_risk,
            "absorbed_episodes": self.absorbed_episodes,
            "live_positive_weights": self.live_positive_weights,
            **self.weights.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class OffPolicyEstimates:
    ordinary: ReturnEstimate
    per_decision: ReturnEstimate
    weighted: ReturnEstimate
    weighted_per_decision: ReturnEstimate

    def to_dict(self) -> dict[str, object]:
        return {
            "ordinary": self.ordinary.to_dict(),
            "per_decision": self.per_decision.to_dict(),
            "weighted": self.weighted.to_dict(),
            "weighted_per_decision": self.weighted_per_decision.to_dict(),
        }


@dataclass(slots=True)
class _StepTotals:
    count: int = 0
    weights: WeightTally = field(default_factory=WeightTally)
    weighted_reward: SignedSum = field(default_factory=SignedSum)


class _WeightedData:
    def __init__(self, target: _FrozenPolicy):
        self.target = target
        horizon = target.environment.horizon
        discount = Decimal(target.environment.discount)
        self.discounts = tuple(
            accumulate(repeat(discount, horizon - 1), operator.mul, initial=ONE)
        )
        self.steps = [_StepTotals() for _ in range(horizon)]
        self.absorptions = [WeightTally() for _ in range(horizon)]
        self.trajectories = WeightTally()
        self.trajectory_reward = SignedSum()

    def add(self, record: _VerifiedEpisode) -> EpisodeWeight:
        episode = record.episode
        weight = ONE
        rewards = SignedSum()
        for index, step in enumerate(episode.steps):
            weight *= Decimal(
                self.target.probabilities[step.state][step.action]
            ) / Decimal(step.probability)
            reward = self.discounts[index] * Decimal(step.reward)
            totals = self.steps[index]
            totals.count += 1
            totals.weights.add(weight)
            totals.weighted_reward.add(weight * reward)
            rewards.add(reward)
        self.trajectories.add(weight)
        self.trajectory_reward.add(weight * rewards.value)
        length = len(episode.steps)
        if episode.terminated and length < len(self.steps):
            self.absorptions[length].add(weight)
        return EpisodeWeight(
            episode.id,
            episode.seed,
            record.fingerprint,
            length,
            episode.terminated,
            episode.discounted_return,
            log_weight(weight),
        )

    def summarize(
        self,
        count: int,
        *,
        missing_support: bool,
    ) -> tuple[OffPolicyEstimates, tuple[PrefixWeights, ...]]:
        prefixes = []
        unweighted = SignedSum()
        normalized = SignedSum()
        has_weight_at_relevant_steps = True
        absorbed = WeightTally()
        for index, step in enumerate(self.steps):
            absorbed = absorbed.merge(self.absorptions[index])
            totals = step.weights.merge(absorbed)
            unweighted.add(step.weighted_reward.value)
            if totals.total:
                normalized.add(step.weighted_reward.value / totals.total)
            elif self.discounts[index]:
                has_weight_at_relevant_steps = False
            prefixes.append(
                PrefixWeights(
                    index,
                    step.count,
                    count - step.count,
                    step.weights.positive,
                    totals.describe(count),
                )
            )
        if missing_support:
            unavailable = ReturnEstimate(None, EstimateStatus.MISSING_POLICY_SUPPORT)
            return OffPolicyEstimates(
                unavailable, unavailable, unavailable, unavailable
            ), tuple(prefixes)
        zero = ReturnEstimate(None, EstimateStatus.ZERO_SAMPLE_WEIGHT)
        ordinary = ReturnEstimate.measured(self.trajectory_reward.value / count)
        per_decision = ReturnEstimate.measured(unweighted.value / count)
        weighted = (
            ReturnEstimate.measured(
                self.trajectory_reward.value / self.trajectories.total
            )
            if self.trajectories.total
            else zero
        )
        weighted_per_decision = (
            ReturnEstimate.measured(normalized.value)
            if has_weight_at_relevant_steps
            else zero
        )
        return OffPolicyEstimates(
            ordinary, per_decision, weighted, weighted_per_decision
        ), tuple(prefixes)


@dataclass(frozen=True, slots=True)
class OffPolicyReport:
    behavior_fingerprint: str
    target_fingerprint: str
    environment_fingerprint: str
    settings_fingerprint: str
    dataset_fingerprint: str
    model_expected_return: float | None
    estimates: OffPolicyEstimates
    trajectory_weights: WeightDiagnostics
    weight_tail: tuple[float, ...]
    support: SupportDiagnostics
    episodes: tuple[EpisodeWeight, ...]
    per_decision: tuple[PrefixWeights, ...]
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fingerprint", _digest(self._document(), report=True))

    def _summary(self) -> dict[str, object]:
        terminated = sum(item.terminated for item in self.episodes)
        weights = self.trajectory_weights.to_dict()
        weights["positive_log_weight_quantiles"] = dict(
            zip(("p50", "p90", "p99"), self.weight_tail, strict=False)
        )
        return {
            "behavior_graph_sha256": self.behavior_fingerprint,
            "target_graph_sha256": self.target_fingerprint,
            "environment_sha256": self.environment_fingerprint,
            "settings_sha256": self.settings_fingerprint,
            "dataset_sha256": self.dataset_fingerprint,
            "episode_count": len(self.episodes),
            "step_count": sum(item.steps for item in self.episodes),
            "terminal_episodes": terminated,
            "truncated_episodes": len(self.episodes) - terminated,
            "estimates": self.estimates.to_dict(),
            "trajectory_weights": weights,
            "support": self.support.summary(),
            "model_expected_return": self.model_expected_return,
        }

    def summary(self) -> dict[str, object]:
        return {**self._summary(), "report_sha256": self.fingerprint}

    def _document(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "summary": self._summary(),
            "support_gaps": [item.to_dict() for item in self.support.examples],
            "episodes": [item.to_dict() for item in self.episodes],
            "per_decision": [item.to_dict() for item in self.per_decision],
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._document(), "sha256": self.fingerprint}


def _policy_identity(policy: _FrozenPolicy) -> str:
    return (
        policy.fingerprint
        if isinstance(policy, PolicyDistribution)
        else policy.graph.fingerprint
    )


def _bindings(
    behavior: _FrozenPolicy, target: _FrozenPolicy, settings: OffPolicySettings
) -> dict[str, str]:
    if behavior.environment.fingerprint != target.environment.fingerprint:
        raise FormatError(
            "off-policy behavior and target must use the same environment"
        )
    return {
        "behavior_graph_sha256": _policy_identity(behavior),
        "target_graph_sha256": _policy_identity(target),
        "environment_sha256": behavior.environment.fingerprint,
        "settings_sha256": _digest(settings.to_dict()),
    }


def evaluate_off_policy(
    behavior: CategoricalPolicy,
    target: CategoricalPolicy,
    episodes: Iterable[PolicyEpisode],
    settings: OffPolicySettings,
) -> OffPolicyReport:
    """Verify behavior data, check target support, and measure four importance estimators."""
    return _evaluate_distributions(behavior, target, episodes, settings)


def _evaluate_distributions(
    behavior: _FrozenPolicy,
    target: _FrozenPolicy,
    episodes: Iterable[PolicyEpisode],
    settings: OffPolicySettings,
) -> OffPolicyReport:
    bindings = _bindings(behavior, target, settings)
    verified = _verified_episodes(behavior, episodes, settings)
    with localcontext(WEIGHT_CONTEXT):
        support = _SupportScan(behavior, target, settings.max_support_terms).run()
        weighted = _WeightedData(target)
        evidence = tuple(weighted.add(item) for item in verified)
        estimates, prefixes = weighted.summarize(
            len(verified), missing_support=bool(support.missing_actions)
        )
        trajectory = weighted.trajectories.describe(len(verified))
    dataset = _digest([[item.id, item.seed, item.fingerprint] for item in evidence])
    logs = sorted(item.log_weight for item in evidence if item.log_weight is not None)
    tail = (
        tuple(logs[(len(logs) * quantile + 99) // 100 - 1] for quantile in (50, 90, 99))
        if logs
        else ()
    )
    model_value = None
    if settings.model_reference:
        model_value = (
            target._value_table()[-1][target.environment.initial]
            if isinstance(target, PolicyDistribution)
            else target.objective().expected_return
        )
    return OffPolicyReport(
        bindings["behavior_graph_sha256"],
        bindings["target_graph_sha256"],
        bindings["environment_sha256"],
        bindings["settings_sha256"],
        dataset,
        model_value,
        estimates,
        trajectory,
        tail,
        support,
        evidence,
        prefixes,
    )


def verify_off_policy(
    behavior: CategoricalPolicy,
    target: CategoricalPolicy,
    episodes: Iterable[PolicyEpisode],
    settings: OffPolicySettings,
    raw_report: object,
) -> OffPolicyReport:
    """Check the evidence seal and recompute the audit from the supplied behavior data."""
    return _verify_distributions(behavior, target, episodes, settings, raw_report)


def _verify_distributions(
    behavior: _FrozenPolicy,
    target: _FrozenPolicy,
    episodes: Iterable[PolicyEpisode],
    settings: OffPolicySettings,
    raw_report: object,
) -> OffPolicyReport:
    value = fields(
        raw_report,
        "off-policy report",
        required={
            "schema",
            "summary",
            "support_gaps",
            "episodes",
            "per_decision",
            "sha256",
        },
    )
    if value["schema"] != _REPORT_SCHEMA:
        raise FormatError(f"off-policy report schema must be {_REPORT_SCHEMA!r}")
    summary = value["summary"]
    bindings = _bindings(behavior, target, settings)
    if not isinstance(summary, dict) or any(
        summary.get(key) != item for key, item in bindings.items()
    ):
        raise ReplayMismatchError(
            "off-policy policy, settings, or environment identity differs"
        )
    if (
        not isinstance(value["episodes"], list)
        or not 1 <= len(value["episodes"]) <= settings.max_episodes
    ):
        raise ReplayMismatchError("off-policy report episode count is invalid")
    sealed = {key: item for key, item in value.items() if key != "sha256"}
    if value["sha256"] != _digest(sealed, report=True):
        raise ReplayMismatchError("off-policy report seal differs")
    replayed = _evaluate_distributions(behavior, target, episodes, settings)
    if replayed.fingerprint != value["sha256"]:
        raise ReplayMismatchError("off-policy estimates or replay evidence differ")
    return replayed
