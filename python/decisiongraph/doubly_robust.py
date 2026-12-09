"""Sequential doubly robust estimates using a separate finite working model."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from typing import TYPE_CHECKING

from ._importance import (
    ONE,
    WEIGHT_CONTEXT,
    ZERO,
    EstimateStatus,
    ReturnEstimate,
    SignedSum,
    WeightDiagnostics,
)
from .experiment import ReplayMismatchError
from .formats import encode, fields
from .off_policy import (
    EpisodeWeight,
    OffPolicySettings,
    PrefixWeights,
    SupportDiagnostics,
    _policy_identity,
    _SupportScan,
    _verified_episodes,
    _VerifiedEpisode,
    _WeightedData,
)
from .policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment, Transition
from .values import FormatError, integer

if TYPE_CHECKING:
    from .off_policy import _FrozenPolicy
    from .policy_records import PolicyEpisode

_SETTINGS_SCHEMA = "decisiongraph.doubly-robust-settings.v2"
_REPORT_SCHEMA = "decisiongraph.doubly-robust-report.v2"
_MAX_MODEL_TERMS = 262_144
_MAX_REPORT_BYTES = 16 * 1024 * 1024
_SEAL_BYTES = len(encode({"sha256": "0" * 64})) - 1


def _fingerprint(document: object, *, report: bool = False) -> str:
    payload = encode(document).encode("ascii")
    if report and len(payload) + _SEAL_BYTES > _MAX_REPORT_BYTES:
        raise FormatError(f"doubly robust report exceeds {_MAX_REPORT_BYTES:,} bytes")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class DoublyRobustSettings:
    max_episodes: int
    max_steps: int
    max_support_terms: int
    max_model_terms: int
    model_reference: bool = False

    def __post_init__(self) -> None:
        self.trace_limits()
        integer(
            self.max_model_terms,
            "doubly robust working model term limit",
            1,
            _MAX_MODEL_TERMS,
        )

    def trace_limits(self) -> OffPolicySettings:
        return OffPolicySettings(
            self.max_episodes,
            self.max_steps,
            self.max_support_terms,
            model_reference=self.model_reference,
        )

    @classmethod
    def from_dict(cls, raw: object) -> DoublyRobustSettings:
        value = fields(
            raw,
            "doubly robust settings",
            required={
                "schema",
                "max_episodes",
                "max_steps",
                "max_support_terms",
                "max_model_terms",
            },
            optional={"model_reference"},
        )
        if value["schema"] != _SETTINGS_SCHEMA:
            raise FormatError(
                f"doubly robust settings schema must be {_SETTINGS_SCHEMA!r}"
            )
        return cls(
            value["max_episodes"],
            value["max_steps"],
            value["max_support_terms"],
            value["max_model_terms"],
            value.get("model_reference", False),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SETTINGS_SCHEMA,
            "max_episodes": self.max_episodes,
            "max_steps": self.max_steps,
            "max_support_terms": self.max_support_terms,
            "max_model_terms": self.max_model_terms,
            "model_reference": self.model_reference,
        }


def _bindings(
    behavior: _FrozenPolicy,
    target: _FrozenPolicy,
    model: PolicyEnvironment,
    settings: DoublyRobustSettings,
) -> dict[str, str]:
    actual = behavior.environment
    if actual.fingerprint != target.environment.fingerprint:
        raise FormatError(
            "doubly robust behavior and target must use the same environment"
        )
    if (actual.initial, actual.horizon, actual.discount, actual.actions) != (
        model.initial,
        model.horizon,
        model.discount,
        model.actions,
    ) or actual.states.keys() != model.states.keys():
        raise FormatError(
            "working model must match initial state, horizon, discount, state IDs, and action IDs"
        )
    if any(
        encode(dict(state.inputs)) != encode(dict(model.states[name].inputs))
        for name, state in actual.states.items()
    ):
        raise FormatError(
            "working model must preserve the environment's state observations"
        )
    return {
        "behavior_graph_sha256": _policy_identity(behavior),
        "target_graph_sha256": _policy_identity(target),
        "environment_sha256": actual.fingerprint,
        "working_model_sha256": model.fingerprint,
        "settings_sha256": _fingerprint(settings.to_dict()),
    }


def _model_terms(model: PolicyEnvironment, limit: int) -> int:
    count = model.horizon * sum(
        len(edges)
        for state in model.states.values()
        for edges in state.actions.values()
    )
    if count > limit:
        raise FormatError(
            f"working model requires {count:,} transition terms, exceeding its {limit:,} term limit"
        )
    return count


def _decimal(value: Decimal) -> str:
    return str(value.normalize())


@dataclass(frozen=True, slots=True)
class _ModelRow:
    value: Decimal
    actions: Mapping[str, Decimal]


@dataclass(frozen=True, slots=True)
class _ModelValues:
    table: tuple[Mapping[str, _ModelRow], ...]
    fingerprint: str

    def continuation(self, after: int, state: str | None) -> Decimal:
        if state is None or after == len(self.table):
            return ZERO
        return self.table[after][state].value


def _action_value(
    edges: tuple[Transition, ...], future: Mapping[str, _ModelRow], discount: Decimal
) -> Decimal:
    expectation = SignedSum()
    for edge in edges:
        continuation = (
            ZERO
            if edge.next_state is None or not future
            else future[edge.next_state].value
        )
        expectation.add(
            Decimal(edge.probability) * (Decimal(edge.reward) + discount * continuation)
        )
    return expectation.value


def _working_values(target: _FrozenPolicy, model: PolicyEnvironment) -> _ModelValues:
    discount = Decimal(model.discount)
    future: dict[str, _ModelRow] = {}
    layers = []
    digest = hashlib.sha256()
    states = sorted(model.states)
    for step in range(model.horizon - 1, -1, -1):
        current = {}
        for name in states:
            estimate = SignedSum()
            actions = {}
            for action in model.actions:
                value = _action_value(
                    model.states[name].actions[action], future, discount
                )
                actions[action] = value
                estimate.add(Decimal(target.probabilities[name][action]) * value)
            current[name] = _ModelRow(estimate.value, actions)
            row = [
                step,
                name,
                _decimal(estimate.value),
                [[action, _decimal(value)] for action, value in actions.items()],
            ]
            digest.update((encode(row) + "\n").encode("ascii"))
        layers.append(current)
        future = current
    return _ModelValues(tuple(reversed(layers)), digest.hexdigest())


@dataclass(frozen=True, slots=True)
class EpisodeResidual:
    weight: EpisodeWeight
    observed_prefix_steps: int
    weighted_residual: ReturnEstimate
    residual_fingerprint: str

    def to_dict(self) -> dict[str, object]:
        return {
            **self.weight.to_dict(),
            "observed_prefix_steps": self.observed_prefix_steps,
            "weighted_residual": self.weighted_residual.to_dict(),
            "residual_sha256": self.residual_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class StepResidual:
    prefix: PrefixWeights
    mean_weighted_residual: ReturnEstimate

    def to_dict(self) -> dict[str, object]:
        return {
            **self.prefix.to_dict(),
            "mean_weighted_residual": self.mean_weighted_residual.to_dict(),
        }


class _ResidualData:
    def __init__(self, target: _FrozenPolicy, values: _ModelValues):
        self.weights = _WeightedData(target)
        self.values = values
        self.discount = Decimal(target.environment.discount)
        self.per_step = [SignedSum() for _ in values.table]
        self.total = SignedSum()

    def add(self, record: _VerifiedEpisode) -> EpisodeResidual:
        episode = record.episode
        logged_weight = self.weights.add(record)
        prefix_weight = ONE
        observed_prefix_steps = 0
        combined = SignedSum()
        digest = hashlib.sha256()
        for index, step in enumerate(episode.steps):
            predicted = self.values.table[index][step.state].actions[step.action]
            continuation = self.values.continuation(index + 1, step.next_state)
            prefix_weight *= Decimal(
                self.weights.target.probabilities[step.state][step.action]
            ) / Decimal(step.probability)
            factor = self.weights.discounts[index]
            observed_prefix_steps += bool(prefix_weight and factor)
            residual = SignedSum()
            residual.add(Decimal(step.reward))
            residual.add(self.discount * continuation)
            residual.add(-predicted)
            contribution = prefix_weight * factor * residual.value
            combined.add(contribution)
            self.per_step[index].add(contribution)
            row = [
                _decimal(predicted),
                _decimal(continuation),
                _decimal(prefix_weight),
                _decimal(residual.value),
                _decimal(contribution),
            ]
            digest.update((encode(row) + "\n").encode("ascii"))
        self.total.add(combined.value)
        return EpisodeResidual(
            logged_weight,
            observed_prefix_steps,
            ReturnEstimate.measured(combined.value),
            digest.hexdigest(),
        )


@dataclass(frozen=True, slots=True)
class DoublyRobustReport:
    behavior_fingerprint: str
    target_fingerprint: str
    environment_fingerprint: str
    model_fingerprint: str
    settings_fingerprint: str
    dataset_fingerprint: str
    model_values_fingerprint: str
    model_terms: int
    ordinary: ReturnEstimate
    estimate: ReturnEstimate
    working_model_baseline: ReturnEstimate
    observed_residual_correction: ReturnEstimate
    model_expected_return: float | None
    support: SupportDiagnostics
    trajectory_weights: WeightDiagnostics
    episodes: tuple[EpisodeResidual, ...]
    per_decision: tuple[StepResidual, ...]
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "fingerprint", _fingerprint(self._document(), report=True)
        )

    def _summary(self) -> dict[str, object]:
        terminated = sum(item.weight.terminated for item in self.episodes)
        observed = sum(item.observed_prefix_steps for item in self.episodes)
        return {
            "behavior_graph_sha256": self.behavior_fingerprint,
            "target_graph_sha256": self.target_fingerprint,
            "environment_sha256": self.environment_fingerprint,
            "working_model_sha256": self.model_fingerprint,
            "settings_sha256": self.settings_fingerprint,
            "dataset_sha256": self.dataset_fingerprint,
            "working_values_sha256": self.model_values_fingerprint,
            "working_model_terms": self.model_terms,
            "episode_count": len(self.episodes),
            "step_count": sum(item.weight.steps for item in self.episodes),
            "terminal_episodes": terminated,
            "truncated_episodes": len(self.episodes) - terminated,
            "ordinary": self.ordinary.to_dict(),
            "doubly_robust": self.estimate.to_dict(),
            "working_model_baseline": self.working_model_baseline.to_dict(),
            "observed_residual_correction": self.observed_residual_correction.to_dict(),
            "observed_prefix_steps": observed,
            "model_only": observed == 0,
            "model_expected_return": self.model_expected_return,
            "support": self.support.summary(),
            "trajectory_weights": self.trajectory_weights.to_dict(),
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


def evaluate_doubly_robust(
    behavior: CategoricalPolicy,
    target: CategoricalPolicy,
    working_model: PolicyEnvironment,
    episodes: Iterable[PolicyEpisode],
    settings: DoublyRobustSettings,
) -> DoublyRobustReport:
    """Estimate the target return using verified rewards and fixed model residuals."""
    return _evaluate_robust_distributions(
        behavior, target, working_model, episodes, settings
    )


def _evaluate_robust_distributions(
    behavior: _FrozenPolicy,
    target: _FrozenPolicy,
    working_model: PolicyEnvironment,
    episodes: Iterable[PolicyEpisode],
    settings: DoublyRobustSettings,
) -> DoublyRobustReport:
    bindings = _bindings(behavior, target, working_model, settings)
    terms = _model_terms(working_model, settings.max_model_terms)
    verified = _verified_episodes(behavior, episodes, settings.trace_limits())
    count = len(verified)
    with localcontext(WEIGHT_CONTEXT):
        support = _SupportScan(behavior, target, settings.max_support_terms).run()
        values = _working_values(target, working_model)
        observed = _ResidualData(target, values)
        evidence = tuple(observed.add(record) for record in verified)
        baseline = values.table[0][working_model.initial].value
        correction = observed.total.value / count
        estimators, prefix = observed.weights.summarize(
            count, missing_support=bool(support.missing_actions)
        )
        per_decision = tuple(
            StepResidual(info, ReturnEstimate.measured(total.value / count))
            for info, total in zip(prefix, observed.per_step, strict=True)
        )
        estimate = (
            ReturnEstimate(None, EstimateStatus.MISSING_POLICY_SUPPORT)
            if support.missing_actions
            else ReturnEstimate.measured(baseline + correction)
        )
        baseline_result = ReturnEstimate.measured(baseline)
        correction_result = ReturnEstimate.measured(correction)
        trajectory_weights = observed.weights.trajectories.describe(count)
    dataset = _fingerprint([
        [item.weight.id, item.weight.seed, item.weight.fingerprint] for item in evidence
    ])
    model_reference = None
    if settings.model_reference:
        model_reference = (
            target._value_table()[-1][target.environment.initial]
            if isinstance(target, PolicyDistribution)
            else target.objective().expected_return
        )
    return DoublyRobustReport(
        bindings["behavior_graph_sha256"],
        bindings["target_graph_sha256"],
        bindings["environment_sha256"],
        bindings["working_model_sha256"],
        bindings["settings_sha256"],
        dataset,
        values.fingerprint,
        terms,
        estimators.ordinary,
        estimate,
        baseline_result,
        correction_result,
        model_reference,
        support,
        trajectory_weights,
        evidence,
        per_decision,
    )


def verify_doubly_robust(
    behavior: CategoricalPolicy,
    target: CategoricalPolicy,
    working_model: PolicyEnvironment,
    episodes: Iterable[PolicyEpisode],
    settings: DoublyRobustSettings,
    raw_report: object,
) -> DoublyRobustReport:
    """Verify the seal and recompute the supplied model and residual evidence."""
    return _verify_robust_distributions(
        behavior, target, working_model, episodes, settings, raw_report
    )


def _verify_robust_distributions(
    behavior: _FrozenPolicy,
    target: _FrozenPolicy,
    working_model: PolicyEnvironment,
    episodes: Iterable[PolicyEpisode],
    settings: DoublyRobustSettings,
    raw_report: object,
) -> DoublyRobustReport:
    value = fields(
        raw_report,
        "doubly robust report",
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
        raise FormatError(f"doubly robust report schema must be {_REPORT_SCHEMA!r}")
    summary = value["summary"]
    bindings = _bindings(behavior, target, working_model, settings)
    if not isinstance(summary, dict) or any(
        summary.get(key) != item for key, item in bindings.items()
    ):
        raise ReplayMismatchError(
            "doubly robust policies, environment, working model, or settings differ"
        )
    if (
        not isinstance(value["episodes"], list)
        or not 1 <= len(value["episodes"]) <= settings.max_episodes
    ):
        raise ReplayMismatchError("doubly robust report episode count is invalid")
    sealed = {key: item for key, item in value.items() if key != "sha256"}
    if value["sha256"] != _fingerprint(sealed, report=True):
        raise ReplayMismatchError("doubly robust report seal differs")
    replayed = _evaluate_robust_distributions(
        behavior, target, working_model, episodes, settings
    )
    if replayed.fingerprint != value["sha256"]:
        raise ReplayMismatchError("doubly robust estimates or residual evidence differ")
    return replayed
