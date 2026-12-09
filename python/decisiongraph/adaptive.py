"""Solve sealed finite-horizon policies for observable weighted environments."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from itertools import starmap
from types import MappingProxyType
from typing import TypeAlias

from .decision import EvaluationError
from .experiment import ReplayMismatch
from .formats import encode, fields
from .policy import PolicyEnvironment, Transition
from .policy_records import MAX_POLICY_HORIZON
from .values import FormatError, identifier, integer

_SETTINGS_SCHEMA = "decisiongraph.adaptive-policy.v2"
_REPORT_SCHEMA = "decisiongraph.adaptive-policy-report.v2"
_MAX_STATE_STEPS = 16_384
_MAX_TRANSITION_TERMS = 1_000_000
_MAX_REPORT_BYTES = 16 * 1024 * 1024
_SEAL_BYTES = len(encode({"sha256": "0" * 64})) - 1
_StateMasks: TypeAlias = tuple[tuple[str, tuple[str, ...]], ...]
_StepMasks: TypeAlias = tuple[tuple[int, _StateMasks], ...]
_CONTEXT = Context(
    prec=80,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[InvalidOperation, DivisionByZero, Overflow],
)


def _fingerprint(document: object) -> str:
    return hashlib.sha256(encode(document).encode("ascii")).hexdigest()


def _seal(document: dict[str, object]) -> str:
    payload = encode(document).encode("ascii")
    if len(payload) + _SEAL_BYTES > _MAX_REPORT_BYTES:
        raise FormatError(f"adaptive policy report exceeds {_MAX_REPORT_BYTES:,} bytes")
    return hashlib.sha256(payload).hexdigest()


def _canonical_masks(entries: _StateMasks) -> _StateMasks:
    masks: dict[str, tuple[str, ...]] = {}
    for name, actions in entries:
        state = identifier(name, "adaptive action mask state")
        if state in masks:
            raise FormatError(f"duplicate adaptive action mask state {state!r}")
        if not isinstance(actions, (tuple, list)) or not actions:
            raise FormatError(f"adaptive action mask for {state!r} must be nonempty")
        choices = tuple(
            identifier(action, "available adaptive action") for action in actions
        )
        if len(set(choices)) != len(choices):
            raise FormatError(
                f"adaptive action mask for {state!r} has duplicate actions"
            )
        masks[state] = tuple(sorted(choices))
    return tuple(sorted(masks.items()))


def _read_masks(raw: object) -> _StateMasks:
    if not isinstance(raw, dict):
        raise FormatError("adaptive available_actions must map states to action arrays")
    entries = []
    for state, actions in raw.items():
        if not isinstance(actions, list):
            raise FormatError(f"adaptive action mask for {state!r} must be an array")
        entries.append((state, tuple(actions)))
    return tuple(entries)


def _read_step_masks(raw: object) -> _StepMasks:
    if not isinstance(raw, dict):
        raise FormatError(
            "adaptive available_actions_by_step must map steps to state masks"
        )
    entries = []
    for key, masks in raw.items():
        if (
            not isinstance(key, str)
            or not key.isascii()
            or not key.isdecimal()
            or len(key) > len(str(MAX_POLICY_HORIZON - 1))
        ):
            raise FormatError(
                "adaptive action mask steps must be canonical zero-based integers"
            )
        step = int(key)
        if key != str(step):
            raise FormatError(
                "adaptive action mask steps must be canonical zero-based integers"
            )
        entries.append((step, _read_masks(masks)))
    return tuple(entries)


@dataclass(frozen=True, slots=True)
class AdaptivePolicySettings:
    max_depth: int
    max_state_steps: int
    max_transition_terms: int
    available_actions: _StateMasks = ()
    available_actions_by_step: _StepMasks = ()

    def __post_init__(self) -> None:
        integer(self.max_depth, "adaptive policy depth", 1, MAX_POLICY_HORIZON)
        integer(
            self.max_state_steps, "adaptive policy state steps", 1, _MAX_STATE_STEPS
        )
        integer(
            self.max_transition_terms,
            "adaptive policy transition terms",
            1,
            _MAX_TRANSITION_TERMS,
        )
        object.__setattr__(
            self, "available_actions", _canonical_masks(self.available_actions)
        )
        schedule: dict[int, _StateMasks] = {}
        for step, masks in self.available_actions_by_step:
            index = integer(
                step, "adaptive action mask step", 0, MAX_POLICY_HORIZON - 1
            )
            if index in schedule:
                raise FormatError(f"duplicate adaptive action mask step {index}")
            schedule[index] = _canonical_masks(masks)
        object.__setattr__(
            self, "available_actions_by_step", tuple(sorted(schedule.items()))
        )

    @classmethod
    def from_dict(cls, raw: object) -> AdaptivePolicySettings:
        value = fields(
            raw,
            "adaptive policy settings",
            required={
                "schema",
                "max_depth",
                "max_state_steps",
                "max_transition_terms",
            },
            optional={"available_actions", "available_actions_by_step"},
        )
        if value["schema"] != _SETTINGS_SCHEMA:
            raise FormatError(f"adaptive policy schema must be {_SETTINGS_SCHEMA!r}")
        return cls(
            value["max_depth"],
            value["max_state_steps"],
            value["max_transition_terms"],
            _read_masks(value.get("available_actions", {})),
            _read_step_masks(value.get("available_actions_by_step", {})),
        )

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "schema": _SETTINGS_SCHEMA,
            "max_depth": self.max_depth,
            "max_state_steps": self.max_state_steps,
            "max_transition_terms": self.max_transition_terms,
        }
        if self.available_actions:
            document["available_actions"] = {
                state: list(actions) for state, actions in self.available_actions
            }
        if self.available_actions_by_step:
            document["available_actions_by_step"] = {
                str(step): {state: list(actions) for state, actions in masks}
                for step, masks in self.available_actions_by_step
            }
        return document

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self.to_dict())


@dataclass(frozen=True, slots=True)
class ActionValue:
    action: str
    expected_return: float
    comparison_value: str
    terminal_probability: float
    truncation_probability: float

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "expected_return": self.expected_return,
            "comparison_value": self.comparison_value,
            "terminal_probability": self.terminal_probability,
            "truncation_probability": self.truncation_probability,
        }


@dataclass(frozen=True, slots=True)
class StateDecision:
    step: int
    state: str
    selected: ActionValue
    actions: tuple[ActionValue, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "step": self.step,
            "state": self.state,
            "selected": self.selected.action,
            "actions": [item.to_dict() for item in self.actions],
        }


@dataclass(frozen=True, slots=True)
class AdaptivePolicyReport:
    environment_fingerprint: str
    settings_fingerprint: str
    horizon: int
    transition_terms: int
    decisions: tuple[StateDecision, ...]
    fingerprint: str = field(init=False)
    _decision_index: Mapping[tuple[int, str], StateDecision] = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        index = {(item.step, item.state): item for item in self.decisions}
        object.__setattr__(self, "_decision_index", MappingProxyType(index))
        object.__setattr__(self, "fingerprint", _seal(self._document()))

    def decision(self, state: str, step: int) -> StateDecision:
        name = identifier(state, "observed state")
        index = integer(step, "decision step", 0, self.horizon - 1)
        try:
            return self._decision_index[index, name]
        except KeyError as error:
            raise FormatError(
                f"state {name!r} has no reachable decision at step {index}"
            ) from error

    def action(self, state: str, step: int) -> str:
        """Choose the sealed action for an observed state and zero-based step."""
        return self.decision(state, step).selected.action

    def _summary(self) -> dict[str, object]:
        root = self.decisions[0]
        return {
            "environment_sha256": self.environment_fingerprint,
            "settings_sha256": self.settings_fingerprint,
            "horizon": self.horizon,
            "state_steps": len(self.decisions),
            "transition_terms": self.transition_terms,
            "initial_state": root.state,
            "initial_action": root.selected.action,
            "expected_return": root.selected.expected_return,
            "terminal_probability": root.selected.terminal_probability,
            "truncation_probability": root.selected.truncation_probability,
        }

    def summary(self) -> dict[str, object]:
        return {**self._summary(), "policy_sha256": self.fingerprint}

    def _document(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "summary": self._summary(),
            "decisions": [item.to_dict() for item in self.decisions],
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._document(), "sha256": self.fingerprint}


def _reachable(
    environment: PolicyEnvironment,
    settings: AdaptivePolicySettings,
    horizon: int,
    masks: Mapping[str, tuple[str, ...]],
    schedule: Mapping[int, Mapping[str, tuple[str, ...]]],
) -> tuple[tuple[tuple[str, ...], ...], int]:
    layers = []
    frontier = {environment.initial}
    state_steps = transition_terms = 0
    for step in range(horizon):
        if not frontier:
            break
        names = tuple(sorted(frontier))
        state_steps += len(names)
        if state_steps > settings.max_state_steps:
            raise FormatError(
                f"adaptive policy needs more than {settings.max_state_steps:,} reachable state steps"
            )
        frontier = set()
        for name in names:
            declared = environment.states[name].actions
            available = _mask_at(masks, schedule, name, step)
            actions = (
                declared.values()
                if available is None
                else tuple(declared[action] for action in available)
            )
            transition_terms += sum(len(outcomes) for outcomes in actions)
            if transition_terms > settings.max_transition_terms:
                raise FormatError(
                    f"adaptive policy needs more than {settings.max_transition_terms:,} transition terms"
                )
            if step + 1 < horizon:
                frontier.update(
                    edge.next_state
                    for outcomes in actions
                    for edge in outcomes
                    if edge.next_state is not None
                )
        layers.append(names)
    return tuple(layers), transition_terms


def _validate_masks(
    environment: PolicyEnvironment, entries: _StateMasks
) -> dict[str, tuple[str, ...]]:
    masks = dict(entries)
    for name, actions in masks.items():
        if name not in environment.states:
            raise FormatError(f"adaptive action mask has unknown state {name!r}")
        if unknown := set(actions) - environment.states[name].actions.keys():
            raise FormatError(
                f"adaptive action mask for {name!r} has unknown actions: {', '.join(sorted(unknown))}"
            )
    return masks


def _validate_schedule(
    environment: PolicyEnvironment,
    base: Mapping[str, tuple[str, ...]],
    entries: _StepMasks,
    horizon: int,
) -> dict[int, dict[str, tuple[str, ...]]]:
    schedule = {}
    for step, entries_at_step in entries:
        if step >= horizon:
            raise FormatError(
                f"adaptive action mask step {step} is outside the solved horizon {horizon}"
            )
        masks = _validate_masks(environment, entries_at_step)
        for state, actions in masks.items():
            if state in base and set(actions) - set(base[state]):
                raise FormatError(
                    f"adaptive mask for {state!r} at step {step} includes actions excluded by its state mask"
                )
        schedule[step] = masks
    return schedule


def _mask_at(
    masks: Mapping[str, tuple[str, ...]],
    schedule: Mapping[int, Mapping[str, tuple[str, ...]]],
    state: str,
    step: int,
) -> tuple[str, ...] | None:
    current = schedule.get(step)
    if current is not None and state in current:
        return current[state]
    return masks.get(state)


@dataclass(frozen=True, slots=True)
class _Expectation:
    reward: Decimal
    terminal: Decimal
    truncated: Decimal


_TERMINAL = _Expectation(Decimal(0), Decimal(1), Decimal(0))
_TRUNCATED = _Expectation(Decimal(0), Decimal(0), Decimal(1))


def _expect_action(
    edges: tuple[Transition, ...],
    future: Mapping[str, _Expectation] | None,
    discount: Decimal,
) -> _Expectation:
    mass = reward = terminal = truncated = Decimal(0)
    for edge in edges:
        if edge.next_state is None:
            continuation = _TERMINAL
        else:
            continuation = _TRUNCATED if future is None else future[edge.next_state]
        probability = Decimal(edge.probability)
        mass += probability
        reward += probability * (Decimal(edge.reward) + discount * continuation.reward)
        terminal += probability * continuation.terminal
        truncated += probability * continuation.truncated
    return _Expectation(reward / mass, terminal / mass, truncated / mass)


def _record_action(action: str, result: _Expectation) -> ActionValue:
    reward = float(result.reward)
    if not math.isfinite(reward):
        raise EvaluationError(
            f"adaptive policy return for action {action!r} is not finite in binary64"
        )
    return ActionValue(
        action,
        reward,
        str(result.reward.normalize()),
        float(result.terminal),
        float(result.truncated),
    )


def _solve_decision(
    step: int,
    state: str,
    environment: PolicyEnvironment,
    future: Mapping[str, _Expectation] | None,
    discount: Decimal,
    actions: tuple[str, ...],
) -> tuple[StateDecision, _Expectation]:
    outcomes = environment.states[state].actions
    scores = tuple(
        _expect_action(outcomes[action], future, discount) for action in actions
    )
    selected = max(range(len(scores)), key=lambda index: scores[index].reward)
    records = tuple(starmap(_record_action, zip(actions, scores, strict=True)))
    return StateDecision(step, state, records[selected], records), scores[selected]


def solve_adaptive_policy(
    environment: PolicyEnvironment, settings: AdaptivePolicySettings
) -> AdaptivePolicyReport:
    """Maximize finite discounted return with an action per reachable state and step."""
    horizon = min(environment.horizon, settings.max_depth)
    masks = _validate_masks(environment, settings.available_actions)
    schedule = _validate_schedule(
        environment, masks, settings.available_actions_by_step, horizon
    )
    layers, transition_terms = _reachable(
        environment, settings, horizon, masks, schedule
    )
    future: dict[str, _Expectation] | None = None
    reports = []
    evidence_bytes = 0
    with localcontext(_CONTEXT):
        discount = Decimal(environment.discount)
        for step in range(len(layers) - 1, -1, -1):
            current: dict[str, _Expectation] = {}
            decisions = []
            for state in layers[step]:
                decision, current[state] = _solve_decision(
                    step,
                    state,
                    environment,
                    future,
                    discount,
                    _mask_at(masks, schedule, state, step) or environment.actions,
                )
                evidence_bytes += len(encode(decision.to_dict()))
                if evidence_bytes > _MAX_REPORT_BYTES:
                    raise FormatError(
                        f"adaptive policy report exceeds {_MAX_REPORT_BYTES:,} bytes"
                    )
                decisions.append(decision)
            reports.append(decisions)
            future = current
    return AdaptivePolicyReport(
        environment.fingerprint,
        settings.fingerprint,
        horizon,
        transition_terms,
        tuple(item for layer in reversed(reports) for item in layer),
    )


def verify_adaptive_policy(
    environment: PolicyEnvironment,
    settings: AdaptivePolicySettings,
    raw_report: object,
) -> AdaptivePolicyReport:
    """Check the policy seal and recompute every state, action value, and decision."""
    value = fields(
        raw_report,
        "adaptive policy report",
        required={"schema", "summary", "decisions", "sha256"},
    )
    if value["schema"] != _REPORT_SCHEMA:
        raise FormatError(f"adaptive policy report schema must be {_REPORT_SCHEMA!r}")
    summary = value["summary"]
    if not isinstance(summary, dict) or (
        summary.get("environment_sha256") != environment.fingerprint
        or summary.get("settings_sha256") != settings.fingerprint
    ):
        raise ReplayMismatch("adaptive policy environment or settings identity differs")
    decisions = value["decisions"]
    if (
        not isinstance(decisions, list)
        or not 1 <= len(decisions) <= settings.max_state_steps
    ):
        raise ReplayMismatch(
            "adaptive policy decision count exceeds the state step limit"
        )
    saved = {"schema": value["schema"], "summary": summary, "decisions": decisions}
    if value["sha256"] != _seal(saved):
        raise ReplayMismatch("adaptive policy seal differs")
    replayed = solve_adaptive_policy(environment, settings)
    if replayed.fingerprint != value["sha256"]:
        raise ReplayMismatch("adaptive policy decisions or values differ")
    return replayed
