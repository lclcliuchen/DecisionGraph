"""Finite local environments and exact categorical policy objectives."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from random import Random
from types import MappingProxyType
from typing import TypeVar

from .decision import DecisionGraph, Evaluation, EvaluationError
from .experiment import ReplayMismatch
from .formats import encode, fields
from .gradients import LiteralGradient
from .policy_records import (
    MAX_POLICY_HORIZON,
    MAX_POLICY_OUTCOMES,
    MAX_POLICY_SEED,
    PolicyEpisode,
    PolicyStep,
)
from .records import record_id
from .values import FormatError, Kind, Value, identifier, integer, number, scalar_fields

_ENVIRONMENT_SCHEMA = "decisiongraph.policy-environment.v2"
_MAX_BELLMAN_TERMS = 1_000_000


@dataclass(frozen=True, slots=True)
class Transition:
    reward: float
    next_state: str | None
    probability: float


@dataclass(frozen=True, slots=True)
class PolicyState:
    inputs: Mapping[str, Value]
    actions: Mapping[str, tuple[Transition, ...]]


@dataclass(frozen=True, slots=True)
class PolicyEnvironment:
    """A finite state machine with local rewards and weighted transitions."""

    fingerprint: str
    initial: str
    horizon: int
    discount: float
    states: Mapping[str, PolicyState]
    actions: tuple[str, ...]

    @classmethod
    def from_dict(cls, raw: object) -> PolicyEnvironment:
        spec = fields(
            raw,
            "policy environment",
            required={"schema", "initial", "horizon", "discount", "states"},
        )
        if spec["schema"] != _ENVIRONMENT_SCHEMA:
            raise FormatError(
                f"policy environment schema must be {_ENVIRONMENT_SCHEMA!r}"
            )
        initial = identifier(spec["initial"], "environment.initial")
        horizon = integer(spec["horizon"], "environment.horizon", 1, MAX_POLICY_HORIZON)
        discount = number(spec["discount"], "environment.discount")
        if not 0 <= discount <= 1:
            raise FormatError("environment.discount must be between 0 and 1")

        raw_states = spec["states"]
        if not isinstance(raw_states, dict) or not raw_states:
            raise FormatError("environment.states must be a nonempty object")
        states = {
            identifier(name, "environment state ID"): _parse_state(raw_state, name)
            for name, raw_state in raw_states.items()
        }
        actions = _validate_transitions(states, initial, horizon)
        ordered = MappingProxyType(dict(sorted(states.items())))
        normalized = {
            "schema": _ENVIRONMENT_SCHEMA,
            "initial": initial,
            "horizon": horizon,
            "discount": discount,
            "states": {
                name: {
                    "inputs": dict(state.inputs),
                    "actions": {
                        action: [
                            {
                                "reward": edge.reward,
                                "next": edge.next_state,
                                "probability": edge.probability,
                            }
                            for edge in outcomes
                        ]
                        for action, outcomes in state.actions.items()
                    },
                }
                for name, state in ordered.items()
            },
        }
        fingerprint = hashlib.sha256(encode(normalized).encode("ascii")).hexdigest()
        return cls(fingerprint, initial, horizon, discount, ordered, actions)


def _validate_transitions(
    states: Mapping[str, PolicyState], initial: str, horizon: int
) -> tuple[str, ...]:
    if initial not in states:
        raise FormatError(f"initial state {initial!r} is not declared")
    actions = states[initial].actions.keys()
    transitions = 0
    for name, state in states.items():
        if state.actions.keys() != actions:
            raise FormatError(
                f"state {name!r} has a different action set from {initial!r}"
            )
        for action, outcomes in state.actions.items():
            transitions += len(outcomes)
            for edge in outcomes:
                if edge.next_state is not None and edge.next_state not in states:
                    raise FormatError(
                        f"state {name!r} action {action!r} targets unknown state {edge.next_state!r}"
                    )
    if transitions * horizon > _MAX_BELLMAN_TERMS:
        raise FormatError(
            f"environment exceeds {_MAX_BELLMAN_TERMS:,} transition-time terms"
        )
    return tuple(sorted(actions))


def _parse_state(raw: object, name: str) -> PolicyState:
    where = f"state {name!r}"
    spec = fields(raw, where, required={"inputs", "actions"})
    if not isinstance(spec["actions"], dict) or not spec["actions"]:
        raise FormatError(f"{where}.actions must be a nonempty object")
    actions = {}
    for key, raw_edge in spec["actions"].items():
        action = identifier(key, f"{where} action ID")
        actions[action] = _parse_outcomes(raw_edge, f"{where}.{action}")
    return PolicyState(
        scalar_fields(spec["inputs"], f"{where}.inputs"), MappingProxyType(actions)
    )


def _parse_outcomes(raw: object, where: str) -> tuple[Transition, ...]:
    if not isinstance(raw, dict) or "outcomes" not in raw:
        edge = fields(raw, where, required={"reward", "next"})
        weighted = [(edge, 1)]
    else:
        items = fields(raw, where, required={"outcomes"})["outcomes"]
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_POLICY_OUTCOMES:
            raise FormatError(
                f"{where}.outcomes must have between 1 and {MAX_POLICY_OUTCOMES} entries"
            )
        weighted = []
        for item in items:
            edge = fields(
                item, f"{where} outcome", required={"reward", "next", "weight"}
            )
            weight = integer(edge["weight"], f"{where} outcome weight", 1, 2**31 - 1)
            weighted.append((edge, weight))
    total = sum(weight for _, weight in weighted)
    return tuple(
        Transition(
            number(edge["reward"], f"{where}.reward"),
            identifier(edge["next"], f"{where}.next")
            if edge["next"] is not None
            else None,
            weight / total,
        )
        for edge, weight in weighted
    )


def _probabilities(
    evaluation: Evaluation, actions: tuple[str, ...]
) -> Mapping[str, float]:
    logits = [
        number(evaluation.outputs[action], f"logit {action!r}") for action in actions
    ]
    maximum = max(logits)
    weights = [math.exp(logit - maximum) for logit in logits]
    total = math.fsum(weights)
    return MappingProxyType({
        action: weight / total for action, weight in zip(actions, weights, strict=True)
    })


def _finite_sum(values: Iterable[float], where: str) -> float:
    try:
        total = math.fsum(values)
    except (OverflowError, ValueError) as error:
        raise EvaluationError(f"{where} is not finite") from error
    if not math.isfinite(total):
        raise EvaluationError(f"{where} is not finite")
    return total


@dataclass(frozen=True, slots=True)
class PolicyObjective:
    expected_return: float
    gradients: Mapping[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "expected_return": self.expected_return,
            "gradients": dict(self.gradients),
        }


@dataclass(frozen=True, slots=True)
class CategoricalPolicy:
    """Use numerical graph outputs as softmax logits for the declared actions."""

    graph: DecisionGraph
    environment: PolicyEnvironment
    probabilities: Mapping[str, Mapping[str, float]] = field(init=False)
    _evaluations: Mapping[str, Evaluation] = field(init=False, repr=False)
    _distribution: PolicyDistribution = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.graph.output_kinds.keys() != set(self.environment.actions):
            raise FormatError("graph outputs must match all environment action names")
        if any(kind is not Kind.NUMBER for kind in self.graph.output_kinds.values()):
            raise FormatError("policy graph outputs must be numeric logits")
        evaluations: dict[str, Evaluation] = {}
        for name, state in self.environment.states.items():
            try:
                evaluations[name] = self.graph.evaluate(state.inputs)
            except (EvaluationError, FormatError) as error:
                raise EvaluationError(f"policy state {name!r}: {error}") from error
        object.__setattr__(self, "_evaluations", MappingProxyType(evaluations))
        object.__setattr__(
            self,
            "probabilities",
            MappingProxyType({
                state: _probabilities(evaluated, self.environment.actions)
                for state, evaluated in evaluations.items()
            }),
        )
        object.__setattr__(
            self,
            "_distribution",
            PolicyDistribution(
                self.graph.fingerprint,
                self.environment,
                self.probabilities,
            ),
        )

    def _value_table(self) -> list[dict[str, float]]:
        return self._distribution._value_table()

    def _logit_adjoints(
        self, values: list[dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        environment = self.environment
        adjoints = {
            name: dict.fromkeys(environment.actions, 0.0) for name in environment.states
        }
        # Mass includes both probability of reaching a state and the discount
        # so each remaining-horizon value is differentiated once per visit.
        masses = {environment.initial: 1.0}
        for remaining in range(environment.horizon, 0, -1):
            arrivals: dict[str, float] = defaultdict(float)
            for name, mass in masses.items():
                for action, probability in self.probabilities[name].items():
                    weight = mass * probability
                    if not weight:
                        continue
                    outcomes = environment.states[name].actions[action]
                    q_value = self._distribution._action_value(
                        outcomes, values[remaining - 1]
                    )
                    # Scale each term before subtracting. Q - V can overflow
                    # even when the discounted contribution is finite.
                    change = weight * q_value - weight * values[remaining][name]
                    adjoints[name][action] += change
                    for edge in outcomes:
                        arrival = weight * environment.discount * edge.probability
                        if edge.next_state is not None and arrival:
                            arrivals[edge.next_state] += arrival
            masses = arrivals
            if not masses:
                break
        return adjoints

    def objective(self, parameters: Iterable[str] = ()) -> PolicyObjective:
        """Return the initial state's expectation and its named literal gradients."""
        gradients = LiteralGradient(self.graph, parameters)
        values = self._value_table()
        expected = values[-1][self.environment.initial]
        if not gradients.initial:
            return PolicyObjective(expected, MappingProxyType({}))
        adjoints = self._logit_adjoints(values)
        state_gradients = [
            gradients.apply(evaluation, adjoints[state])
            for state, evaluation in self._evaluations.items()
        ]
        combined = {
            name: _finite_sum(
                (gradient[name] for gradient in state_gradients),
                f"gradient of {name!r}",
            )
            for name in gradients.initial
        }
        return PolicyObjective(expected, MappingProxyType(combined))

    def sample(self, episode_id: str, *, seed: int) -> PolicyEpisode:
        return self._distribution.sample(episode_id, seed=seed)

    def verify(self, trace: PolicyEpisode) -> None:
        self._distribution.verify(trace)


@dataclass(frozen=True, slots=True)
class PolicyDistribution:
    """Frozen action probabilities with the common policy replay contract."""

    fingerprint: str
    environment: PolicyEnvironment
    probabilities: Mapping[str, Mapping[str, float]]

    def _outcome_value(self, edge: Transition, futures: Mapping[str, float]) -> float:
        if edge.next_state is None:
            return edge.reward
        return edge.reward + self.environment.discount * futures[edge.next_state]

    def _action_value(
        self, outcomes: tuple[Transition, ...], futures: Mapping[str, float]
    ) -> float:
        if len(outcomes) == 1:
            return self._outcome_value(outcomes[0], futures)
        return math.fsum(
            edge.probability * self._outcome_value(edge, futures) for edge in outcomes
        )

    def _value_table(self) -> list[dict[str, float]]:
        environment = self.environment
        values = [dict.fromkeys(environment.states, 0.0)]
        for _ in range(environment.horizon):
            future = values[-1]
            values.append({
                name: _finite_sum(
                    (
                        probability * self._action_value(state.actions[action], future)
                        for action, probability in self.probabilities[name].items()
                        if probability
                    ),
                    f"expected return at state {name!r}",
                )
                for name, state in environment.states.items()
            })
        return values

    def sample(self, episode_id: str, *, seed: int) -> PolicyEpisode:
        """Sample one reproducible trajectory without altering the policy."""
        return _sample_trajectory(
            self.environment,
            episode_id,
            seed,
            fingerprint=self.fingerprint,
            horizon=self.environment.horizon,
            probability_row=lambda state, _step: self.probabilities[state],
        )

    def verify(self, trace: PolicyEpisode) -> None:
        """Replay the seed and check every action, transition, and reward."""
        _verify_trajectory(
            trace,
            self.fingerprint,
            self.environment.fingerprint,
            lambda: self.sample(trace.id, seed=trace.seed),
        )


def _sample_trajectory(
    environment: PolicyEnvironment,
    episode_id: str,
    seed: int,
    *,
    fingerprint: str,
    horizon: int,
    probability_row: Callable[[str, int], Mapping[str, float]],
) -> PolicyEpisode:
    episode_id = record_id(episode_id)
    seed = integer(seed, "policy seed", 0, MAX_POLICY_SEED)
    rng = Random(seed)
    name = environment.initial
    steps = []
    rewards = []
    discount = 1.0
    for step in range(horizon):
        draw = rng.random()
        probabilities = probability_row(name, step)
        action = _choose(probabilities.items(), draw)
        outcomes = environment.states[name].actions[action]
        outcome_draw = rng.random() if len(outcomes) > 1 else None
        outcome = (
            _choose(enumerate(edge.probability for edge in outcomes), outcome_draw)
            if outcome_draw is not None
            else 0
        )
        edge = outcomes[outcome]
        steps.append(
            PolicyStep(
                name,
                action,
                draw,
                probabilities[action],
                outcome,
                outcome_draw,
                edge.probability,
                edge.reward,
                edge.next_state,
            )
        )
        rewards.append(discount * edge.reward)
        if edge.next_state is None:
            break
        name = edge.next_state
        discount *= environment.discount
    return PolicyEpisode(
        episode_id,
        fingerprint,
        environment.fingerprint,
        seed,
        tuple(steps),
        _finite_sum(rewards, "sampled discounted return"),
    )


def _verify_trajectory(
    trace: PolicyEpisode,
    policy_fingerprint: str,
    environment_fingerprint: str,
    sample: Callable[[], PolicyEpisode],
) -> None:
    where = f"policy episode {trace.id!r}"
    if trace.graph_fingerprint != policy_fingerprint:
        raise ReplayMismatch(f"{where} has a different graph fingerprint")
    if trace.environment_fingerprint != environment_fingerprint:
        raise ReplayMismatch(f"{where} has a different environment fingerprint")
    expected = sample()
    if len(trace.steps) != len(expected.steps):
        raise ReplayMismatch(f"{where} has a different number of steps")
    for index, (saved, actual) in enumerate(
        zip(trace.steps, expected.steps, strict=True), 1
    ):
        if saved != actual:
            raise ReplayMismatch(f"{where} step {index} differs")
    if trace.discounted_return != expected.discounted_return:
        raise ReplayMismatch(f"{where} has a different discounted return")


_Choice = TypeVar("_Choice", str, int)


def _choose(probabilities: Iterable[tuple[_Choice, float]], draw: float) -> _Choice:
    last_positive: _Choice | None = None
    for choice, probability in probabilities:
        if not probability:
            continue
        last_positive = choice
        if draw < probability:
            return choice
        draw -= probability
    # A normalized total can round a fraction below one.
    assert last_positive is not None
    return last_positive
