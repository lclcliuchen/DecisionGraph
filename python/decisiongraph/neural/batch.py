"""Batched differentiable Bellman values for finite weighted environments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from decisiongraph.decision import EvaluationError
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.values import FormatError, number

from .actor import NeuralActor, _masked_action_logits, encode_states
from .specification import MAX_ENVIRONMENTS, ActorSpec

_MAX_TRANSITION_STEPS = 2_000_000
_MAX_ENCODED_CELLS = 4_000_000


@dataclass(frozen=True, slots=True)
class EnvironmentBatch:
    """Packed independent state machines with one shared actor definition."""

    spec: ActorSpec
    environment_fingerprints: tuple[str, ...]
    features: torch.Tensor
    _sources: torch.Tensor
    _destinations: torch.Tensor
    _action_indices: torch.Tensor
    _weights: torch.Tensor
    _rewards: torch.Tensor
    _discounts: torch.Tensor
    _initial: torch.Tensor
    _horizons: torch.Tensor
    _maximum_horizon: int

    @classmethod
    def compile(
        cls,
        spec: ActorSpec,
        environments: Sequence[PolicyEnvironment],
    ) -> EnvironmentBatch:
        if not 1 <= len(environments) <= MAX_ENVIRONMENTS:
            raise FormatError(
                f"batch must contain 1 to {MAX_ENVIRONMENTS} environments"
            )
        state_count = sum(len(environment.states) for environment in environments)
        max_horizon = max(environment.horizon for environment in environments)
        transitions = sum(
            len(outcomes)
            for environment in environments
            for state in environment.states.values()
            for outcomes in state.actions.values()
        )
        if transitions * max_horizon > _MAX_TRANSITION_STEPS:
            raise FormatError(
                f"batch exceeds {_MAX_TRANSITION_STEPS:,} transition-time cells"
            )
        if state_count * spec.input_width > _MAX_ENCODED_CELLS:
            raise FormatError(
                f"batch exceeds {_MAX_ENCODED_CELLS:,} encoded input cells"
            )

        rows: list[tuple[float, ...]] = []
        sources, destinations, actions = [], [], []
        probabilities, rewards, discounts = [], [], []
        initial, horizons = [], []
        action_count = len(spec.actions)
        for environment in environments:
            states = {
                name: index for index, name in enumerate(environment.states, len(rows))
            }
            try:
                rows.extend(encode_states(spec, environment))
            except FormatError as error:
                raise FormatError(
                    f"environment {environment.fingerprint}: {error}"
                ) from error
            initial.append(states[environment.initial])
            horizons.extend([environment.horizon] * len(states))
            for name, state in environment.states.items():
                source = states[name]
                for offset, action in enumerate(spec.actions):
                    for outcome in state.actions[action]:
                        sources.append(source)
                        actions.append(source * action_count + offset)
                        if outcome.next_state is None:
                            destinations.append(state_count)
                            discounts.append(0.0)
                        else:
                            destinations.append(states[outcome.next_state])
                            discounts.append(environment.discount)
                        probabilities.append(outcome.probability)
                        rewards.append(outcome.reward)
        # A single sentinel beyond the last real state has zero continuation value.
        horizons.append(0)
        return cls(
            spec,
            tuple(environment.fingerprint for environment in environments),
            torch.tensor(rows, dtype=torch.float64, device="cpu"),
            torch.tensor(sources, dtype=torch.long, device="cpu"),
            torch.tensor(destinations, dtype=torch.long, device="cpu"),
            torch.tensor(actions, dtype=torch.long, device="cpu"),
            torch.tensor(probabilities, dtype=torch.float64, device="cpu"),
            torch.tensor(rewards, dtype=torch.float64, device="cpu"),
            torch.tensor(discounts, dtype=torch.float64, device="cpu"),
            torch.tensor(initial, dtype=torch.long, device="cpu"),
            torch.tensor(horizons, dtype=torch.long, device="cpu"),
            max_horizon,
        )

    def returns_from_logits(
        self,
        logits: torch.Tensor,
        *,
        entropy_weight: float = 0,
        available: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute each initial state's model-based return, with an optional entropy bonus."""
        state_count = self.features.shape[0]
        if tuple(logits.shape) != (state_count, len(self.spec.actions)):
            raise FormatError(
                "logit shape does not match the batch's state and action dimensions"
            )
        if logits.device.type != "cpu" or logits.dtype != torch.float64:
            raise FormatError("batch logits must use CPU float64")
        entropy_weight = number(entropy_weight, "entropy weight")
        if entropy_weight < 0:
            raise FormatError("entropy weight must be nonnegative")
        masked = _masked_action_logits(logits, available)
        policies = masked.softmax(dim=-1)
        weight = self._weights * policies.flatten().index_select(
            0, self._action_indices
        )
        base = torch.zeros(state_count + 1, dtype=torch.float64, device="cpu")
        rewards = base.index_add(0, self._sources, weight * self._rewards)
        if entropy_weight:
            log_probabilities = masked.log_softmax(dim=-1)
            log_probabilities = torch.where(
                log_probabilities.isfinite(), log_probabilities, 0.0
            )
            entropy = -(policies * log_probabilities).sum(dim=-1)
            rewards = rewards + torch.cat((entropy * entropy_weight, base[-1:]))
        continuation = weight * self._discounts
        values = rewards
        for horizon in range(2, self._maximum_horizon + 1):
            future = continuation * values.index_select(0, self._destinations)
            candidate = rewards.index_add(0, self._sources, future)
            values = torch.where(self._horizons >= horizon, candidate, values)
        if not torch.isfinite(values).all().item():
            raise EvaluationError("neural policy return is not finite")
        return values.index_select(0, self._initial)

    def returns(self, actor: NeuralActor, *, entropy_weight: float = 0) -> torch.Tensor:
        if actor.spec != self.spec:
            raise FormatError(
                "actor specification does not match the environment batch"
            )
        return self.returns_from_logits(
            actor(self.features), entropy_weight=entropy_weight
        )
