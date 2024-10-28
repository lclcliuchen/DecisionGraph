"""Score-function differentiation for sampled finite-environment actor rollouts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import torch

from ldp.decision import EvaluationError
from ldp.policy import _finite_sum
from ldp.policy_batch_checkpoint import MAX_BATCH_EPISODES
from ldp.policy_records import PolicyEpisode
from ldp.policy_training_math import _weighted_returns
from ldp.values import FormatError

from .actor import NeuralActor
from .on_policy_plan import NeuralRolloutDomain, PreparedDomain


def reward_to_go(episode: PolicyEpisode, discount: float) -> tuple[float, ...]:
    """Return one relative discounted reward sum per recorded decision."""
    future = 0.0
    result = []
    for step in reversed(episode.steps):
        future = _finite_sum(
            (step.reward, discount * future), "neural policy reward to go"
        )
        result.append(future)
    return tuple(reversed(result))


def _sampled_objective(
    actor: NeuralActor,
    domains: Mapping[str, PreparedDomain],
    samples: Sequence[tuple[str, PolicyEpisode]],
    *,
    baseline_values: Mapping[str, list[dict[str, float]]] | None = None,
) -> torch.Tensor:
    grouped: dict[str, list[PolicyEpisode]] = defaultdict(list)
    for name, trace in samples:
        grouped[name].append(trace)
    terms = []
    actions = {name: index for index, name in enumerate(actor.spec.actions)}
    for name, episodes in sorted(grouped.items()):
        domain = domains[name]
        environment = domain.domain.environment
        states = {state: index for index, state in enumerate(environment.states)}
        rows: list[int] = []
        columns: list[int] = []
        coefficients: list[float] = []
        for episode in episodes:
            rows.extend(states[step.state] for step in episode.steps)
            columns.extend(actions[step.action] for step in episode.steps)
            if baseline_values is None:
                coefficients.extend(
                    (environment.discount**time / len(samples)) * future
                    for time, future in enumerate(
                        reward_to_go(episode, environment.discount)
                    )
                )
            else:
                coefficients.extend(
                    _weighted_returns(
                        episode, environment, baseline_values[name], len(samples)
                    )
                )
        logits = domain.logits(actor).log_softmax(dim=-1)
        selected = logits[rows, columns]
        if not selected.isfinite().all().item():
            raise EvaluationError(
                "on-policy sampled action log probabilities are not finite"
            )
        weights = torch.tensor(coefficients, dtype=torch.float64, device="cpu")
        terms.append((selected * weights).sum())
    return torch.stack(terms).sum()


def on_policy_objective(
    actor: NeuralActor,
    domain: NeuralRolloutDomain,
    episodes: Sequence[PolicyEpisode],
    *,
    value_baseline: bool = False,
) -> torch.Tensor:
    """Differentiable return-weighted log probability of verified actor rollouts."""
    if not 1 <= len(episodes) <= MAX_BATCH_EPISODES:
        raise FormatError(
            "on-policy objective requires a bounded nonempty episode batch"
        )
    if not isinstance(value_baseline, bool):
        raise FormatError("neural on-policy value_baseline must be a boolean")
    if len({item.id for item in episodes}) != len(episodes) or len({
        item.seed for item in episodes
    }) != len(episodes):
        raise FormatError("on-policy objective requires unique episode IDs and seeds")
    prepared = PreparedDomain.compile(domain, actor.spec)
    policy = prepared.distribution(actor)
    for item in episodes:
        policy.verify(item)
    baseline_values = {"domain": policy._value_table()} if value_baseline else None
    return _sampled_objective(
        actor,
        {"domain": prepared},
        [("domain", item) for item in episodes],
        baseline_values=baseline_values,
    )
