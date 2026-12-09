"""Check training-only guards and deterministic continuation of conservative replay."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.policy import PolicyEnvironment
from decisiongraph.values import FormatError

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from decisiongraph.neural import (
        AdaptiveReplaySettings,
        AdaptiveReplayTrainer,
        ConservativeReplayCheckpoint,
        ConservativeReplaySettings,
        ConservativeReplayTrainer,
        PolicyTrainer,
        ReplayBuffer,
        ReplayTrainer,
        TrainerSpec,
        evaluate_actor,
    )

pytestmark = pytest.mark.skipif(
    torch is None, reason="optional PyTorch backend is not installed"
)
_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def verified_replay(tmp_path):
    spec = replace(
        TrainerSpec.from_dict(_read("service.neural.trainer.json")),
        seed=17,
        batch_size=3,
        gradient_clip=1_000_000.0,
    )
    envs = [
        PolicyEnvironment.from_dict(_read(name))
        for name in ("service.replay.environment.json", "service.neural.uncertain.json")
    ]
    source = PolicyTrainer(replace(spec, seed=23), envs).checkpoint()
    behavior = source.actor()
    buffer = ReplayBuffer.create(tmp_path / "replay.sqlite3", capacity=16)
    for environment, count in zip(envs, (6, 2), strict=True):
        policy = behavior.bind(environment)
        episodes = [policy.sample(f"sample-{seed}", seed=seed) for seed in range(count)]
        buffer.append(source, environment, episodes)
    sampler = AdaptiveReplaySettings.from_dict(_read("service.adaptive-replay.json"))
    guard = ConservativeReplaySettings.from_dict(
        _read("service.conservative-replay.json")
    )
    return spec, envs, buffer, sampler, guard


def _probabilities(actor, environments):
    return [actor.bind(item).probabilities for item in environments]


def _maximum_kl(reference, proposed):
    return max(
        math.fsum(
            mass * math.log(mass / proposed_env[state][action])
            for action, mass in row.items()
        )
        for reference_env, proposed_env in zip(reference, proposed, strict=True)
        for state, row in reference_env.items()
    )


def test_training_guards_preserve_exact_returns_and_use_corrected_replay(
    verified_replay,
):
    spec, environments, buffer, sampler, settings = verified_replay
    trainer = ConservativeReplayTrainer(
        spec, environments, buffer, sampler=sampler, settings=settings
    )
    plain = AdaptiveReplayTrainer(spec, environments, buffer, settings=sampler)
    assert trainer.sampling_plan().to_dict() == plain.sampling_plan().to_dict()
    first_unconstrained = plain.step()
    initial = trainer.evaluate()
    initial_policy = _probabilities(trainer.actor, environments)
    previous = initial
    previous_policy = initial_policy
    for index in range(8):
        update = trainer.step()
        if not index:
            assert update.sampled_objective == first_unconstrained
        if update.accepted is None:
            break
        evaluated = trainer.evaluate()
        accepted = update.accepted
        assert accepted.before == previous.returns
        assert accepted.after == evaluated.returns
        assert all(
            new >= old - 1e-11
            for new, old in zip(evaluated.returns, previous.returns, strict=True)
        )
        assert evaluated.mean_return > previous.mean_return
        policy = _probabilities(trainer.actor, environments)
        assert accepted.step_kl == pytest.approx(
            _maximum_kl(previous_policy, policy), abs=1e-13
        )
        assert accepted.anchor_kl == pytest.approx(
            _maximum_kl(initial_policy, policy), abs=1e-13
        )
        assert accepted.step_kl <= settings.max_step_kl
        assert accepted.anchor_kl <= settings.max_anchor_kl
        previous = evaluated
        previous_policy = policy
    assert trainer.completed_steps >= 3
    assert trainer.evaluate().mean_return - initial.mean_return > 0.05
    assert trainer.actor.fingerprint != initial.graph_fingerprint


def test_checkpoint_restores_next_draws_and_guarded_training_bytes(
    verified_replay, tmp_path
):
    spec, envs, buffer, sampler, settings = verified_replay
    continuous = ConservativeReplayTrainer(
        spec, envs, buffer, sampler=sampler, settings=settings
    )
    first = continuous.fit(3)
    assert all(item.accepted is not None for item in first)
    next_plan = continuous.sampling_plan().to_dict()
    rest = continuous.fit(5)
    split = ConservativeReplayTrainer(
        spec, envs, buffer, sampler=sampler, settings=settings
    )
    assert split.fit(3) == first
    intermediate = tmp_path / "intermediate.json"
    split.checkpoint().save(intermediate)
    original = ConservativeReplayCheckpoint.load(intermediate)
    resumed = ConservativeReplayTrainer(
        spec, list(reversed(envs)), buffer, checkpoint=original
    )
    assert resumed.sampling_plan().to_dict() == next_plan
    assert resumed.fit(5) == rest
    joined, resumed_path = tmp_path / "joined.json", tmp_path / "resumed.json"
    continuous.checkpoint().save(joined)
    resumed.checkpoint().save(resumed_path)
    assert joined.read_bytes() == resumed_path.read_bytes()

    with pytest.raises(FormatError, match="guard settings differ"):
        ConservativeReplayTrainer(
            spec,
            envs,
            buffer,
            checkpoint=original,
            settings=replace(settings, max_backtracks=1),
        )
    mutated = json.loads(intermediate.read_text(encoding="utf-8"))
    mutated["guard"]["max_anchor_kl"] = 0.1
    with pytest.raises(FormatError, match="checkpoint SHA-256 differs"):
        ConservativeReplayCheckpoint.from_dict(mutated)


def test_rejected_attempt_does_not_advance_actor_adam_or_draws(verified_replay):
    spec, envs, buffer, sampler, settings = verified_replay
    strict = replace(settings, max_step_kl=1e-30, max_anchor_kl=1e-30, max_backtracks=0)
    trainer = ConservativeReplayTrainer(
        spec, envs, buffer, sampler=sampler, settings=strict
    )
    original = trainer.checkpoint().to_dict()
    plan = trainer.sampling_plan().to_dict()
    (failure,) = trainer.fit(2)
    assert failure.to_dict()["status"] == "stalled"
    assert failure.completed_steps == 0
    assert trainer.checkpoint().to_dict() == original
    assert trainer.sampling_plan().to_dict() == plan


def test_frozen_conservative_checkpoint_improves_both_heldout_cases(verified_replay):
    spec, environments, buffer, sampler, settings = verified_replay
    initial = PolicyTrainer(spec, environments).actor
    static = ReplayTrainer(spec, environments, buffer, priority_alpha=0.75)
    adaptive = AdaptiveReplayTrainer(spec, environments, buffer, settings=sampler)
    conservative = ConservativeReplayTrainer(
        spec, environments, buffer, sampler=sampler, settings=settings
    )
    for method in (static, adaptive, conservative):
        method.fit(8)
    for name in (
        "service.policy.environment.json",
        "service.replay.shifted-holdout.json",
    ):
        environment = PolicyEnvironment.from_dict(_read(name))
        assert (
            environment.fingerprint
            not in conservative.evaluate().environment_fingerprints
        )
        selected = evaluate_actor(conservative.actor, (environment,)).mean_return
        assert all(
            selected > evaluate_actor(actor, (environment,)).mean_return
            for actor in (initial, static.actor, adaptive.actor)
        )
