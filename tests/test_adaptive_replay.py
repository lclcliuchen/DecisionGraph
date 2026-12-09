"""Verify adaptive replay proposals, corrections and checkpoint continuation."""

import hashlib
import json
import math
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from random import Random

import pytest

from decisiongraph.cli import main
from decisiongraph.policy import PolicyEnvironment
from decisiongraph.values import FormatError

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from decisiongraph.neural._adaptive_sampling import (
        PriorityMode,
        ReplayCandidate,
        ReplayProposal,
    )
    from decisiongraph.neural.adaptive_replay import (
        AdaptiveReplayCheckpoint,
        AdaptiveReplaySettings,
        AdaptiveReplayTrainer,
    )
    from decisiongraph.neural.replay_buffer import ReplayBuffer
    from decisiongraph.neural.specification import TrainerSpec
    from decisiongraph.neural.training import PolicyTrainer, evaluate_actor

pytestmark = pytest.mark.skipif(
    torch is None, reason="optional PyTorch backend is not installed"
)
_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def replay_data(tmp_path):
    spec = replace(
        TrainerSpec.from_dict(_read("service.neural.trainer.json")),
        seed=17,
        batch_size=3,
        gradient_clip=1_000_000.0,
    )
    environments = [
        PolicyEnvironment.from_dict(_read(name))
        for name in ("service.replay.environment.json", "service.neural.uncertain.json")
    ]
    checkpoint = PolicyTrainer(replace(spec, seed=23), environments).checkpoint()
    behavior = checkpoint.actor()
    buffer = ReplayBuffer.create(tmp_path / "experience.sqlite3", capacity=16)
    for environment, count in zip(environments, (6, 2), strict=True):
        distribution = behavior.bind(environment)
        buffer.append(
            checkpoint,
            environment,
            (
                distribution.sample(f"episode-{seed}", seed=seed)
                for seed in range(count)
            ),
        )
    settings = AdaptiveReplaySettings.from_dict(_read("service.adaptive-replay.json"))
    return spec, environments, checkpoint, settings, buffer


def _expected_return(actor, environment):
    probabilities = actor.bind(environment).probabilities

    @cache
    def value(state, remaining):
        if state is None or not remaining:
            return Fraction()
        return sum(
            Fraction(probability)
            * sum(
                Fraction(edge.probability)
                * (
                    Fraction(edge.reward)
                    + Fraction(environment.discount)
                    * value(edge.next_state, remaining - 1)
                )
                for edge in environment.states[state].actions[action]
            )
            for action, probability in probabilities[state].items()
        )

    return value(environment.initial, environment.horizon)


def _logged_value(episode, distribution):
    ratios = Fraction(1)
    total = Fraction()
    action_scores = dict.fromkeys(distribution.environment.actions, Fraction())
    derivative = dict.fromkeys(distribution.environment.actions, Fraction())
    for time, step in enumerate(episode.steps):
        row = distribution.probabilities[step.state]
        ratios *= Fraction(row[step.action]) / Fraction(step.probability)
        term = (
            ratios
            * Fraction(step.reward)
            * Fraction(distribution.environment.discount) ** time
        )
        total += term
        for action, probability in row.items():
            derivative[action] += int(action == step.action) - Fraction(probability)
            action_scores[action] += term * derivative[action]
    return total, action_scores


def _seed(spec, plan):
    payload = f"adaptive-replay:{spec.seed}:{plan.step}:{plan.buffer_fingerprint}:{plan.sampler_fingerprint}"
    return Random(hashlib.sha256(payload.encode("ascii")).digest())


def test_adaptive_replay_cli_resumes_and_scores_exact_checkpoint(
    replay_data, tmp_path, capsys
):
    spec, environments, _, settings, buffer = replay_data
    settings_file = tmp_path / "trainer.json"
    settings_file.write_text(json.dumps(spec.to_dict()), encoding="utf-8")
    plan = [
        str(_EXAMPLES / name)
        for name in ("service.replay.environment.json", "service.neural.uncertain.json")
    ]
    inputs = [
        str(settings_file),
        str(_EXAMPLES / "service.adaptive-replay.json"),
        str(tmp_path / "experience.sqlite3"),
    ]
    first, resumed = (tmp_path / name for name in ("first.json", "resumed.json"))
    assert (
        main([
            "neural-adaptive-replay-train",
            *inputs,
            str(first),
            *plan,
            "--steps",
            "1",
        ])
        == 0
    )
    initial = json.loads(capsys.readouterr().out)
    assert initial["completed_steps"] == 1
    assert initial["next_batch"]["sampled_environments"] == 2
    assert (
        main([
            "neural-adaptive-replay-train",
            *inputs,
            str(resumed),
            *plan,
            "--steps",
            "1",
            "--resume",
            str(first),
        ])
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    direct = AdaptiveReplayTrainer(spec, environments, buffer, settings=settings)
    direct.fit(2)
    assert (
        AdaptiveReplayCheckpoint.load(resumed).to_dict()
        == direct.checkpoint().to_dict()
    )
    assert main(["neural-adaptive-replay-evaluate", str(resumed), *plan]) == 0
    assert json.loads(capsys.readouterr().out) == receipt["final"]


def _draw_reference(proposal, rng):
    ticket = rng.randrange(sum(proposal.masses))
    for candidate, mass in zip(proposal.candidates, proposal.masses, strict=True):
        if ticket < mass:
            return candidate.index, mass
        ticket -= mass
    pytest.fail("proposal failed to cover the integer ticket range")


def test_proposals_draws_corrections_and_adam_use_the_refreshed_target(replay_data):
    spec, environments, _, settings, buffer = replay_data
    trainer = AdaptiveReplayTrainer(spec, environments, buffer, settings=settings)
    before = trainer.sampling_plan()
    assert before.mode == "stratified"
    assert before.summary()["sampled_environments"] == 2
    assert sorted(len(item.candidates) for item in before.proposals) == [2, 6]
    lookup = {item.fingerprint: item for item in environments}
    rng = _seed(spec, before)
    snapshot = buffer.snapshot()
    reference_draws = []
    expectation = Fraction()
    balanced_value = Fraction()
    for group, quota in zip(before.proposals, (2, 1), strict=True):
        model = lookup[group.environment_fingerprint]
        expected = _expected_return(trainer.actor, model)
        assert group.target_expected_return == pytest.approx(float(expected), abs=1e-13)
        errors = [
            1 + abs(item.logged_return - float(expected)) for item in group.candidates
        ]
        target_proposal = [
            0.1 / len(errors) + 0.9 * item / math.fsum(errors) for item in errors
        ]
        actual = [float(Fraction(mass, group.total_mass)) for mass in group.masses]
        assert actual == pytest.approx(target_proposal, abs=1e-14)

        distribution = trainer.actor.bind(model)
        for candidate, mass in zip(group.candidates, group.masses, strict=True):
            recorded = snapshot.experiences[candidate.index].episode
            value, _ = _logged_value(recorded, distribution)
            probability = Fraction(mass, group.total_mass)
            correction = Fraction(
                group.total_mass, 2 * quota * len(group.candidates) * mass
            )
            expectation += quota * probability * correction * value
            balanced_value += value / (2 * len(group.candidates))
        for _ in range(quota):
            selected, mass = _draw_reference(group, rng)
            reference_draws.append((
                selected,
                Fraction(mass, group.total_mass),
                Fraction(group.total_mass, 2 * quota * len(group.candidates) * mass),
            ))
    assert balanced_value == expectation
    assert [item.index for item in before.draws] == [
        item[0] for item in reference_draws
    ]
    assert [item.conditional_probability for item in before.draws] == [
        float(item[1]) for item in reference_draws
    ]
    assert [item.objective_weight for item in before.draws] == [
        float(item[2]) for item in reference_draws
    ]

    objective = Fraction()
    gradient = dict.fromkeys(spec.actor.actions, Fraction())
    for index, _, coefficient in reference_draws:
        episode = snapshot.experiences[index].episode
        value, scores = _logged_value(
            episode, trainer.actor.bind(lookup[episode.environment_fingerprint])
        )
        objective += coefficient * value
        for action, score in scores.items():
            gradient[action] += coefficient * score
    assert trainer.step() == pytest.approx(float(objective), abs=1e-12)
    first, _ = trainer.checkpoint().neural_checkpoint.moments()
    output_bias = first[f"biases.{len(trainer.actor.biases) - 1}"].tolist()
    assert output_bias == pytest.approx(
        [float(gradient[action] / 10) for action in spec.actor.actions], abs=1e-12
    )
    after = trainer.sampling_plan()
    assert before.actor_fingerprint != after.actor_fingerprint
    assert any(
        previous.masses != updated.masses
        for previous, updated in zip(before.proposals, after.proposals, strict=True)
    )
    assert [
        sum(
            item.environment_fingerprint == group.environment_fingerprint
            for item in after.draws
        )
        for group in after.proposals
    ] == [1, 2]


def test_hierarchical_draw_and_census_assign_equal_environment_objective(replay_data):
    spec, environments, _, settings, buffer = replay_data
    small_spec = replace(spec, batch_size=1)
    small = AdaptiveReplayTrainer(small_spec, environments, buffer, settings=settings)
    plan = small.sampling_plan()
    assert plan.mode == "hierarchical"
    rng = _seed(small_spec, plan)
    group = plan.proposals[rng.randrange(2)]
    expected, mass = _draw_reference(group, rng)
    (chosen,) = plan.draws
    assert chosen.index == expected
    assert chosen.objective_weight == group.total_mass / (len(group.candidates) * mass)

    census = AdaptiveReplayTrainer(
        replace(spec, batch_size=8), environments, buffer, settings=settings
    ).sampling_plan()
    assert census.mode == "census"
    assert len(census.draws) == 8
    assert all(item.conditional_probability is None for item in census.draws)
    assert all(
        math.fsum(
            item.objective_weight
            for item in census.draws
            if item.environment_fingerprint == group.environment_fingerprint
        )
        == 0.5
        for group in census.proposals
    )


def test_rank_ties_floor_and_large_surprises_have_auditable_integer_masses():
    items = tuple(
        ReplayCandidate(index, str(index), index, reward)
        for index, reward in enumerate((9.0, 2.0, -2.0, 0.0))
    )
    settings = AdaptiveReplaySettings(
        priority=PriorityMode.RANK, alpha=1, uniform_mass=0.2
    )
    grouped = ReplayProposal.build("fixture", 0, items, settings)
    assert grouped.masses[1] == grouped.masses[2]
    nominal = [1, 0.4, 0.4, 0.25]
    expected = [0.05 + 0.8 * value / sum(nominal) for value in nominal]
    assert [item / grouped.total_mass for item in grouped.masses] == pytest.approx(
        expected, abs=1e-14
    )

    extreme = (
        ReplayCandidate(0, "large", 0, 1e308),
        ReplayCandidate(1, "zero", 1, -1e308),
    )
    proposal = ReplayProposal.build(
        "fixture", -1e308, extreme, AdaptiveReplaySettings(alpha=1)
    )
    assert [item / proposal.total_mass for item in proposal.masses] == pytest.approx(
        [0.95, 0.05], abs=1e-14
    )


def test_checkpoint_resume_replays_next_batch_weights_and_heldout_returns(
    replay_data, tmp_path
):
    spec, environments, checkpoint, settings, buffer = replay_data
    continuous = AdaptiveReplayTrainer(spec, environments, buffer, settings=settings)
    first = continuous.fit(3)
    next_batch = continuous.sampling_plan().to_dict()
    later = continuous.fit(5)
    split = AdaptiveReplayTrainer(spec, environments, buffer, settings=settings)
    assert split.fit(3) == first
    path = tmp_path / "step3.json"
    split.checkpoint().save(path)
    loaded = AdaptiveReplayCheckpoint.load(path)
    resumed = AdaptiveReplayTrainer(
        spec, tuple(reversed(environments)), buffer, checkpoint=loaded
    )
    assert resumed.sampling_plan().to_dict() == next_batch
    assert resumed.fit(5) == later
    joined_path, split_path = tmp_path / "joined.json", tmp_path / "resumed.json"
    continuous.checkpoint().save(joined_path)
    resumed.checkpoint().save(split_path)
    assert joined_path.read_bytes() == split_path.read_bytes()

    holdout = PolicyEnvironment.from_dict(_read("service.policy.environment.json"))
    measured = evaluate_actor(resumed.actor, [holdout])
    assert measured.mean_return == pytest.approx(
        float(_expected_return(resumed.actor, holdout)), abs=1e-13
    )
    assert evaluate_actor(continuous.actor, [holdout]).to_dict() == measured.to_dict()

    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["sampler"]["alpha"] = 0.3
    with pytest.raises(FormatError, match="checkpoint SHA-256 differs"):
        AdaptiveReplayCheckpoint.from_dict(changed)
    with pytest.raises(FormatError, match="sampler settings differ"):
        AdaptiveReplayTrainer(
            spec,
            environments,
            buffer,
            settings=replace(settings, alpha=0.3),
            checkpoint=loaded,
        )

    environment = environments[0]
    distribution = checkpoint.actor().bind(environment)
    buffer.append(checkpoint, environment, [distribution.sample("new-data", seed=99)])
    with pytest.raises(FormatError, match="buffer fingerprint differs"):
        AdaptiveReplayTrainer(spec, environments, buffer, checkpoint=loaded)


def test_sampler_respects_refresh_budget_and_environment_contracts(replay_data):
    spec, environments, _, settings, buffer = replay_data
    with pytest.raises(FormatError, match="transition terms"):
        AdaptiveReplayTrainer(
            spec, environments, buffer, settings=replace(settings, max_priority_terms=1)
        )
    with pytest.raises(FormatError, match="uniquely match the buffer"):
        AdaptiveReplayTrainer(
            spec, [*environments, environments[0]], buffer, settings=settings
        )
    with pytest.raises(FormatError, match="uniform mass"):
        replace(settings, uniform_mass=0)
