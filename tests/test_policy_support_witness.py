import math
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest

from decisiongraph.formats import decode
from decisiongraph.neural_off_policy import main
from decisiongraph.off_policy import OffPolicySettings
from decisiongraph.policy import PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_support_witness import find_support_witness
from decisiongraph.records import write_document, write_traces
from decisiongraph.values import FormatError

_MANIFEST = (
    Path(__file__).resolve().parents[1] / "examples/service.neural-on-policy.json"
)


def _environment(actions, horizon):
    return PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "start",
        "horizon": horizon,
        "discount": 1,
        "states": {
            name: {"inputs": {}, "actions": alternatives}
            for name, alternatives in actions.items()
        },
    })


def _distribution(identity, environment, weights):
    return PolicyDistribution(
        identity * 64,
        environment,
        {
            name: dict(zip(environment.actions, values, strict=True))
            for name, values in weights.items()
        },
    )


@pytest.fixture
def branching():
    terminal = {"reward": 0, "next": None}
    environment = _environment(
        {
            "start": {
                "allocate": {
                    "outcomes": [
                        {"weight": 1, "reward": 0, "next": "first"},
                        {"weight": 3, "reward": 0, "next": "second"},
                    ]
                },
                "defer": {"reward": 0, "next": "first"},
                "hold": terminal,
            },
            "first": {
                "allocate": {"reward": 0, "next": "later"},
                "defer": terminal,
                "hold": terminal,
            },
            "second": {
                "allocate": {"reward": 0, "next": "later"},
                "defer": terminal,
                "hold": terminal,
            },
            "later": {"allocate": terminal, "defer": terminal, "hold": terminal},
        },
        horizon=3,
    )
    behavior = _distribution(
        "b",
        environment,
        {
            "start": (0.5, 0.5, 0.0),
            "first": (1.0, 0.0, 0.0),
            "second": (1.0, 0.0, 0.0),
            "later": (1.0, 0.0, 0.0),
        },
    )
    target = _distribution(
        "a",
        environment,
        {
            "start": (0.6, 0.4, 0.0),
            "first": (0.2, 0.0, 0.8),
            "second": (0.5, 0.0, 0.5),
            "later": (0.0, 0.0, 1.0),
        },
    )
    return behavior, target


def _all_missed_paths(behavior, target, state, path=(), weight=1):
    if state is None or len(path) == target.environment.horizon:
        return
    for action, probability in target.probabilities[state].items():
        if not probability:
            continue
        through_action = weight * Fraction(probability)
        if not behavior.probabilities[state][action]:
            yield path, state, action, through_action
        else:
            outcomes = target.environment.states[state].actions[action]
            for index, edge in enumerate(outcomes):
                yield from _all_missed_paths(
                    behavior,
                    target,
                    edge.next_state,
                    (*path, (state, action, index)),
                    through_action * Fraction(edge.probability),
                )


def test_earliest_most_probable_witness_matches_all_small_paths(branching):
    behavior, target = branching
    path, state, action, mass = min(
        _all_missed_paths(behavior, target, "start"),
        key=lambda proposal: (len(proposal[0]), -proposal[3]),
    )
    witness = find_support_witness(behavior, target, max_terms=64)
    assert witness["step"] == len(path) == 1
    assert (witness["state"], witness["action"]) == (state, action) == ("first", "hold")
    assert witness["behavior_action_probability"] == 0
    assert witness["target_action_probability"] == 0.8
    assert witness["target_through_action_log_probability"] == pytest.approx(
        math.log(float(mass))
    )
    assert (
        tuple(
            (row["state"], row["action"], row["outcome"]) for row in witness["prefix"]
        )
        == path
    )
    origin = witness["prefix"][0]
    assert origin["action"] == "defer"
    assert origin["next_state"] == "first"
    assert origin["behavior_action_probability"] == 0.5
    assert origin["target_action_probability"] == 0.4
    assert origin["transition_probability"] == 1.0
    assert find_support_witness(behavior, behavior, max_terms=64) is None
    with pytest.raises(FormatError, match="transition term limit"):
        find_support_witness(behavior, target, max_terms=2)


def test_witness_survives_underflow_and_respects_final_decision():
    terminal = {"reward": 0, "next": None}
    actions = {
        "start": {
            "allocate": {"reward": 0, "next": "middle"},
            "defer": terminal,
            "hold": terminal,
        },
        "middle": {
            "allocate": {"reward": 0, "next": "gap"},
            "defer": terminal,
            "hold": terminal,
        },
        "gap": {"allocate": terminal, "defer": terminal, "hold": terminal},
    }
    tiny = 2.0**-1000
    baseline = {
        "start": (tiny, 1.0, 0.0),
        "middle": (tiny, 1.0, 0.0),
        "gap": (1.0, 0.0, 0.0),
    }
    candidate = {**baseline, "gap": (0.0, 0.0, 1.0)}
    environment = _environment(actions, horizon=3)
    behavior = _distribution("b", environment, baseline)
    target = _distribution("a", environment, candidate)
    witness = find_support_witness(behavior, target, max_terms=64)
    assert tiny * tiny == 0.0
    assert witness["step"] == 2
    assert [step["next_state"] for step in witness["prefix"]] == ["middle", "gap"]
    assert witness["target_through_action_log_probability"] == pytest.approx(
        2 * math.log(tiny)
    )
    cutoff = _environment(actions, horizon=2)
    assert (
        find_support_witness(
            _distribution("b", cutoff, baseline),
            _distribution("a", cutoff, candidate),
            max_terms=64,
        )
        is None
    )


def test_equal_probability_paths_choose_canonical_first_action():
    terminal = {"reward": 0, "next": None}
    successor = {"reward": 0, "next": "later"}
    environment = _environment(
        {
            "start": {"allocate": successor, "defer": successor, "hold": terminal},
            "later": {"allocate": terminal, "defer": terminal, "hold": terminal},
        },
        horizon=2,
    )
    shared = {"start": (0.5, 0.5, 0.0), "later": (1.0, 0.0, 0.0)}
    behavior = _distribution("b", environment, shared)
    target = _distribution("a", environment, {**shared, "later": (0.0, 0.0, 1.0)})
    witness = find_support_witness(behavior, target, max_terms=8)
    assert witness["prefix"][0]["action"] == "allocate"
    assert witness["target_through_action_log_probability"] == math.log(0.5)


@pytest.fixture
def masked_args(tmp_path):
    pytest.importorskip("torch")
    from decisiongraph.neural import NeuralOnPolicyManifest, NeuralRolloutDomain, PolicyTrainer

    raw = decode(_MANIFEST.read_bytes())
    source_domain = raw["holdout"][0]["domain"]
    plan = NeuralOnPolicyManifest.from_dict(raw)
    behavior_domain = NeuralRolloutDomain.from_dict(source_domain)
    trainer = PolicyTrainer(plan.spec, (behavior_domain.environment,))
    trainer.fit(1)
    policy = behavior_domain.bind(trainer.actor)
    checkpoint = tmp_path / "frozen.json"
    trainer.checkpoint().save(checkpoint)
    target_domain = deepcopy(source_domain)
    target_domain["available_actions"]["relieved"].append("allocate")
    baseline_path, candidate_path, trace_path, settings, report = (
        tmp_path / name
        for name in (
            "baseline.domain.json",
            "candidate.domain.json",
            "source.jsonl",
            "settings.json",
            "report.json",
        )
    )
    write_document(baseline_path, source_domain)
    write_document(candidate_path, target_domain)
    traces = [policy.sample(f"record-{seed}", seed=seed) for seed in range(16)]
    observed = tuple(
        trace
        for trace in traces
        if all(step.state != "relieved" for step in trace.steps)
    )
    assert observed
    write_traces(trace_path, observed)
    write_document(settings, OffPolicySettings(32, 64, 128).to_dict())
    args = (
        *map(
            str, (checkpoint, checkpoint, baseline_path, trace_path, settings, report)
        ),
        "--behavior-domain",
        "--target-domain",
        str(candidate_path),
    )
    return args, report


def test_cli_reports_structural_witness_and_keeps_the_same_seal(masked_args, capsys):
    args, report = masked_args
    assert main(("estimate", *args)) == 0
    audit = decode(capsys.readouterr().out.encode())
    prior = report.read_bytes()
    assert main(("verify", *args, "--support-witness")) == 0
    reviewed = decode(capsys.readouterr().out.encode())
    proof = reviewed.pop("support_witness")
    assert reviewed == audit
    assert proof["step"] == 1
    assert proof["state"] == "relieved"
    assert proof["action"] == "allocate"
    assert proof["prefix"][0]["next_state"] == "relieved"
    assert proof["prefix"][0]["transition_probability"] == 0.75
    assert main(("estimate", *args, "--support-witness")) == 0
    assert decode(capsys.readouterr().out.encode())["support_witness"] == proof
    assert report.read_bytes() == prior

    same_domain = args[:-2]
    assert main(("estimate", *same_domain, "--support-witness")) == 0
    complete = decode(capsys.readouterr().out.encode())
    assert complete["support_witness"] is None
    assert complete["support"]["missing_actions"] == 0


def test_interrupt_before_witness_keeps_previous_report(
    masked_args, capsys, monkeypatch
):
    args, report = masked_args
    report.write_bytes(b"previous verified result\n")

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("decisiongraph.neural_off_policy.find_support_witness", interrupted)
    with pytest.raises(KeyboardInterrupt):
        main(("estimate", *args, "--support-witness"))
    assert report.read_bytes() == b"previous verified result\n"
    assert not capsys.readouterr().out
