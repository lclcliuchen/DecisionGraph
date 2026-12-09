import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatch, verify_trace
from decisiongraph.formats import encode
from decisiongraph.tooling.evaluation import (
    PromptSearchSettings,
    ToolReplyCache,
    ToolSuite,
    search_tool_prompts,
)
from decisiongraph.tooling.prompt_objective import (
    optimize_tool_prompts,
    verify_tool_prompt_optimization,
)
from decisiongraph.tooling.prompt_search_checkpoint import (
    ToolPromptSearchCheckpoint,
    iter_tool_prompt_optimization,
    verify_frozen_prompt_training,
    verify_tool_prompt_optimization_checkpoint,
    verify_tool_prompt_search_checkpoint,
)
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_INPUTS = (
    "catalog.prompt-utility.graph.json",
    "catalog.prompt-search.json",
    "catalog.training.tool-suite.json",
    "catalog.holdout.tool-suite.json",
    "catalog.tool-reply-cache.json",
)


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def prompt_inputs():
    _, settings, training, holdout, cache = _INPUTS
    return (
        PromptSearchSettings.from_dict(_read(settings)),
        ToolSuite.from_dict(_read(training)),
        ToolSuite.from_dict(_read(holdout)),
        ToolReplyCache.from_dict(_read(cache)),
    )


def _graph(*, cost=0.75):
    document = _read(_INPUTS[0])
    next(item for item in document["nodes"] if item["id"] == "call_charge")["value"] = (
        cost
    )
    return document


def test_graph_cost_changes_selection_and_binds_individual_case_evidence(prompt_inputs):
    graph = DecisionGraph.from_dict(_graph())
    result = optimize_tool_prompts(graph, *prompt_inputs)
    assert search_tool_prompts(*prompt_inputs).selected_id == "use-catalog"
    assert result.search.selected_id == "baseline"
    assert [trial.utility for trial in result.training] == [0, -0.5, 0]
    assert [trial.prompt_id for trial in result.heldout] == ["baseline"]
    for trial, evaluation in zip(result.training, result.search.training, strict=True):
        for trace, case in zip(trial.traces, evaluation.records, strict=True):
            verify_trace(graph, trace)
            count = sum(
                len(attempt.tool_results) for attempt in case.transcript.attempts
            )
            assert trace.case.inputs["tool_calls"] == count
            assert trace.evaluation.outputs["utility"] == case.matched - 0.75 * count

    raw_report = json.loads(encode(result.to_dict()))
    assert verify_tool_prompt_optimization(graph, *prompt_inputs, raw_report) == result
    raw_report["training_utility"][0]["cases"][0]["outputs"]["utility"] = 3
    with pytest.raises(ReplayMismatch, match="differs from deterministic replay"):
        verify_tool_prompt_optimization(graph, *prompt_inputs, raw_report)


def test_holdout_cannot_reselect_a_prompt_even_if_its_utility_is_lower(prompt_inputs):
    graph = DecisionGraph.from_dict(_graph(cost=0.25))
    settings, training, holdout, cache = prompt_inputs
    fixed = optimize_tool_prompts(graph, *prompt_inputs)
    changed = holdout.to_dict()
    for case, baseline in zip(
        changed["cases"], fixed.search.heldout[0].records, strict=True
    ):
        case["expected_final"] = baseline.transcript.attempts[-1].reply.content
        case["expected_tools"] = []
    harmed = optimize_tool_prompts(
        graph, settings, training, ToolSuite.from_dict(changed), cache
    )
    assert harmed.training == fixed.training
    assert harmed.search.selected_id == fixed.search.selected_id == "use-catalog"
    assert [score.utility for score in harmed.heldout] == [1, -0.5]


def test_eligibility_filters_higher_scoring_training_prompts(prompt_inputs):
    document = _graph()
    document["nodes"].append({
        "id": "used_tool",
        "op": "at_least",
        "args": ["calls", "one"],
    })
    document["outputs"]["eligible"] = "used_tool"
    result = optimize_tool_prompts(DecisionGraph.from_dict(document), *prompt_inputs)
    assert [score.eligible for score in result.training] == [False, True, False]
    assert result.search.selected_id == "use-catalog"
    assert [score.utility for score in result.heldout] == [0, -0.5]


@pytest.mark.parametrize("staged", [False, True])
def test_all_ineligible_aborts_before_consuming_holdout(
    prompt_inputs, monkeypatch, staged
):
    document = _graph()
    document["nodes"].append({"id": "reject", "op": "literal", "value": False})
    document["outputs"]["eligible"] = "reject"
    _, training, _, _ = prompt_inputs
    training_ids = {case.episode.id for case in training.cases}
    play = ToolReplyCache.play

    def training_only(self, episode):
        assert episode.id in training_ids
        return play(self, episode)

    monkeypatch.setattr(ToolReplyCache, "play", training_only)
    graph = DecisionGraph.from_dict(document)
    if staged:
        checkpoints = iter_tool_prompt_optimization(graph, *prompt_inputs)
        assert [len(next(checkpoints).records) for _ in range(2)] == [2, 4]
        with pytest.raises(FormatError, match="excluded every training prompt"):
            next(checkpoints)
        return
    with pytest.raises(FormatError, match="excluded every training prompt"):
        optimize_tool_prompts(graph, *prompt_inputs)


@pytest.mark.parametrize("change", ["bad-input", "bad-output"])
def test_objective_schema_fails_before_fixture_playback(
    prompt_inputs, monkeypatch, change
):
    document = _graph()
    if change == "bad-input":
        document["nodes"][0]["name"] = "unavailable"
    else:
        document["outputs"]["utility"] = "no_errors"

    def unexpected_play(*_args):
        pytest.fail("invalid graph used a model fixture")

    monkeypatch.setattr(ToolReplyCache, "play", unexpected_play)
    with pytest.raises(FormatError, match="prompt objective"):
        optimize_tool_prompts(DecisionGraph.from_dict(document), *prompt_inputs)


@pytest.mark.parametrize(
    ("cost", "winner", "holdout_cases"),
    [(0.75, "baseline", 2), (0.25, "use-catalog", 4)],
)
def test_staged_objective_preserves_exact_evidence_and_utility_choice(
    prompt_inputs, cost, winner, holdout_cases
):
    graph = DecisionGraph.from_dict(_graph(cost=cost))
    inputs = graph, *prompt_inputs
    *_, boundary = iter_tool_prompt_optimization(*inputs, max_new_cases=6)
    assert boundary.selected_id == winner
    assert boundary.graph_fingerprint == graph.fingerprint
    assert boundary.summary()["completed_holdout_cases"] == 0
    assert boundary.total_cases == 6 + holdout_cases
    boundary = ToolPromptSearchCheckpoint.from_dict(
        json.loads(encode(boundary.to_dict()))
    )
    assert verify_tool_prompt_optimization_checkpoint(*inputs, boundary) is None

    [partial] = iter_tool_prompt_optimization(*inputs, resume=boundary, max_new_cases=1)
    assert not partial.complete
    *_, final = iter_tool_prompt_optimization(*inputs, resume=partial, workers=2)
    assert final.complete
    observed = verify_tool_prompt_optimization_checkpoint(*inputs, final)
    assert observed is not None
    direct = optimize_tool_prompts(*inputs)
    assert encode(observed.to_dict()) == encode(direct.to_dict())
    assert verify_frozen_prompt_training(
        *prompt_inputs, final, objective=graph
    ) == next(trial for trial in direct.search.training if trial.prompt.id == winner)
    assert [trial.utility for trial in observed.training] == [0, 1 - 2 * cost, 0]
    assert observed.search.selected_id == winner


def test_staged_objective_rejects_wrong_graph_before_any_tape_is_replayed(
    prompt_inputs, monkeypatch
):
    graph = DecisionGraph.from_dict(_graph())
    *_, boundary = iter_tool_prompt_optimization(graph, *prompt_inputs, max_new_cases=6)
    with pytest.raises(ReplayMismatch, match="frozen prompt"):
        verify_tool_prompt_optimization_checkpoint(
            graph, *prompt_inputs, replace(boundary, selected_id="use-catalog")
        )

    def unexpected_play(*_args):
        pytest.fail("mismatched checkpoint consumed a model fixture")

    monkeypatch.setattr(ToolReplyCache, "play", unexpected_play)
    changed = DecisionGraph.from_dict(_graph(cost=0.25))
    with pytest.raises(ReplayMismatch, match="input bindings"):
        next(iter_tool_prompt_optimization(changed, *prompt_inputs, resume=boundary))
    with pytest.raises(ReplayMismatch, match="input bindings"):
        verify_tool_prompt_search_checkpoint(*prompt_inputs, boundary)
    raw = boundary.to_dict()
    del raw["graph_sha256"]
    with pytest.raises(FormatError, match="objective graph SHA-256"):
        ToolPromptSearchCheckpoint.from_dict(raw)


def test_graph_stage_cli_binds_objective_and_exports_the_direct_report(
    tmp_path, capsys
):
    paths = [str(_EXAMPLES / name) for name in _INPUTS]
    checkpoint = str(tmp_path / "objective.checkpoint.json")
    report = str(tmp_path / "objective.report.json")
    direct = str(tmp_path / "direct.json")
    stage = ["prompt-optimize-stage", *paths, checkpoint]
    assert main([*stage, "--max-new-cases", "6"]) == 0
    saved = Path(checkpoint).read_bytes()
    summary = json.loads(capsys.readouterr().out)
    assert summary["selected"] == "baseline"
    assert summary["completed_holdout_cases"] == 0
    different = tmp_path / "different.graph.json"
    different.write_text(encode(_graph(cost=0.25)), encoding="utf-8")
    assert main([stage[0], str(different), *stage[2:], "--resume"]) == 1
    assert "input bindings differ" in capsys.readouterr().err
    assert Path(checkpoint).read_bytes() == saved
    assert main([*stage, "--resume", "--max-new-cases", "2"]) == 0
    assert (
        main([
            "replay-prompt-optimization-stage",
            *paths,
            checkpoint,
            "--report",
            report,
        ])
        == 0
    )
    assert main(["prompt-optimize", *paths, direct]) == 0
    assert Path(report).read_bytes() == Path(direct).read_bytes()
