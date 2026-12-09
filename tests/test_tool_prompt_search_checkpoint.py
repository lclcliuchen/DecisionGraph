import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.tooling.evaluation import search_tool_prompts
from decisiongraph.tooling.evaluation_data import PromptSearchSettings, ToolReplyCache, ToolSuite
from decisiongraph.tooling.prompt_search_checkpoint import (
    ToolPromptSearchCheckpoint,
    extend_prompt_search_cache,
    iter_tool_prompt_search,
    verify_frozen_prompt_training,
    verify_tool_prompt_search_checkpoint,
)
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(name):
    return json.loads((_EXAMPLES / name).read_bytes())


@pytest.fixture
def search_inputs():
    return (
        PromptSearchSettings.from_dict(_load("catalog.prompt-search.json")),
        ToolSuite.from_dict(_load("catalog.training.tool-suite.json")),
        ToolSuite.from_dict(_load("catalog.holdout.tool-suite.json")),
        ToolReplyCache.from_dict(_load("catalog.tool-reply-cache.json")),
    )


@pytest.mark.parametrize("workers", [1, 3])
def test_mid_trial_resume_and_holdout_boundary_match_uninterrupted_report(
    search_inputs, workers
):
    expected = search_tool_prompts(*search_inputs).to_dict()
    [first] = iter_tool_prompt_search(*search_inputs, max_new_cases=1, workers=workers)
    assert len(first.records) == 1
    assert first.selected_id is None
    assert first.total_cases is None
    assert verify_tool_prompt_search_checkpoint(*search_inputs, first) is None
    resumed = ToolPromptSearchCheckpoint.from_dict(json.loads(encode(first.to_dict())))
    training = list(
        iter_tool_prompt_search(
            *search_inputs, resume=resumed, max_new_cases=5, workers=workers
        )
    )
    assert [len(point.records) for point in training] == [2, 4, 6]
    assert [point.selected_id for point in training] == [None, None, "use-catalog"]
    choice = training[-1]
    assert choice.summary()["completed_holdout_cases"] == 0
    assert choice.total_cases == 10
    [partial] = iter_tool_prompt_search(
        *search_inputs, resume=choice, max_new_cases=1, workers=workers
    )
    assert partial.selected_id == choice.selected_id
    assert len(partial.records) == 7
    heldout = list(
        iter_tool_prompt_search(*search_inputs, resume=partial, workers=workers)
    )
    assert [len(point.records) for point in heldout] == [8, 10]
    complete = heldout[-1]
    report = verify_tool_prompt_search_checkpoint(*search_inputs, complete)
    assert report is not None
    assert encode(report.to_dict()) == encode(expected)
    assert list(iter_tool_prompt_search(*search_inputs, resume=complete)) == [complete]


def test_holdout_replies_are_unneeded_until_all_training_is_checkpointed(search_inputs):
    settings, training, holdout, fixtures = search_inputs
    document = fixtures.to_dict()
    for case in holdout.cases:
        document["episodes"].pop(case.episode.fingerprint)
    no_holdout_baseline = ToolReplyCache.from_dict(document)
    stages = iter_tool_prompt_search(settings, training, holdout, no_holdout_baseline)
    assert [next(stages).selected_id for _ in range(3)] == [None, None, "use-catalog"]
    with pytest.raises(FormatError, match="no matching case"):
        next(stages)


def test_baseline_tie_schedules_only_one_holdout_trial(search_inputs):
    settings, training, holdout, fixtures = search_inputs
    training = replace(
        training,
        cases=tuple(
            replace(case, expected_final="Unobserved answer.")
            for case in training.cases
        ),
    )
    document = fixtures.to_dict()
    for case in holdout.cases:
        for prompt in settings.candidates:
            document["episodes"].pop(prompt.apply(case.episode).fingerprint, None)
    fixtures = ToolReplyCache.from_dict(document)
    expected = search_tool_prompts(settings, training, holdout, fixtures)
    assert expected.selected_id == "baseline"
    points = list(iter_tool_prompt_search(settings, training, holdout, fixtures))
    assert [len(point.records) for point in points] == [2, 4, 6, 8]
    assert points[-1].complete
    assert (
        verify_tool_prompt_search_checkpoint(
            settings, training, holdout, fixtures, points[-1]
        )
        == expected
    )


def test_tampered_winner_and_case_score_are_rejected(search_inputs):
    settings, training, holdout, fixtures = search_inputs
    *_, chosen = iter_tool_prompt_search(*search_inputs, max_new_cases=6)
    with pytest.raises(ReplayMismatchError, match="frozen prompt"):
        verify_tool_prompt_search_checkpoint(
            *search_inputs, replace(chosen, selected_id="estimate")
        )
    record, *rest = chosen.records
    with pytest.raises(ReplayMismatchError, match="score differs"):
        next(
            iter_tool_prompt_search(
                *search_inputs,
                resume=replace(chosen, records=(replace(record, matched=True), *rest)),
            )
        )
    altered_cases = tuple(reversed(holdout.cases))
    with pytest.raises(ReplayMismatchError, match="input bindings"):
        verify_tool_prompt_search_checkpoint(
            settings, training, replace(holdout, cases=altered_cases), fixtures, chosen
        )


def test_checkpoints_reject_structural_edits_and_invalid_progress_limits(search_inputs):
    [empty] = iter_tool_prompt_search(*search_inputs, max_new_cases=0)
    assert empty.records == ()
    assert verify_tool_prompt_search_checkpoint(*search_inputs, empty) is None
    with pytest.raises(FormatError, match="invalid holdout prefix"):
        ToolPromptSearchCheckpoint.from_dict({
            **empty.to_dict(),
            "selected": "baseline",
        })
    with pytest.raises(FormatError, match="new prompt search cases"):
        next(iter_tool_prompt_search(*search_inputs, max_new_cases=-1))
    [one] = iter_tool_prompt_search(*search_inputs, max_new_cases=1)
    with pytest.raises(FormatError, match="training boundary"):
        ToolPromptSearchCheckpoint.from_dict({
            **empty.to_dict(),
            "cases": one.to_dict()["cases"] * empty.training_cases,
        })


def _cli_inputs():
    return [
        str(_EXAMPLES / name)
        for name in (
            "catalog.prompt-search.json",
            "catalog.training.tool-suite.json",
            "catalog.holdout.tool-suite.json",
            "catalog.tool-reply-cache.json",
        )
    ]


def test_cli_exports_completed_search_and_protects_existing_report(tmp_path, capsys):
    inputs = _cli_inputs()
    checkpoint = tmp_path / "checkpoint.json"
    report = tmp_path / "search.json"
    reference = tmp_path / "reference.json"
    stage = ["prompt-search-stage", *inputs, str(checkpoint)]
    replay = [
        "replay-prompt-search-stage",
        *inputs,
        str(checkpoint),
        "--report",
        str(report),
    ]
    report.write_bytes(b"previous report")
    assert main([*stage, "--max-new-cases", "6"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["selected"] == "use-catalog"
    assert summary["completed_holdout_cases"] == 0
    assert main(replay) == 1
    assert "checkpoint is incomplete" in capsys.readouterr().err
    assert report.read_bytes() == b"previous report"
    assert main([*stage, "--resume", "--max-new-cases", "4", "--workers", "2"]) == 0
    assert main(replay) == 0
    assert main(["prompt-search", *inputs, str(reference)]) == 0
    assert report.read_bytes() == reference.read_bytes()
    before = checkpoint.read_bytes()
    assert main([*replay[:-1], str(checkpoint)]) == 1
    assert "would overwrite input" in capsys.readouterr().err
    assert checkpoint.read_bytes() == before


def test_cli_keeps_frozen_training_when_the_first_holdout_tape_is_missing(
    search_inputs, tmp_path, capsys
):
    _, _, holdout, fixtures = search_inputs
    cache = tmp_path / "missing-holdout.json"
    document = fixtures.to_dict()
    document["episodes"].pop(holdout.cases[0].episode.fingerprint)
    cache.write_text(encode(document), encoding="utf-8")
    inputs = [*_cli_inputs()[:3], str(cache)]
    checkpoint = tmp_path / "checkpoint.json"
    stage = ["prompt-search-stage", *inputs, str(checkpoint), "--max-new-cases", "10"]
    assert main(stage) == 1
    assert "no matching case" in capsys.readouterr().err
    before = checkpoint.read_bytes()
    frozen = ToolPromptSearchCheckpoint.from_dict(json.loads(before))
    assert frozen.selected_id == "use-catalog"
    assert len(frozen.records) == frozen.training_cases == 6
    assert main([*stage, "--resume"]) == 1
    assert checkpoint.read_bytes() == before
    assert main(["replay-prompt-search-stage", *inputs, str(checkpoint)]) == 0


def test_frozen_training_projection_replays_training_only(search_inputs, monkeypatch):
    expected = search_tool_prompts(*search_inputs)
    *_, completed = iter_tool_prompt_search(*search_inputs)
    [incomplete] = iter_tool_prompt_search(*search_inputs, max_new_cases=1)
    visits = []
    play = ToolReplyCache.play

    def training_play(self, episode):
        visits.append(episode.id)
        assert episode.id in {"catalog-four", "catalog-twelve"}
        return play(self, episode)

    monkeypatch.setattr(ToolReplyCache, "play", training_play)
    with pytest.raises(FormatError, match="no frozen training choice"):
        verify_frozen_prompt_training(*search_inputs, incomplete)
    assert visits == []
    chosen = verify_frozen_prompt_training(*search_inputs, completed)
    assert chosen == expected.training[1]
    assert visits == ["catalog-four", "catalog-twelve"] * 3
    with pytest.raises(ReplayMismatchError, match="frozen prompt"):
        verify_frozen_prompt_training(
            *search_inputs, replace(completed, selected_id="estimate")
        )


def test_cache_extension_resumes_holdout_from_the_existing_training_choice(
    search_inputs,
):
    settings, training, holdout, full = search_inputs
    document = full.to_dict()
    for case in holdout.cases:
        for prompt in settings.candidates:
            document["episodes"].pop(prompt.apply(case.episode).fingerprint, None)
        document["episodes"].pop(case.episode.fingerprint)
    limited = ToolReplyCache.from_dict(document)
    *_, chosen = iter_tool_prompt_search(
        settings, training, holdout, limited, max_new_cases=6
    )
    extended = extend_prompt_search_cache(
        settings, training, holdout, limited, chosen, expanded=full
    )
    assert extended.binding_fingerprint != chosen.binding_fingerprint
    assert extended.records == chosen.records
    assert extended.selected_id == chosen.selected_id
    assert (
        extend_prompt_search_cache(*search_inputs, extended, expanded=full) == extended
    )
    *_, complete = iter_tool_prompt_search(*search_inputs, resume=extended)
    observed = verify_tool_prompt_search_checkpoint(*search_inputs, complete)
    assert observed is not None
    assert encode(observed.to_dict()) == encode(
        search_tool_prompts(*search_inputs).to_dict()
    )
    with pytest.raises(ReplayMismatchError, match="input bindings differ"):
        extend_prompt_search_cache(*search_inputs, chosen, expanded=full)


@pytest.mark.parametrize("change", ["omit", "replace"])
def test_cache_extension_preserves_even_tapes_the_search_has_not_read(
    search_inputs, change
):
    settings, training, holdout, fixtures = search_inputs
    *_, chosen = iter_tool_prompt_search(*search_inputs, max_new_cases=6)
    document = fixtures.to_dict()
    key = holdout.cases[0].episode.fingerprint
    if change == "omit":
        del document["episodes"][key]
    else:
        document["episodes"][key]["steps"][-1]["reply"]["message"]["content"] = (
            "Changed holdout reply."
        )
    modified = ToolReplyCache.from_dict(document)
    with pytest.raises(ReplayMismatchError, match="changed or omitted"):
        extend_prompt_search_cache(
            settings, training, holdout, fixtures, chosen, expanded=modified
        )


def test_cli_extends_checkpoint_and_preserves_original_inputs(
    search_inputs, tmp_path, capsys
):
    _, _, holdout, fixtures = search_inputs
    settings, training, heldout_file, full = _cli_inputs()
    limited = tmp_path / "limited.json"
    raw = fixtures.to_dict()
    del raw["episodes"][holdout.cases[0].episode.fingerprint]
    limited.write_text(encode(raw), encoding="utf-8")
    checkpoint = tmp_path / "old.checkpoint.json"
    extended = tmp_path / "extended.checkpoint.json"
    common = [settings, training, heldout_file]
    assert (
        main([
            "prompt-search-stage",
            *common,
            str(limited),
            str(checkpoint),
            "--max-new-cases",
            "6",
        ])
        == 0
    )
    extend = [
        "prompt-search-extend-cache",
        *common,
        str(limited),
        full,
        str(checkpoint),
    ]
    old = checkpoint.read_bytes()
    assert main([*extend, str(checkpoint)]) == 1
    assert "would overwrite input" in capsys.readouterr().err
    assert checkpoint.read_bytes() == old
    assert main([*extend, str(extended)]) == 0
    assert checkpoint.read_bytes() == old
    assert (
        main([
            "prompt-search-stage",
            *common,
            full,
            str(extended),
            "--resume",
            "--max-new-cases",
            "4",
        ])
        == 0
    )
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["complete"]
