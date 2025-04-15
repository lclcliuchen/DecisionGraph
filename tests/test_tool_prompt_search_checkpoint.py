import json
from dataclasses import replace
from pathlib import Path

import pytest

from ldp.experiment import ReplayMismatchError
from ldp.formats import encode
from ldp.tooling.evaluation import search_tool_prompts
from ldp.tooling.evaluation_data import PromptSearchSettings, ToolReplyCache, ToolSuite
from ldp.tooling.prompt_search_checkpoint import (
    ToolPromptSearchCheckpoint,
    iter_tool_prompt_search,
    verify_tool_prompt_search_checkpoint,
)
from ldp.values import FormatError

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
