import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import encode
from decisiongraph.tooling.evaluation import ToolReplyCache, ToolSuite, evaluate_tools
from decisiongraph.tooling.evaluation_checkpoint import (
    ToolEvaluationCheckpoint,
    advance_tool_evaluation,
    verify_tool_evaluation_checkpoint,
)
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_SUITE = _EXAMPLES / "catalog.training.tool-suite.json"
_CACHE = _EXAMPLES / "catalog.tool-reply-cache.json"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def evaluation_inputs():
    return ToolSuite.from_dict(_read(_SUITE)), ToolReplyCache.from_dict(_read(_CACHE))


def test_verified_checkpoints_match_uninterrupted_evaluation(evaluation_inputs):
    suite, cache = evaluation_inputs
    checkpoint = advance_tool_evaluation(suite, cache, max_new_cases=0)
    assert checkpoint.records == ()
    for count in range(1, len(suite.cases) + 1):
        checkpoint = advance_tool_evaluation(suite, cache, resume=checkpoint)
        saved = json.loads(encode(checkpoint.to_dict()))
        checkpoint = ToolEvaluationCheckpoint.from_dict(saved)
        assert checkpoint.summary()["evaluated_cases"] == count
        verify_tool_evaluation_checkpoint(suite, cache, checkpoint)
    assert checkpoint.complete
    uninterrupted = evaluate_tools(suite, cache)
    assert encode(checkpoint.report().to_dict()) == encode(uninterrupted.to_dict())
    assert advance_tool_evaluation(suite, cache, resume=checkpoint) == checkpoint


def test_verification_checks_order_and_outcomes_before_resuming(evaluation_inputs):
    suite, cache = evaluation_inputs
    finished = advance_tool_evaluation(suite, cache, max_new_cases=2)
    wrong_order = replace(finished, records=finished.records[::-1])
    with pytest.raises(ReplayMismatch, match="case binding differs"):
        verify_tool_evaluation_checkpoint(suite, cache, wrong_order)

    record = finished.records[0]
    wrong_match = replace(
        finished, records=(replace(record, matched=not record.matched),)
    )
    with pytest.raises(ReplayMismatch, match="score differs"):
        advance_tool_evaluation(suite, cache, resume=wrong_match)

    first = record.transcript.attempts[0]
    wrong_attempt = replace(first, request_fingerprint="a" * 64)
    wrong_trace = replace(record.transcript, attempts=(wrong_attempt,))
    wrong_prefix = replace(finished, records=(replace(record, transcript=wrong_trace),))
    with pytest.raises(ReplayMismatch, match="request fingerprint differs"):
        advance_tool_evaluation(suite, cache, resume=wrong_prefix)


def test_stage_validates_identity_and_quota_before_playback(
    evaluation_inputs, monkeypatch
):
    suite, cache = evaluation_inputs
    prefix = advance_tool_evaluation(suite, cache)
    changed_cache = replace(cache, fingerprint="a" * 64)

    def unexpected_play(*_args):
        pytest.fail("checkpoint rejected after consuming a fixture")

    monkeypatch.setattr(ToolReplyCache, "play", unexpected_play)
    with pytest.raises(ReplayMismatch, match="suite or reply cache differs"):
        advance_tool_evaluation(suite, changed_cache, resume=prefix)
    with pytest.raises(ReplayMismatch, match="suite or reply cache differs"):
        advance_tool_evaluation(
            replace(suite, cases=suite.cases[::-1]), cache, resume=prefix
        )
    with pytest.raises(FormatError, match="new evaluation cases"):
        advance_tool_evaluation(suite, cache, resume=prefix, max_new_cases=True)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("schema", "decisiongraph.tool-evaluation.v2", "checkpoint schema"),
        ("total_cases", True, "checkpoint total cases"),
        ("total_cases", 1, "contain a case prefix"),
    ],
)
def test_invalid_checkpoint_headers_fail_at_load(
    evaluation_inputs, field, replacement, message
):
    suite, cache = evaluation_inputs
    saved = advance_tool_evaluation(suite, cache, max_new_cases=2).to_dict()
    saved[field] = replacement
    with pytest.raises(FormatError, match=message):
        ToolEvaluationCheckpoint.from_dict(saved)


def test_cli_exports_only_complete_checkpoint_and_preserves_failed_stage(
    tmp_path, capsys
):
    stage_path = str(tmp_path / "evaluation.json")
    report = tmp_path / "report.json"
    direct = tmp_path / "direct.json"
    stage = ["tool-evaluate-stage", str(_SUITE), str(_CACHE), stage_path]
    replay = ["replay-tool-evaluation-stage", *stage[1:], "--report", str(report)]
    assert main(stage) == 0
    assert json.loads(capsys.readouterr().out)["evaluated_cases"] == 1
    assert main(replay) == 1
    assert "incomplete" in capsys.readouterr().err
    assert not report.exists()
    assert main([*stage, "--resume"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"] is True
    assert main(replay) == 0
    assert main(["tool-evaluate", str(_SUITE), str(_CACHE), str(direct)]) == 0
    assert report.read_bytes() == direct.read_bytes()

    suite = ToolSuite.from_dict(_read(_SUITE))
    cache_doc = _read(_CACHE)
    del cache_doc["episodes"][suite.cases[1].episode.fingerprint]
    reduced = tmp_path / "partial-cache.json"
    reduced.write_text(encode(cache_doc), encoding="utf-8")
    limited_stage = [stage[0], stage[1], str(reduced), stage[3]]
    assert main(limited_stage) == 0
    before = Path(stage_path).read_bytes()
    assert main([*limited_stage, "--resume"]) == 1
    assert "no matching case" in capsys.readouterr().err
    assert Path(stage_path).read_bytes() == before
