import json
from pathlib import Path

from decisiongraph.cli import main

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_EPISODE = _EXAMPLES / "catalog.tool-episode.json"
_FIXTURE = _EXAMPLES / "catalog.tool-fixture.json"


def test_cli_stage_resumes_attempts_and_exports_the_same_tool_transcript(
    tmp_path, capsys
):
    checkpoint = tmp_path / "quote.checkpoint.json"
    trace = tmp_path / "quote.json"
    direct = tmp_path / "direct.json"
    args = [str(_EPISODE), str(checkpoint), "--fixture", str(_FIXTURE)]
    assert main(["tool-stage", *args]) == 0
    assert json.loads(capsys.readouterr().out)["attempts"] == 1

    trace.write_text("prior output", encoding="utf-8")
    assert main(["replay-tool-stage", *args, "--trace", str(trace)]) == 1
    assert "incomplete" in capsys.readouterr().err
    assert trace.read_text(encoding="utf-8") == "prior output"

    assert main(["tool-stage", *args, "--resume", "--max-new-attempts", "2"]) == 0
    finished = json.loads(capsys.readouterr().out)
    assert finished["attempts"] == 3
    assert finished["complete"]
    assert main(["replay-tool-stage", *args, "--trace", str(trace)]) == 0
    assert json.loads(capsys.readouterr().out) == finished
    assert (
        main(["tool-run", str(_EPISODE), str(direct), "--fixture", str(_FIXTURE)]) == 0
    )
    assert trace.read_bytes() == direct.read_bytes()


def test_cli_stage_keeps_last_verified_attempt_when_a_later_fixture_reply_fails(
    tmp_path, capsys
):
    fixture = tmp_path / "stale.fixture.json"
    document = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    document["steps"][1]["request_sha256"] = "a" * 64
    fixture.write_text(json.dumps(document), encoding="utf-8")
    checkpoint = tmp_path / "quote.checkpoint.json"
    args = [str(_EPISODE), str(checkpoint), "--fixture", str(fixture)]
    assert main(["tool-stage", *args, "--max-new-attempts", "3"]) == 1
    assert "does not bind attempt 2" in capsys.readouterr().err
    saved = checkpoint.read_bytes()

    assert main(["replay-tool-stage", *args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["attempts"] == 1
    assert not summary["complete"]
    assert main(["tool-stage", *args, "--resume"]) == 1
    assert checkpoint.read_bytes() == saved


def test_cli_rejects_checkpoint_path_alias_before_replacing_fixture(tmp_path, capsys):
    fixture = tmp_path / "quote.fixture.json"
    source = _FIXTURE.read_bytes()
    fixture.write_bytes(source)
    assert (
        main(["tool-stage", str(_EPISODE), str(fixture), "--fixture", str(fixture)])
        == 1
    )
    assert "overwrite input" in capsys.readouterr().err
    assert fixture.read_bytes() == source
