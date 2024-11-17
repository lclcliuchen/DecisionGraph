import json
from pathlib import Path

from ldp.cli import main

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_workflow_cli_uses_observations_and_verifies_bound_inputs(tmp_path, capsys):
    trace = tmp_path / "quote.json"
    inputs = tmp_path / "order.json"
    inputs.write_bytes((_EXAMPLES / "inventory.workflow-inputs.json").read_bytes())
    args = [
        str(_EXAMPLES / "inventory.workflow-episode.json"),
        str(_EXAMPLES / "inventory.tool-workflow.json"),
        str(inputs),
        str(trace),
    ]
    assert main(["tool-workflow-run", *args]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["final_text"] == "Order total: 72.0."
    assert result["tool_calls"] == 4
    assert main(["replay-tool-workflow", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 1, **result}

    saved = trace.read_bytes()
    inputs.write_text('{"product":"sensor","quantity":2}', encoding="utf-8")
    assert main(["replay-tool-workflow", *args]) == 1
    assert "binding differs" in capsys.readouterr().err
    assert trace.read_bytes() == saved
    assert main(["tool-workflow-run", *args]) == 0
    assert json.loads(capsys.readouterr().out)["final_text"] == "Order total: 19.0."


def test_workflow_cli_cannot_replace_input_document(tmp_path, capsys):
    inputs = tmp_path / "order.json"
    source = (_EXAMPLES / "inventory.workflow-inputs.json").read_bytes()
    inputs.write_bytes(source)
    assert (
        main([
            "tool-workflow-run",
            str(_EXAMPLES / "inventory.workflow-episode.json"),
            str(_EXAMPLES / "inventory.tool-workflow.json"),
            str(inputs),
            str(inputs),
        ])
        == 1
    )
    assert "overwrite input" in capsys.readouterr().err
    assert inputs.read_bytes() == source
