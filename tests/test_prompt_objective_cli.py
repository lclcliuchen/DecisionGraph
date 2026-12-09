import json
from pathlib import Path

from decisiongraph.cli import main
from decisiongraph.formats import encode

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _arguments(report):
    files = (
        "catalog.prompt-utility.graph.json",
        "catalog.prompt-search.json",
        "catalog.training.tool-suite.json",
        "catalog.holdout.tool-suite.json",
        "catalog.tool-reply-cache.json",
    )
    return [*(str(_EXAMPLES / name) for name in files), str(report)]


def test_cli_replays_prompt_utility_and_preserves_report_on_changed_graph(
    tmp_path, capsys
):
    report = tmp_path / "objective-report.json"
    arguments = _arguments(report)
    assert main(["prompt-optimize", *arguments]) == 0
    assert json.loads(capsys.readouterr().out)["selected"] == "baseline"
    assert main(["replay-prompt-optimization", *arguments]) == 0
    assert json.loads(capsys.readouterr().out)["heldout_utility"] == [
        {"eligible": True, "mean_utility": 0.0, "prompt": "baseline"}
    ]

    before = report.read_bytes()
    changed = json.loads(Path(arguments[0]).read_text(encoding="utf-8"))
    next(node for node in changed["nodes"] if node["id"] == "call_charge")["value"] = (
        0.25
    )
    altered = tmp_path / "altered-graph.json"
    altered.write_text(encode(changed), encoding="utf-8")
    assert main(["replay-prompt-optimization", str(altered), *arguments[1:]]) == 1
    assert "graph identity differs" in capsys.readouterr().err
    assert report.read_bytes() == before


def test_cli_will_not_overwrite_objective_graph(tmp_path, capsys):
    arguments = _arguments(tmp_path / "report.json")
    graph = tmp_path / "objective.graph.json"
    original = Path(arguments[0]).read_bytes()
    graph.write_bytes(original)
    assert main(["prompt-optimize", str(graph), *arguments[1:-1], str(graph)]) == 1
    assert "output would overwrite input" in capsys.readouterr().err
    assert graph.read_bytes() == original
