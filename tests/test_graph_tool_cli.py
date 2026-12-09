import json
from pathlib import Path

from decisiongraph.cli import main
from decisiongraph.formats import encode
from decisiongraph.tooling import ToolEpisode, ToolFixture, run_tool_episode, verify_tool_episode

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_compiled_module_graph_runs_as_a_bound_tool(tmp_path, capsys):
    graph = tmp_path / "score.graph.json"
    destination = tmp_path / "score.episode.json"
    original = _EXAMPLES / "quote.graph-tool.episode.json"
    assert (
        main(["compile-modules", str(_EXAMPLES / "shared.modules.json"), str(graph)])
        == 0
    )
    compiled = json.loads(capsys.readouterr().out)
    command = [
        "tool-bind-graph",
        str(original),
        str(graph),
        str(destination),
        "--name",
        "score",
        "--graph-output",
        "score",
        "--description",
        "Compute the score for x and y.",
    ]
    assert main(command) == 0
    bound = json.loads(capsys.readouterr().out)
    assert bound["graph_sha256"] == compiled["graph_sha256"]
    episode = ToolEpisode.from_dict(json.loads(destination.read_text(encoding="utf-8")))
    assert episode.fingerprint == bound["episode_sha256"]
    assert [tool.name for tool in episode.tools] == ["quote", "score"]

    fixture = ToolFixture.from_dict({
        "schema": "decisiongraph.tool-fixture.v2",
        "steps": [
            {
                "reply": {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "score-request",
                                "type": "function",
                                "function": {
                                    "name": "score",
                                    "arguments": encode({"x": 2, "y": 3}),
                                },
                            }
                        ],
                    },
                }
            },
            {
                "reply": {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "71"},
                }
            },
        ],
    })
    trace = run_tool_episode(episode, fixture.transport())
    assert trace.attempts[0].tool_results[0].value == 71
    verify_tool_episode(episode, trace)

    before = destination.read_bytes()
    duplicate = [*command]
    duplicate[5] = "quote"
    assert main(duplicate) == 1
    assert "tool names must be unique" in capsys.readouterr().err
    assert destination.read_bytes() == before


def test_cli_keeps_the_input_graph_when_destination_aliases_it(tmp_path, capsys):
    original = _EXAMPLES / "quote.graph-tool.episode.json"
    graph = tmp_path / "score.graph.json"
    content = (_EXAMPLES / "admission.graph.json").read_bytes()
    graph.write_bytes(content)
    assert (
        main([
            "tool-bind-graph",
            str(original),
            str(graph),
            str(graph),
            "--name",
            "admit",
            "--graph-output",
            "decision",
            "--description",
            "Assess admission.",
        ])
        == 1
    )
    assert "output would overwrite input" in capsys.readouterr().err
    assert graph.read_bytes() == content
