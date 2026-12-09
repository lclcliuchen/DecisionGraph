import asyncio
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    MemoryFeedback,
    MemoryStore,
    StopReason,
    ToolEpisode,
    ToolFixture,
    ToolFixtureProgress,
    iter_tool_fixture_async,
    run_tool_episode,
    verify_tool_episode,
)
from decisiongraph.tooling.memory import DemonstratedCall
from decisiongraph.tooling.protocol import ToolCall
from decisiongraph.tooling.tools import ToolError, ToolResult, ToolSpec
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


def _call(arguments, call_id="quote-four"):
    return ToolCall.from_dict({
        "id": call_id,
        "type": "function",
        "function": {"name": "quote", "arguments": arguments},
    })


@pytest.fixture
def quote_document():
    return _read("quote.graph-tool.episode.json")


@pytest.mark.parametrize(
    ("quantity", "member", "zone"),
    [(4, True, "local"), (4, False, "remote"), (0.5, True, "remote")],
)
def test_scalar_graph_tool_uses_type_checked_arguments(
    quote_document, quantity, member, zone
):
    tool = ToolSpec.from_dict(quote_document["tools"][0])
    call = _call(encode({"quantity": quantity, "member": member, "zone": zone}))
    expected = Fraction(quantity) * 12 * (Fraction(3, 4) if member else 1)
    expected += 3 if zone == "local" else 7
    result = tool.execute(call)
    assert result == ToolResult(call.id, float(expected))
    assert ToolResult.from_dict(result.to_dict()) == result


@pytest.mark.parametrize(
    ("output", "expected"), [("eligible", True), ("destination", "local")]
)
def test_selected_graph_outputs_can_be_boolean_or_label(
    quote_document, output, expected
):
    document = quote_document["tools"][0]
    document["output"] = output
    result = ToolSpec.from_dict(document).execute(
        _call('{"quantity":4,"member":true,"zone":"local"}')
    )
    assert type(result.value) is type(expected)
    assert result.value == expected


def test_model_sees_only_typed_graph_schema_and_replay_binds_private_graph(
    quote_document,
):
    episode = ToolEpisode.from_dict(quote_document)
    fixture = ToolFixture.from_dict(_read("quote.graph-tool.fixture.json"))
    opened = fixture.transport()
    requests = []

    class Observe:
        def complete(self, request):
            requests.append(request.to_dict())
            return opened.complete(request)

    trace = run_tool_episode(episode, Observe())
    assert trace.stop_reason is StopReason.COMPLETED
    assert requests[0]["tools"][0]["function"]["parameters"] == {
        "type": "object",
        "properties": {
            "quantity": {"type": "number"},
            "member": {"type": "boolean"},
            "zone": {"type": "string"},
        },
        "required": ["quantity", "member", "zone"],
        "additionalProperties": False,
    }
    assert "unit_price" not in encode(requests)
    assert requests[-1]["messages"][-1]["content"] == '{"ok":true,"value":39.0}'
    verify_tool_episode(episode, trace)

    definition = quote_document["tools"][0]
    next(node for node in definition["graph"]["nodes"] if node["id"] == "unit_price")[
        "value"
    ] = 13
    assert ToolEpisode.from_dict(episode.to_dict()) == episode
    changed = ToolEpisode.from_dict(quote_document)
    with pytest.raises(ReplayMismatch, match="identity differs"):
        verify_tool_episode(changed, trace)
    altered = run_tool_episode(changed, fixture.transport())
    assert altered.attempts[0].tool_results[0].value == 42.0
    assert altered.stop_reason is StopReason.MODEL_ERRORS


@pytest.mark.parametrize(
    "arguments",
    [
        '{"quantity":4,"quantity":5,"member":true,"zone":"local"}',
        '{"quantity":true,"member":true,"zone":"local"}',
        '{"quantity":4,"member":1,"zone":"local"}',
        '{"quantity":4,"member":true,"zone":[]}',
        '{"quantity":4,"member":true}',
        '{"quantity":4,"member":true,"zone":"local","extra":1}',
    ],
)
def test_graph_argument_errors_are_typed(quote_document, arguments):
    tool = ToolSpec.from_dict(quote_document["tools"][0])
    assert tool.execute(_call(arguments)) == ToolResult(
        "quote-four", error=ToolError.INVALID_ARGUMENTS
    )


def test_graph_failure_counts_towards_tool_error_cutoff(quote_document):
    definition = quote_document["tools"][0]
    definition["graph"]["nodes"].append({
        "id": "per_unit",
        "op": "divide",
        "args": ["total", "quantity"],
    })
    definition["graph"]["outputs"]["amount"] = "per_unit"
    quote_document["limits"]["tool_errors"] = 1
    episode = ToolEpisode.from_dict(quote_document)
    fixture = ToolFixture.from_dict({
        "schema": "decisiongraph.tool-fixture.v2",
        "steps": [
            {
                "reply": {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            _call(
                                '{"quantity":0,"member":true,"zone":"local"}', "zero"
                            ).to_dict(),
                            _call(
                                '{"quantity":4,"member":true,"zone":"local"}', "later"
                            ).to_dict(),
                        ],
                    },
                }
            }
        ],
    })
    trace = run_tool_episode(episode, fixture.transport())
    assert trace.stop_reason is StopReason.TOOL_ERRORS
    assert trace.attempts[0].tool_results == (
        ToolResult("zero", error=ToolError.GRAPH_EVALUATION),
    )
    assert (
        ToolResult.from_dict(trace.attempts[0].tool_results[0].to_dict()).error
        is ToolError.GRAPH_EVALUATION
    )
    verify_tool_episode(episode, trace)


def test_oversize_graph_output_cannot_be_serialized_as_a_success(quote_document):
    document = quote_document["tools"][0]
    document["graph"]["nodes"].append({
        "id": "large",
        "op": "literal",
        "value": "x" * 4097,
    })
    document["graph"]["outputs"]["amount"] = "large"
    tool = ToolSpec.from_dict(document)
    call = _call('{"quantity":4,"member":true,"zone":"local"}')
    assert tool.execute(call) == ToolResult(call.id, error=ToolError.RESULT_LIMIT)


def test_graph_tool_can_resume_with_async_executor(quote_document):
    episode = ToolEpisode.from_dict(quote_document)
    fixture = ToolFixture.from_dict(_read("quote.graph-tool.fixture.json"))

    class Executor:
        async def execute(self, tool, call):
            await asyncio.sleep(0)
            return tool.execute(call)

    async def run():
        [first] = [
            step
            async for step in iter_tool_fixture_async(
                episode, fixture, max_new_attempts=1, executor=Executor()
            )
        ]
        assert not first.complete
        restored = ToolFixtureProgress.from_dict(json.loads(encode(first.to_dict())))
        [final] = [
            step
            async for step in iter_tool_fixture_async(episode, fixture, resume=restored)
        ]
        return final.transcript()

    trace = asyncio.run(run())
    assert trace == run_tool_episode(episode, fixture.transport())


def test_memory_revalidates_the_exact_graph_output_binding(tmp_path, quote_document):
    episode = ToolEpisode.from_dict(quote_document)
    fixture = ToolFixture.from_dict(_read("quote.graph-tool.fixture.json"))
    trace = run_tool_episode(episode, fixture.transport())
    store = MemoryStore(tmp_path / "quotes.sqlite")
    entry, added = store.learn(episode, trace, MemoryFeedback("quote", 1.0))
    assert added
    step = entry.demonstration.calls[0]
    assert step.to_dict()["graph_sha256"] == episode.tools[0].graph.fingerprint

    quote_document["id"] = "next-quote"
    same = ToolEpisode.from_dict(quote_document)
    selection = store.select(same)
    assert len(selection.matches) == 1
    selection.validate_for(same)

    quote_document["tools"][0]["output"] = "eligible"
    assert not store.select(ToolEpisode.from_dict(quote_document)).matches

    altered = replace(step, result=ToolResult(step.call.id, 99.0))
    demonstration = replace(entry.demonstration, calls=(altered,))
    forged = replace(
        selection.matches[0], entry=replace(entry, demonstration=demonstration)
    )
    with pytest.raises(FormatError, match="does not match the episode"):
        replace(selection, matches=(forged,)).validate_for(same)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("missing-output", "missing fields: output"),
        ("unknown-output", "does not declare output"),
        ("oversize-nodes", "1 to 128 nodes"),
        ("oversize-source", "graph exceeds"),
    ],
)
def test_graph_admission_rejects_invalid_or_unbounded_programs(
    quote_document, change, error
):
    tool = quote_document["tools"][0]
    if change == "missing-output":
        del tool["output"]
    elif change == "unknown-output":
        tool["output"] = "unknown"
    elif change == "oversize-nodes":
        tool["graph"]["nodes"] *= 129
    else:
        tool["graph"]["nodes"].append({
            "id": "extra",
            "op": "literal",
            "value": "x" * 65536,
        })
    with pytest.raises(FormatError, match=error):
        ToolEpisode.from_dict(quote_document)


def test_graph_demonstration_requires_an_output_binding(quote_document):
    tool = ToolSpec.from_dict(quote_document["tools"][0])
    call = _call('{"quantity":4,"member":true,"zone":"local"}')
    observed = DemonstratedCall.from_execution(tool, call, tool.execute(call))
    document = observed.to_dict()
    del document["graph_sha256"]
    with pytest.raises(FormatError, match="require a graph binding"):
        DemonstratedCall.from_dict(document)
