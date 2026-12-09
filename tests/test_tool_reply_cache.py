import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.records import write_document
from decisiongraph.tooling import ToolEpisode, run_tool_episode
from decisiongraph.tooling import evaluation_data as cache_data
from decisiongraph.tooling.evaluation_data import ToolReplyCache
from decisiongraph.tooling.tools import ToolResult
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def episode():
    return ToolEpisode.from_dict(
        json.loads((_EXAMPLES / "inventory.workflow-episode.json").read_text())
    )


def _trace(episode, product):
    replies = iter((
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "inventory-lookup",
                        "type": "function",
                        "function": {
                            "name": "stock",
                            "arguments": json.dumps({"key": product}),
                        },
                    }
                ],
            },
        },
        {
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Stock checked."},
        },
    ))

    class Replies:
        def complete(self, _request):
            return next(replies)

    return run_tool_episode(episode, Replies())


def test_certified_capture_and_merge_are_canonical_and_preserve_original_tapes(episode):
    second = replace(episode, id="availability-sensor")
    baseline = _trace(episode, "starter")
    alternate = _trace(second, "sensor")
    left = ToolReplyCache.capture(((episode, baseline),))
    right = ToolReplyCache.capture(((second, alternate),))
    expected = ToolReplyCache.capture(((episode, baseline), (second, alternate)))
    result = ToolReplyCache.merge((left, right, left))
    reversed_inputs = ToolReplyCache.merge((right, left))
    assert result.fingerprint == reversed_inputs.fingerprint == expected.fingerprint
    assert encode(result.to_dict()) == encode(expected.to_dict())
    assert result.play(episode) == baseline
    assert result.play(second) == alternate
    left.verify_matching_tapes(result, (episode.fingerprint,))
    assert ToolReplyCache.capture(((episode, baseline), (episode, baseline))) == left


def test_cache_rejects_conflicting_replies_even_when_both_fit_the_same_episode(episode):
    first = _trace(episode, "starter")
    second = _trace(episode, "sensor")
    left = ToolReplyCache.capture(((episode, first),))
    right = ToolReplyCache.capture(((episode, second),))
    assert left.play(episode) == first
    assert right.play(episode) == second
    with pytest.raises(ReplayMismatchError, match="conflicting reply tapes"):
        ToolReplyCache.merge((left, right))
    with pytest.raises(ReplayMismatchError, match="conflicting reply tapes"):
        ToolReplyCache.capture(((episode, first), (episode, second)))


def test_verified_capture_checks_tool_outputs_and_episode_identity(episode):
    transcript = _trace(episode, "starter")
    attempt, finish = transcript.attempts
    changed = replace(attempt, tool_results=(ToolResult("inventory-lookup", 99.0),))
    tampered = replace(transcript, attempts=(changed, finish))
    with pytest.raises(ReplayMismatchError, match="attempt 1 differs"):
        ToolReplyCache.capture(((episode, tampered),))
    other = replace(episode, id="another-inventory-query")
    with pytest.raises(ReplayMismatchError, match="episode identity differs"):
        ToolReplyCache.capture(((other, transcript),))


@pytest.mark.parametrize(
    ("limit", "message"),
    [
        ("entries", "must have 1 to 1 episodes"),
        ("bytes", "cache exceeds"),
    ],
)
def test_merge_checks_combined_caps_without_counting_shared_inputs_twice(
    episode, limit, message, monkeypatch
):
    second = replace(episode, id="availability-sensor")
    left = ToolReplyCache.capture(((episode, _trace(episode, "starter")),))
    right = ToolReplyCache.capture(((second, _trace(second, "sensor")),))
    if limit == "entries":
        monkeypatch.setattr(cache_data, "_MAX_CACHE_ENTRIES", 1)
    else:
        first_tape, second_tape = (
            next(iter(cache.to_dict()["episodes"].values())) for cache in (left, right)
        )
        available = max(len(encode(first_tape)), len(encode(second_tape)))
        monkeypatch.setattr(cache_data, "_MAX_CACHE_BYTES", available)
    assert ToolReplyCache.merge((left, left)) == left
    with pytest.raises(FormatError, match=message):
        ToolReplyCache.merge((left, right))


def test_cli_captures_and_merges_exact_tapes_and_preserves_existing_files(
    episode, tmp_path, capsys
):
    first = _trace(episode, "starter")
    second_episode = replace(episode, id="availability-sensor")
    second = _trace(second_episode, "sensor")
    conflict = _trace(episode, "sensor")

    def _capture(name, source, trace):
        case_path = tmp_path / f"{name}.episode.json"
        trace_path = tmp_path / f"{name}.trace.json"
        cache_path = tmp_path / f"{name}.cache.json"
        write_document(case_path, source.to_dict())
        write_document(trace_path, trace.to_dict())
        assert (
            main([
                "tool-reply-cache-capture",
                str(cache_path),
                "--record",
                str(case_path),
                str(trace_path),
            ])
            == 0
        )
        assert json.loads(capsys.readouterr().out)["episodes"] == 1
        return cache_path

    left = _capture("left", episode, first)
    right = _capture("right", second_episode, second)
    incompatible = _capture("incompatible", episode, conflict)
    merged = tmp_path / "merged.cache.json"
    assert (
        main(["tool-reply-cache-merge", str(merged), str(left), str(right), str(left)])
        == 0
    )
    document = ToolReplyCache.from_dict(json.loads(merged.read_bytes()))
    assert json.loads(capsys.readouterr().out) == {
        "episodes": 2,
        "cache_sha256": document.fingerprint,
    }
    assert document.play(episode) == first
    assert document.play(second_episode) == second

    left_payload = left.read_bytes()
    assert main(["tool-reply-cache-merge", str(left), str(left), str(right)]) == 1
    assert left.read_bytes() == left_payload
    merged_payload = merged.read_bytes()
    assert (
        main(["tool-reply-cache-merge", str(merged), str(left), str(incompatible)]) == 1
    )
    assert "conflicting reply tapes" in capsys.readouterr().err
    assert merged.read_bytes() == merged_payload
