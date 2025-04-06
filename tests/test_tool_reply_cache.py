import json
from dataclasses import replace
from pathlib import Path

import pytest

from ldp.experiment import ReplayMismatchError
from ldp.formats import encode
from ldp.tooling import ToolEpisode, run_tool_episode
from ldp.tooling import evaluation_data as cache_data
from ldp.tooling.evaluation_data import ToolReplyCache
from ldp.tooling.tools import ToolResult
from ldp.values import FormatError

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
