"""Record bounded local quote conversations for JSON prompt evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from decisiongraph.formats import decode, encode
from decisiongraph.records import write_document
from decisiongraph.tooling import ModelRequest, run_tool_episode
from decisiongraph.tooling.evaluation_data import (
    PromptSearchSettings,
    ToolCase,
    ToolReplyCache,
    ToolSuite,
)


@dataclass(frozen=True, slots=True)
class _QuoteReplies:
    quantity: int
    structured: bool
    eligible: bool | int = True

    def complete(self, request: ModelRequest) -> object:
        last = decode(request.payload)["messages"][-1]
        if last["role"] == "tool":
            result = decode(last["content"].encode("utf-8"))
            amount = result["value"]
            text = (
                encode({"amount": amount, "eligible": self.eligible})
                if self.structured
                else f"The order costs {amount:.2f}."
            )
            return {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        return {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "quote-total",
                        "type": "function",
                        "function": {
                            "name": "multiply",
                            "arguments": encode({"left": 0.1, "right": self.quantity}),
                        },
                    }
                ],
            },
        }


def _quote_case(case_id: str, quantity: int, amount: float) -> ToolCase:
    return ToolCase.from_dict({
        "episode": {
            "schema": "decisiongraph.tool-episode.v2",
            "id": case_id,
            "model": "quote-fixture",
            "messages": [
                {
                    "role": "user",
                    "content": f"Quote {quantity} units at 0.10 per unit.",
                }
            ],
            "tools": [{"name": "multiply", "operation": "multiply"}],
            "limits": {
                "model_turns": 3,
                "tool_calls": 1,
                "model_retries": 0,
                "tool_errors": 1,
            },
        },
        "expected_json": {"eligible": True, "amount": amount},
        "output_tolerances": {"amount": {"abs_tol": 1e-15}},
        "expected_tools": ["multiply"],
    })


def record_quotes(output: Path, split: str = "all") -> None:
    settings = PromptSearchSettings.from_dict({
        "schema": "decisiongraph.tool-prompt-search.v2",
        "candidates": [
            {
                "id": "quote-json",
                "instruction": "Return a JSON object with amount and boolean eligible.",
            }
        ],
        "model_turn_budget": 12,
        "tool_call_budget": 4,
    })
    training = _quote_case("training-quote", 3, 0.3)
    holdout = _quote_case("holdout-quote", 7, 0.7)
    [candidate] = settings.candidates
    training_recordings = (
        (training.episode, _QuoteReplies(3, structured=False)),
        (candidate.apply(training.episode), _QuoteReplies(3, structured=True)),
    )
    holdout_recordings = (
        (holdout.episode, _QuoteReplies(7, structured=True)),
        (
            candidate.apply(holdout.episode),
            _QuoteReplies(7, structured=True, eligible=1),
        ),
    )
    recordings = {
        "all": training_recordings + holdout_recordings,
        "training": training_recordings,
        "holdout": holdout_recordings,
    }[split]
    cache = ToolReplyCache.capture(
        (episode, run_tool_episode(episode, transport))
        for episode, transport in recordings
    )
    output.mkdir(parents=True, exist_ok=True)
    write_document(output / "settings.json", settings.to_dict())
    write_document(
        output / "training.json", ToolSuite("quotes-train", (training,)).to_dict()
    )
    write_document(
        output / "holdout.json", ToolSuite("quotes-holdout", (holdout,)).to_dict()
    )
    write_document(output / "replies.json", cache.to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--split", choices=("all", "training", "holdout"), default="all"
    )
    command = parser.parse_args()
    record_quotes(command.output, split=command.split)
