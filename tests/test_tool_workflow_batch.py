import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph import FormatError
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    ModelErrorCode,
    StopReason,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowProgress,
    bind_tool_workflow,
    iter_tool_workflow,
    run_tool_workflow,
    verify_tool_workflow,
)
from decisiongraph.tooling.tools import ToolError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def program():
    return _read("delivery.batch.tool-workflow.json")


@pytest.fixture
def episode():
    return ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))


def _serial(program):
    group, *rest = program["steps"]
    [first, second] = group["calls"]
    return ToolWorkflow.from_dict({
        **program,
        "start": first["id"],
        "steps": [
            {**first, "next": second["id"], "on_error": group["on_error"]},
            {**second, "next": group["next"], "on_error": group["on_error"]},
            *rest,
        ],
    })


@pytest.mark.parametrize(
    ("product", "quantity", "zone", "answer", "observations"),
    [
        ("starter", 6, "remote", "Delivered total: 79.0.", [12, 7, 72, 79]),
        ("sensor", 2, "local", "Delivered total: 22.0.", [9.5, 3, 19, 22]),
    ],
)
def test_grouped_workflow_reduces_turns_and_preserves_results(
    program, episode, product, quantity, zone, answer, observations
):
    arguments = {"product": product, "quantity": quantity, "zone": zone}
    grouped = bind_tool_workflow(episode, ToolWorkflow.from_dict(program), arguments)
    serial = bind_tool_workflow(episode, _serial(program), arguments)
    report = run_tool_workflow(grouped)
    reference = run_tool_workflow(serial)
    assert report.summary()["final_text"] == reference.summary()["final_text"] == answer
    assert report.summary()["model_turns"] == 4
    assert reference.summary()["model_turns"] == 5
    assert report.summary()["tool_calls"] == reference.summary()["tool_calls"] == 4
    assert [
        result.value
        for attempt in report.transcript.attempts
        for result in attempt.tool_results
    ] == observations
    opening = report.transcript.attempts[0]
    assert [call.name for call in opening.reply.calls] == ["unit_price", "delivery_fee"]
    assert [result.call_id for result in opening.tool_results] == [
        "workflow-read_price",
        "workflow-read_fee",
    ]
    assert [json.loads(call.arguments) for call in opening.reply.calls] == [
        {"key": product},
        {"key": zone},
    ]
    verify_tool_workflow(grouped, report)
    assert (
        ToolWorkflow.from_dict(grouped.workflow.to_dict()).fingerprint
        == grouped.workflow.fingerprint
    )


def test_grouped_workflow_checkpoints_the_entire_observed_batch(program, episode):
    bound = bind_tool_workflow(
        episode, ToolWorkflow.from_dict(program), _read("delivery.workflow-inputs.json")
    )
    [opening] = iter_tool_workflow(bound, max_new_attempts=1)
    assert len(opening.attempts[0].tool_results) == 2
    saved = ToolWorkflowProgress.from_dict(json.loads(encode(opening.to_dict())))
    resumed = list(iter_tool_workflow(bound, resume=saved))[-1]
    assert resumed.trace().to_dict() == run_tool_workflow(bound).to_dict()


@pytest.mark.parametrize(
    ("product", "zone", "call_budget", "error_budget", "stop", "errors"),
    [
        (
            "starter",
            "unknown",
            4,
            2,
            StopReason.COMPLETED,
            [None, ToolError.UNKNOWN_KEY],
        ),
        ("unknown", "local", 4, 2, StopReason.COMPLETED, [ToolError.UNKNOWN_KEY, None]),
        ("unknown", "unknown", 4, 1, StopReason.TOOL_ERRORS, [ToolError.UNKNOWN_KEY]),
        ("starter", "remote", 1, 2, StopReason.TOOL_CALLS, []),
    ],
)
def test_grouped_workflow_obeys_atomic_admission_and_exact_error_cuts(
    program, episode, product, zone, call_budget, error_budget, stop, errors
):
    episode = replace(
        episode,
        limits=replace(
            episode.limits, tool_calls=call_budget, tool_errors=error_budget
        ),
    )
    bound = bind_tool_workflow(
        episode,
        ToolWorkflow.from_dict(program),
        {"product": product, "quantity": 6, "zone": zone},
    )
    report = run_tool_workflow(bound)
    assert report.transcript.stop_reason is stop
    opening = report.transcript.attempts[0]
    assert len(opening.reply.calls) == 2
    assert [result.error for result in opening.tool_results] == errors
    if stop is StopReason.COMPLETED:
        assert (
            report.summary()["final_text"]
            == "A quote needs a known product and delivery zone."
        )
    verify_tool_workflow(bound, report)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate-call", "call ID 'read_price' is already in use"),
        ("colliding-step", "call ID 'subtotal' is already in use"),
        ("sibling", "cannot read result 'read_price'"),
        ("failed-result", "cannot read result 'read_fee'"),
        ("single-call", "call group requires 2 to 32 calls"),
    ],
)
def test_grouped_workflow_validates_dependencies_and_result_ids(
    program, mutation, message
):
    group = program["steps"][0]
    if mutation == "duplicate-call":
        group["calls"][1]["id"] = "read_price"
    elif mutation == "colliding-step":
        group["calls"][0]["id"] = "subtotal"
    elif mutation == "sibling":
        group["calls"][1]["arguments"]["key"] = {"result": "read_price"}
    elif mutation == "failed-result":
        program["steps"][-2]["answer"].append({"result": "read_fee"})
    else:
        group["calls"].pop()
    with pytest.raises(FormatError, match=message):
        ToolWorkflow.from_dict(program)


def test_oversized_group_reply_counts_as_a_repeatable_model_failure(episode):
    workflow = ToolWorkflow.from_dict({
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "read",
        "inputs": {"key": "label"},
        "steps": [
            {
                "id": "read",
                "next": "done",
                "on_error": "done",
                "calls": [
                    {
                        "id": f"lookup-{index}",
                        "tool": "unit_price",
                        "arguments": {"key": {"input": "key"}},
                    }
                    for index in range(32)
                ],
            },
            {"id": "done", "answer": ["Finished."]},
        ],
    })
    episode = replace(
        episode, limits=replace(episode.limits, model_retries=1, tool_calls=32)
    )
    bound = bind_tool_workflow(episode, workflow, {"key": '"' * 4090})
    report = run_tool_workflow(bound)
    assert report.transcript.stop_reason is StopReason.MODEL_ERRORS
    assert [attempt.error for attempt in report.transcript.attempts] == [
        ModelErrorCode.BODY_LIMIT
    ] * 2
    assert report.summary()["tool_calls"] == 0
    assert report.transcript.attempts[0] == report.transcript.attempts[1]
    verify_tool_workflow(bound, report)
