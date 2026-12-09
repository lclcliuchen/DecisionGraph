import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.decision import EvaluationError
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    bind_tool_workflow,
    propose_tool_workflow_batches,
    run_tool_workflow,
    run_tool_workflow_async,
    verify_tool_workflow,
)
from decisiongraph.tooling.workflow_branches import (
    review_tool_workflow_branches,
    verify_tool_workflow_branch_review,
)
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _episode(name):
    return ToolEpisode.from_dict(json.loads((_EXAMPLES / name).read_bytes()))


def _delivery():
    return {
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "route",
        "inputs": {"delivery": "boolean", "price": "number", "fee": "number"},
        "steps": [
            {
                "id": "route",
                "condition": {"input": "delivery"},
                "when_true": "add_fee",
                "when_false": "pickup",
            },
            {
                "id": "add_fee",
                "tool": "add",
                "arguments": {"left": {"input": "price"}, "right": {"input": "fee"}},
                "next": "delivery_total",
                "on_error": "unavailable",
            },
            {"id": "pickup", "answer_json": {"total": {"input": "price"}}},
            {"id": "delivery_total", "answer_json": {"total": {"result": "add_fee"}}},
            {"id": "unavailable", "answer_json": {"available": False}},
        ],
    }


@pytest.mark.parametrize(
    ("delivery", "total", "calls"), [(False, 10, 0), (True, 12, 1)]
)
def test_pure_branch_consumes_no_tool_calls_or_model_turns(delivery, total, calls):
    workflow = ToolWorkflow.from_dict(_delivery())
    bound = bind_tool_workflow(
        _episode("delivery.workflow-episode.json"),
        workflow,
        {"delivery": delivery, "price": 10, "fee": 2},
    )
    trace = run_tool_workflow(bound)
    assert trace.outputs["total"] == total
    assert trace.transcript.summary()["tool_calls"] == calls
    assert trace.transcript.summary()["model_turns"] == 1 + calls
    assert asyncio.run(run_tool_workflow_async(bound)) == trace
    verify_tool_workflow(bound, trace)
    assert ToolWorkflow.from_dict(workflow.to_dict()) == workflow


def test_branch_can_read_a_boolean_tool_result_after_success():
    episode = _episode("inventory.workflow-episode.json")
    workflow = ToolWorkflow.from_dict({
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "eligible",
        "inputs": {"quantity": "number"},
        "steps": [
            {
                "id": "eligible",
                "tool": "eligible",
                "arguments": {"quantity": {"input": "quantity"}, "stock": 12},
                "next": "choose",
                "on_error": "error",
            },
            {
                "id": "choose",
                "condition": {"result": "eligible"},
                "when_true": "available",
                "when_false": "reject",
            },
            {"id": "available", "answer_json": {"available": True}},
            {"id": "reject", "answer_json": {"available": False}},
            {"id": "error", "answer": ["Unknown."]},
        ],
    })
    for quantity, expected in ((6, True), (13, False)):
        bound = bind_tool_workflow(episode, workflow, {"quantity": quantity})
        trace = run_tool_workflow(bound)
        assert trace.outputs["available"] is expected
        assert trace.transcript.summary()["model_turns"] == 2
        verify_tool_workflow(bound, trace)


def test_branch_types_cycles_and_inputs_are_checked_before_execution():
    raw = _delivery()
    raw["steps"][0]["condition"] = {"input": "price"}
    workflow = ToolWorkflow.from_dict(raw)
    with pytest.raises(FormatError, match="requires a boolean condition"):
        bind_tool_workflow(
            _episode("delivery.workflow-episode.json"),
            workflow,
            {"delivery": True, "price": 10, "fee": 2},
        )
    raw["steps"][0]["condition"] = {"result": "add_fee"}
    with pytest.raises(FormatError, match="cannot read result"):
        ToolWorkflow.from_dict(raw)
    raw["steps"][0]["condition"] = {"input": "delivery"}
    raw["steps"][0]["when_false"] = "route"
    with pytest.raises(FormatError, match="contains a cycle"):
        ToolWorkflow.from_dict(raw)


def test_batching_redirects_a_branch_to_the_replacement_group():
    raw = _delivery()
    raw["steps"][1]["next"] = "second"
    raw["steps"].insert(
        2,
        {
            "id": "second",
            "tool": "add",
            "arguments": {"left": 3, "right": {"input": "fee"}},
            "next": "delivery_total",
            "on_error": "unavailable",
        },
    )
    raw["steps"][4]["answer_json"]["adjustment"] = {"result": "second"}
    workflow = ToolWorkflow.from_dict(raw)
    [candidate] = propose_tool_workflow_batches(workflow)
    assert candidate.call_ids == ("add_fee", "second")
    assert candidate.workflow.to_dict()["steps"][0]["when_true"] == candidate.group_id
    episode = _episode("delivery.workflow-episode.json")
    for delivery in (False, True):
        args = {"delivery": delivery, "price": 10, "fee": 2}
        before = run_tool_workflow(bind_tool_workflow(episode, workflow, args))
        after = run_tool_workflow(bind_tool_workflow(episode, candidate.workflow, args))
        assert before.outputs == after.outputs
        assert before.transcript.summary()["tool_calls"] == 2 * int(delivery)
        assert after.transcript.summary()["tool_calls"] == 2 * int(delivery)
        assert before.transcript.summary()["model_turns"] - after.transcript.summary()[
            "model_turns"
        ] == int(delivery)


def test_review_binds_each_boolean_choice_to_the_request_before_dispatch():
    raw = _delivery()
    raw["steps"][0]["when_true"] = "confirm"
    raw["steps"].insert(
        1,
        {
            "id": "confirm",
            "condition": True,
            "when_true": "add_fee",
            "when_false": "pickup",
        },
    )
    workflow = ToolWorkflow.from_dict(raw)
    episode = _episode("delivery.workflow-episode.json")
    bound = bind_tool_workflow(
        episode, workflow, {"delivery": True, "price": 10, "fee": 2}
    )
    trace = run_tool_workflow(bound)
    review = review_tool_workflow_branches(bound, trace)
    first, second = review.decisions
    assert [first.step_id, second.step_id] == ["route", "confirm"]
    assert [first.destination, second.destination] == ["confirm", "add_fee"]
    assert first.condition is second.condition is True
    assert first.request_fingerprint == second.request_fingerprint
    assert first.request_fingerprint == trace.transcript.attempts[0].request_fingerprint
    assert verify_tool_workflow_branch_review(bound, trace, review.to_dict()) == review

    altered = review.to_dict()
    altered["decisions"][1]["condition"] = False
    with pytest.raises(ReplayMismatchError, match="differs from verified replay"):
        verify_tool_workflow_branch_review(bound, trace, altered)
    with pytest.raises(ReplayMismatchError, match="trace differs"):
        review_tool_workflow_branches(bound, replace(trace, outputs={"total": 13.0}))


def test_review_accepts_verified_workflows_without_boolean_conditions():
    episode = _episode("delivery.workflow-episode.json")
    path = _EXAMPLES / "delivery.fee.tool-workflow.json"
    workflow = ToolWorkflow.from_dict(json.loads(path.read_bytes()))
    bound = bind_tool_workflow(episode, workflow, {"zone": "city"})
    trace = run_tool_workflow(bound)
    assert review_tool_workflow_branches(bound, trace).decisions == ()


def test_cli_reviews_and_replays_the_pickup_branch(tmp_path, capsys):
    episode = _EXAMPLES / "delivery.workflow-episode.json"
    workflow = _EXAMPLES / "delivery.optional-fee.tool-workflow.json"
    inputs = tmp_path / "pickup.json"
    inputs.write_text(
        json.dumps({"delivery": False, "price": 35, "fee": 6}), encoding="utf-8"
    )
    trace = tmp_path / "trace.json"
    review = tmp_path / "review.json"
    paths = list(map(str, (episode, workflow, inputs, trace)))
    assert main(["tool-workflow-run", *paths]) == 0
    assert main(["tool-workflow-review-branches", *paths, str(review)]) == 0
    assert main(["replay-tool-workflow-branch-review", *paths, str(review)]) == 0
    source = trace.read_bytes()
    assert main(["tool-workflow-review-branches", *paths, str(trace)]) == 1
    assert "would overwrite input" in capsys.readouterr().err
    assert trace.read_bytes() == source
    raw = json.loads(review.read_bytes())
    [decision] = raw["decisions"]
    assert decision["destination"] == "pickup"
    assert decision["condition"] is False
    assert (
        decision["request_sha256"]
        == json.loads(source)["trace"]["attempts"][0]["request_sha256"]
    )
    decision["destination"] = "delivery_total"
    review.write_text(json.dumps(raw), encoding="utf-8")
    assert main(["replay-tool-workflow-branch-review", *paths, str(review)]) == 1
    assert "differs from verified replay" in capsys.readouterr().err


def _graph_delivery():
    raw = _delivery()
    raw["steps"][0]["condition"] = {
        "graph": {
            "schema": "decisiongraph.graph.v2",
            "nodes": [
                {
                    "id": "shipping",
                    "op": "input",
                    "name": "shipping",
                    "type": "boolean",
                },
                {"id": "fee", "op": "input", "name": "fee", "type": "number"},
                {"id": "zero", "op": "literal", "value": 0},
                {"id": "waived", "op": "equals", "args": ["fee", "zero"]},
                {"id": "nonzero_fee", "op": "negate", "args": ["waived"]},
                {"id": "apply", "op": "both", "args": ["shipping", "nonzero_fee"]},
            ],
            "outputs": {"apply_fee": "apply", "quoted_fee": "fee"},
        },
        "arguments": {"shipping": {"input": "delivery"}, "fee": {"input": "fee"}},
        "output": "apply_fee",
    }
    return raw


@pytest.mark.parametrize(
    ("delivery", "fee", "destination"),
    [
        (True, 2, "add_fee"),
        (True, -2, "add_fee"),
        (True, 0, "pickup"),
        (False, 4, "pickup"),
    ],
)
def test_graph_condition_binds_scalar_inputs_and_routes_without_a_dispatch(
    delivery,
    fee,
    destination,
):
    workflow = ToolWorkflow.from_dict(_graph_delivery())
    bound = bind_tool_workflow(
        _episode("delivery.workflow-episode.json"),
        workflow,
        {"delivery": delivery, "price": 10, "fee": fee},
    )
    trace = run_tool_workflow(bound)
    [decision] = review_tool_workflow_branches(bound, trace).decisions
    condition = workflow.steps["route"].condition
    assert decision.graph_fingerprint == condition.predicate.graph.fingerprint
    assert decision.destination == destination
    assert decision.condition is (destination == "add_fee")
    assert trace.transcript.summary()["tool_calls"] == int(destination == "add_fee")
    assert trace.outputs["total"] == (10 + fee if destination == "add_fee" else 10)
    assert ToolWorkflow.from_dict(workflow.to_dict()) == workflow
    verify_tool_workflow(bound, trace)


def test_graph_condition_rejects_a_numeric_output_and_a_wrongly_typed_source():
    raw = _graph_delivery()
    predicate = raw["steps"][0]["condition"]
    predicate["output"] = "quoted_fee"
    with pytest.raises(FormatError, match="must select a boolean output"):
        ToolWorkflow.from_dict(raw)
    predicate["output"] = "apply_fee"
    predicate["arguments"]["fee"] = {"result": "add_fee"}
    with pytest.raises(FormatError, match="cannot read result"):
        ToolWorkflow.from_dict(raw)
    predicate["arguments"]["fee"] = {"input": "delivery"}
    workflow = ToolWorkflow.from_dict(raw)
    with pytest.raises(FormatError, match=r"condition 'route'.fee requires number"):
        bind_tool_workflow(
            _episode("delivery.workflow-episode.json"),
            workflow,
            {"delivery": True, "price": 10, "fee": 2},
        )


def _overflow_delivery():
    raw = _graph_delivery()
    graph = raw["steps"][0]["condition"]["graph"]
    graph["nodes"].extend([
        {"id": "scale", "op": "literal", "value": 1e308},
        {"id": "scaled", "op": "multiply", "args": ["fee", "scale"]},
    ])
    next(node for node in graph["nodes"] if node["id"] == "waived")["args"] = [
        "scaled",
        "zero",
    ]
    return raw


def test_graph_condition_evaluation_error_does_not_choose_the_false_route():
    workflow = ToolWorkflow.from_dict(_overflow_delivery())
    bound = bind_tool_workflow(
        _episode("delivery.workflow-episode.json"),
        workflow,
        {"delivery": True, "price": 10, "fee": 2},
    )
    with pytest.raises(EvaluationError, match="scaled"):
        run_tool_workflow(bound)


def test_graph_error_fallback_is_distinct_from_a_false_condition():
    raw = _overflow_delivery()
    raw["steps"][0]["on_error"] = "unavailable"
    workflow = ToolWorkflow.from_dict(raw)
    bound = bind_tool_workflow(
        _episode("delivery.workflow-episode.json"),
        workflow,
        {"delivery": True, "price": 10, "fee": 2},
    )
    trace = run_tool_workflow(bound)
    assert trace.outputs == {"available": False}
    assert trace.transcript.summary()["model_turns"] == 1
    assert trace.transcript.summary()["tool_calls"] == 0
    review = review_tool_workflow_branches(bound, trace)
    [choice] = review.decisions
    assert choice.condition is None
    assert choice.destination == "unavailable"
    assert "scaled" in choice.error
    assert verify_tool_workflow_branch_review(bound, trace, review.to_dict()) == review


def test_branch_graph_fallback_redirects_to_a_batched_tool_group():
    raw = _overflow_delivery()
    raw["steps"][0]["on_error"] = "add_fee"
    raw["steps"][1]["next"] = "apply_surcharge"
    raw["steps"].insert(
        2,
        {
            "id": "apply_surcharge",
            "tool": "add",
            "arguments": {"left": {"input": "price"}, "right": 1},
            "next": "delivery_total",
            "on_error": "unavailable",
        },
    )
    raw["steps"][4]["answer_json"]["surcharge"] = {"result": "apply_surcharge"}
    workflow = ToolWorkflow.from_dict(raw)
    [candidate] = propose_tool_workflow_batches(workflow)
    assert candidate.workflow.to_dict()["steps"][0]["on_error"] == candidate.group_id
    args = {"delivery": True, "price": 10, "fee": 2}
    episode = _episode("delivery.workflow-episode.json")
    bound = bind_tool_workflow(episode, candidate.workflow, args)
    trace = run_tool_workflow(bound)
    assert trace.outputs == {"total": 12.0, "surcharge": 11.0}
    assert trace.transcript.summary()["tool_calls"] == 2
    assert trace.transcript.summary()["model_turns"] == 2
    [choice] = review_tool_workflow_branches(bound, trace).decisions
    assert choice.condition is None
    assert choice.destination == candidate.group_id
