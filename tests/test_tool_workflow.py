import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph import FormatError, ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    StopReason,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowTrace,
    bind_tool_workflow,
    run_tool_workflow,
    verify_tool_episode,
    verify_tool_workflow,
)
from decisiongraph.tooling.tools import ToolError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def program():
    return _read("inventory.tool-workflow.json")


@pytest.fixture
def episode():
    return ToolEpisode.from_dict(_read("inventory.workflow-episode.json"))


@pytest.mark.parametrize(
    ("product", "quantity", "answer", "calls"),
    [
        (
            "starter",
            6,
            "Order total: 72.0.",
            ["stock", "eligible", "price", "multiply"],
        ),
        ("sensor", 2, "Order total: 19.0.", ["stock", "eligible", "price", "multiply"]),
        ("retired", 1, "Product is out of stock.", ["stock"]),
        ("sensor", 9, "Requested quantity is unavailable.", ["stock", "eligible"]),
        ("unknown", 2, "Unknown product.", ["stock"]),
        ("accessory", 4, "Price is unavailable.", ["stock", "eligible", "price"]),
    ],
)
def test_workflow_reacts_to_local_inventory(
    program, episode, product, quantity, answer, calls
):
    workflow = ToolWorkflow.from_dict(program)
    bound = bind_tool_workflow(
        episode, workflow, {"product": product, "quantity": quantity}
    )
    report = run_tool_workflow(bound)
    assert report.summary()["final_text"] == answer
    assert report.summary()["model_turns"] == len(calls) + 1
    assert report.transcript.stop_reason is StopReason.COMPLETED
    assert [
        call.name
        for attempt in report.transcript.attempts
        for call in attempt.reply.calls
    ] == calls
    if "multiply" in calls:
        observed = report.transcript.attempts
        stock = observed[0].tool_results[0].value
        price = observed[2].tool_results[0].value
        assert json.loads(observed[1].reply.calls[0].arguments) == {
            "stock": stock,
            "quantity": quantity,
        }
        assert json.loads(observed[3].reply.calls[0].arguments) == {
            "left": price,
            "right": quantity,
        }
        assert observed[3].tool_results[0].value == price * quantity
    saved = ToolWorkflowTrace.from_dict(json.loads(encode(report.to_dict())))
    verify_tool_workflow(bound, saved)


@pytest.mark.parametrize(
    "change", ["cycle", "invalid-reference", "branch-error", "unreachable"]
)
def test_workflow_requires_an_acyclic_graph_with_definite_success_references(
    program, change
):
    steps = {item["id"]: item for item in program["steps"]}
    if change == "cycle":
        steps["calculate"]["next"] = "read_stock"
        message = "contains a cycle"
    elif change == "invalid-reference":
        steps["price_unavailable"]["answer"] = [{"result": "read_price"}]
        message = "cannot read result"
    elif change == "branch-error":
        steps["read_stock"]["on_error"] = "check_quantity"
        program["steps"].remove(steps["unknown_product"])
        message = "cannot read result"
    else:
        program["steps"].append({"id": "orphan", "answer": ["Unused state."]})
        message = "is unreachable"
    with pytest.raises(FormatError, match=message):
        ToolWorkflow.from_dict(program)


def test_workflow_binding_validates_tools_and_scalar_inputs(program, episode):
    workflow = ToolWorkflow.from_dict(program)
    with pytest.raises(FormatError, match="workflow input 'quantity' requires number"):
        bind_tool_workflow(episode, workflow, {"product": "starter", "quantity": True})
    with pytest.raises(FormatError, match="undeclared tool"):
        bind_tool_workflow(
            replace(episode, tools=episode.tools[:-1]),
            workflow,
            {"product": "starter", "quantity": 6},
        )
    program["steps"][0]["arguments"]["key"] = {"input": "quantity"}
    with pytest.raises(
        FormatError, match=r"workflow argument 'read_stock'\.key requires label"
    ):
        bind_tool_workflow(
            episode,
            ToolWorkflow.from_dict(program),
            {"product": "starter", "quantity": 6},
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("graph-result", r"'calculate'\.left requires number"),
        ("wrong-branch", "branch at 'read_stock' cannot match boolean"),
        ("unknown-parameter", "arguments must match tool 'multiply'"),
    ],
)
def test_workflow_binding_checks_declared_tool_output_types(
    program, episode, mutation, message
):
    steps = {item["id"]: item for item in program["steps"]}
    if mutation == "graph-result":
        steps["calculate"]["arguments"]["left"] = {"result": "check_quantity"}
    elif mutation == "wrong-branch":
        steps["read_stock"]["branches"][0]["equals"] = False
    else:
        del steps["calculate"]["arguments"]["right"]
    workflow = ToolWorkflow.from_dict(program)
    with pytest.raises(FormatError, match=message):
        bind_tool_workflow(episode, workflow, {"product": "starter", "quantity": 6})


def test_mixed_lookup_results_preserve_the_local_error_path(program, episode):
    source = episode.to_dict()
    price = next(item for item in source["tools"] if item["name"] == "price")
    price["entries"]["sensor"] = "Ask for pricing"
    episode = ToolEpisode.from_dict(source)
    workflow = ToolWorkflow.from_dict(program)

    first = bind_tool_workflow(episode, workflow, {"product": "starter", "quantity": 6})
    second = bind_tool_workflow(episode, workflow, {"product": "sensor", "quantity": 2})
    assert run_tool_workflow(first).summary()["final_text"] == "Order total: 72.0."
    traced = run_tool_workflow(second)
    assert traced.summary()["final_text"] == "Unable to calculate a quote."
    assert traced.transcript.attempts[2].tool_results[0].value == "Ask for pricing"
    assert (
        traced.transcript.attempts[3].tool_results[0].error
        is ToolError.INVALID_ARGUMENTS
    )
    verify_tool_workflow(second, traced)


def test_workflow_verifier_rejects_changed_inputs_and_rewrites_to_final_text(
    program, episode
):
    workflow = ToolWorkflow.from_dict(program)
    bound = bind_tool_workflow(episode, workflow, {"product": "starter", "quantity": 6})
    trace = run_tool_workflow(bound)
    alternative = bind_tool_workflow(
        episode, workflow, {"product": "starter", "quantity": 2}
    )
    with pytest.raises(ReplayMismatchError, match="binding differs"):
        verify_tool_workflow(alternative, trace)
    last = trace.transcript.attempts[-1]
    changed = replace(last, reply=replace(last.reply, content="Order total: 7.0."))
    altered = replace(
        trace,
        transcript=replace(
            trace.transcript, attempts=(*trace.transcript.attempts[:-1], changed)
        ),
    )
    verify_tool_episode(episode, altered.transcript)
    with pytest.raises(ReplayMismatchError, match="differs from local replay"):
        verify_tool_workflow(bound, altered)


def test_workflow_obeys_the_original_episode_tool_budget(program, episode):
    short = replace(episode, limits=replace(episode.limits, tool_calls=1))
    bound = bind_tool_workflow(
        short, ToolWorkflow.from_dict(program), {"product": "starter", "quantity": 6}
    )
    trace = run_tool_workflow(bound)
    assert trace.transcript.stop_reason is StopReason.TOOL_CALLS
    assert len(trace.transcript.attempts[0].tool_results) == 1
    assert trace.transcript.attempts[1].tool_results == ()
    verify_tool_workflow(bound, trace)
