import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.cli import main
from decisiongraph.decision import EvaluationError
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.tooling import (
    StopReason,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    WorkflowPathEnd,
    WorkflowSelectionLimits,
    bind_tool_workflow,
    plan_tool_workflow,
    run_tool_workflow,
    select_tool_workflow,
    verify_tool_workflow_plan,
)
from decisiongraph.tooling.tools import ToolSpec
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(name):
    return json.loads((_EXAMPLES / name).read_bytes())


@pytest.fixture
def episode():
    return ToolEpisode.from_dict(_load("delivery.workflow-episode.json"))


def _call(name):
    return {"id": name, "tool": "add", "arguments": {"left": 10, "right": 0}}


def _resource_workflow():
    return {
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "probe",
        "inputs": {"mode": "number"},
        "steps": [
            {
                **_call("probe"),
                "arguments": {"left": {"input": "mode"}, "right": 0},
                "next": "choose",
                "on_error": "done",
            },
            {
                "id": "choose",
                "condition": {
                    "graph": {
                        "schema": "decisiongraph.graph.v2",
                        "nodes": [
                            {
                                "id": "seen",
                                "op": "input",
                                "name": "mode",
                                "type": "number",
                            },
                            {"id": "group", "op": "literal", "value": 1},
                            {"id": "equal", "op": "equals", "args": ["seen", "group"]},
                        ],
                        "outputs": {"use_group": "equal"},
                    },
                    "output": "use_group",
                    "arguments": {"mode": {"result": "probe"}},
                },
                "when_true": "large",
                "when_false": "alpha",
            },
            {
                "id": "large",
                "calls": [_call(name) for name in ("row_a", "row_b", "row_c", "row_d")],
                "next": "done",
                "on_error": "done",
            },
            {**_call("alpha"), "next": "beta", "on_error": "done"},
            {**_call("beta"), "next": "done", "on_error": "done"},
            {"id": "done", "answer": ["Quote ready."]},
        ],
    }


def _enumerate_paths(steps, path, replies, calls, turn_cap, call_cap):
    """Enumerate every controller prefix for this explicit fixture DAG."""
    if replies == turn_cap:
        yield path[:-1], replies, calls, "model_turn_budget"
        return
    current = path[-1]
    step = steps[current]
    if "answer" in step:
        yield path, replies + 1, calls, "answer"
        return
    if "condition" in step:
        successors = {step["when_true"], step["when_false"]}
    else:
        replies += 1
        group = len(step.get("calls", [step]))
        if calls + group > call_cap:
            yield path, replies, calls, "tool_call_budget"
            return
        calls += group
        successors = {step["next"], step["on_error"]}
    for target in successors:
        yield from _enumerate_paths(
            steps, (*path, target), replies, calls, turn_cap, call_cap
        )


def _observed(path):
    return path.steps, path.model_replies, path.tool_calls, path.end


@pytest.mark.parametrize("turn_cap", [1, 2, 3, 5])
@pytest.mark.parametrize("call_cap", [0, 1, 2, 3, 5, 8])
def test_dynamic_paths_match_independent_enumeration_and_observed_use(
    episode,
    turn_cap,
    call_cap,
):
    raw = _resource_workflow()
    workflow = ToolWorkflow.from_dict(raw)
    episode = replace(
        episode,
        limits=replace(episode.limits, model_turns=turn_cap, tool_calls=call_cap),
    )
    paths = set(
        _enumerate_paths(
            {step["id"]: step for step in raw["steps"]},
            (raw["start"],),
            0,
            0,
            turn_cap,
            call_cap,
        )
    )
    for mode in (0, 1):
        bound = bind_tool_workflow(episode, workflow, {"mode": mode})
        plan = plan_tool_workflow(bound)
        assert _observed(plan.most_replies) in paths
        assert _observed(plan.most_calls) in paths
        assert plan.most_replies.model_replies == max(path[1] for path in paths)
        assert plan.tool_calls == max(path[2] for path in paths)
        assert plan.model_turns == min(
            turn_cap, plan.most_replies.model_replies + episode.limits.model_retries
        )
        actual = run_tool_workflow(bound).transcript.summary()
        assert actual["model_turns"] <= plan.model_turns
        assert actual["tool_calls"] <= plan.tool_calls


def test_witnesses_maximize_different_routes_without_running_tools(
    episode, monkeypatch
):
    def fail(*_args):
        pytest.fail("planning dispatched a tool")

    monkeypatch.setattr(ToolSpec, "execute", fail)
    workflow = ToolWorkflow.from_dict(_resource_workflow())
    episode = replace(
        episode, limits=replace(episode.limits, model_turns=8, tool_calls=8)
    )
    bound = bind_tool_workflow(episode, workflow, {"mode": 0})
    plan = plan_tool_workflow(bound)
    assert plan.most_replies.steps == ("probe", "choose", "alpha", "beta", "done")
    assert plan.most_replies.model_replies == 4
    assert plan.most_replies.tool_calls == 3
    assert plan.most_calls.steps == ("probe", "choose", "large", "done")
    assert plan.most_calls.model_replies == 3
    assert plan.tool_calls == 5
    assert plan.most_calls.end is WorkflowPathEnd.ANSWER
    assert verify_tool_workflow_plan(bound, plan.to_dict()) == plan


@pytest.mark.parametrize("filename", ["delivery.optional-fee", "delivery.graph-fee"])
def test_planner_resolves_pure_input_conditions(episode, filename):
    workflow = ToolWorkflow.from_dict(_load(f"{filename}.tool-workflow.json"))
    suite = _load(f"{filename}.tool-workflow-suite.json")
    for row in suite["cases"]:
        bound = bind_tool_workflow(episode, workflow, row["inputs"])
        plan = plan_tool_workflow(bound)
        count = len(row["expected_calls"])
        assert plan.tool_calls == count
        assert plan.most_replies.model_replies == count + 1
        assert plan.most_replies.end is WorkflowPathEnd.ANSWER
        assert plan.most_replies.steps[0] == "route"


@pytest.mark.parametrize("fallback", [False, True])
def test_known_condition_failure_only_plans_the_reachable_fallback(episode, fallback):
    raw = _load("delivery.graph-fee.tool-workflow.json")
    route = raw["steps"][0]
    graph = route["condition"]["graph"]
    graph["nodes"].extend([
        {"id": "scale", "op": "literal", "value": 2},
        {"id": "scaled", "op": "multiply", "args": ["fee", "scale"]},
        {"id": "overflow", "op": "equals", "args": ["scaled", "fee"]},
    ])
    graph["outputs"]["apply_fee"] = "overflow"
    if fallback:
        route["on_error"] = "unavailable"
    else:
        route.pop("on_error")
    workflow = ToolWorkflow.from_dict(raw)
    bound = bind_tool_workflow(
        episode, workflow, {"delivery": True, "price": 10, "fee": 1e308}
    )
    plan = plan_tool_workflow(bound)
    assert plan.tool_calls == 0
    if fallback:
        assert plan.most_replies.steps == ("route", "unavailable")
        assert plan.most_replies.model_replies == 1
        assert run_tool_workflow(bound).transcript.stop_reason is StopReason.COMPLETED
    else:
        assert plan.most_replies.end is WorkflowPathEnd.CONDITION_ERROR
        assert plan.model_turns == 0
        with pytest.raises(EvaluationError, match="scaled"):
            run_tool_workflow(bound)


def test_model_error_allowance_includes_the_last_failed_attempt(episode):
    workflow = ToolWorkflow.from_dict({
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "done",
        "inputs": {"message": "label"},
        "steps": [{"id": "done", "answer": [{"input": "message"}]}],
    })
    episode = replace(
        episode, limits=replace(episode.limits, model_turns=5, model_retries=2)
    )
    bound = bind_tool_workflow(episode, workflow, {"message": ""})
    plan = plan_tool_workflow(bound)
    actual = run_tool_workflow(bound).transcript
    assert plan.model_turns == len(actual.attempts) == 3
    assert plan.model_retries == 2
    assert actual.stop_reason is StopReason.MODEL_ERRORS


def test_verification_rejects_a_changed_binding_path_or_schema(episode):
    workflow = ToolWorkflow.from_dict(_resource_workflow())
    bound = bind_tool_workflow(episode, workflow, {"mode": 1})
    document = plan_tool_workflow(bound).to_dict()
    other = bind_tool_workflow(episode, workflow, {"mode": 0})
    with pytest.raises(ReplayMismatchError, match="binding differs"):
        verify_tool_workflow_plan(other, document)
    document["most_calls"]["steps"] = ["done"]
    with pytest.raises(ReplayMismatchError, match="recomputed bounds"):
        verify_tool_workflow_plan(bound, document)
    document["schema"] = "unknown"
    with pytest.raises(FormatError, match="schema must be"):
        verify_tool_workflow_plan(bound, document)


def test_selection_reserves_one_alternative_across_the_whole_holdout(episode):
    done = {"id": "ready", "answer": ["Ready."]}
    common = {
        "schema": "decisiongraph.tool-workflow.v2",
        "inputs": {"request": "number", "group": "boolean"},
    }
    baseline = ToolWorkflow.from_dict({**common, "start": "ready", "steps": [done]})

    serial = ToolWorkflow.from_dict({
        **common,
        "start": "route",
        "steps": [
            {
                "id": "route",
                "condition": {"input": "group"},
                "when_true": "first",
                "when_false": "ready",
            },
            {**_call("first"), "next": "second", "on_error": "ready"},
            {**_call("second"), "next": "ready", "on_error": "ready"},
            done,
        ],
    })
    grouped = ToolWorkflow.from_dict({
        **common,
        "start": "route",
        "steps": [
            {
                "id": "route",
                "condition": {"input": "group"},
                "when_true": "ready",
                "when_false": "batch",
            },
            {
                "id": "batch",
                "calls": [_call(name) for name in ("one", "two", "three")],
                "next": "ready",
                "on_error": "ready",
            },
            done,
        ],
    })

    def cases(name, start):
        return ToolWorkflowSuite.from_dict({
            "schema": "decisiongraph.tool-workflow-suite.v2",
            "id": name,
            "cases": [
                {
                    "id": f"{name}-{mode}",
                    "inputs": {"request": start + mode, "group": bool(mode)},
                    "expected_final": "Ready.",
                    "expected_calls": [],
                }
                for mode in (0, 1)
            ],
        })

    result = select_tool_workflow(
        episode,
        baseline,
        (serial, grouped),
        cases("train", 1),
        cases("holdout", 10),
        limits=WorkflowSelectionLimits(15, 8, plan_resources=True),
    )
    assert result.reserved_turns == 15  # 9 training, 2 holdout baseline, 4 one rival
    assert result.reserved_calls == 8  # 5 training, 0 holdout baseline, 3 one rival
    assert result.selected_index == 0
    assert result.summary()["model_turns"] == 11
    assert result.summary()["tool_calls"] == 5


def test_cli_previews_and_replays_typed_graph_routes(tmp_path, capsys):
    paths = [
        str(_EXAMPLES / "delivery.workflow-episode.json"),
        str(_EXAMPLES / "delivery.graph-fee.tool-workflow.json"),
    ]
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"delivery": True, "price": 35, "fee": 0}))
    report = tmp_path / "plan.json"
    args = [*paths, str(inputs), str(report)]

    assert main(["tool-workflow-plan", *args]) == 0
    value = json.loads(report.read_bytes())
    assert json.loads(capsys.readouterr().out) == value
    assert value["tool_calls"] == 0
    assert value["model_turns"] == 1
    assert value["most_replies"]["steps"] == ["route", "base_total"]
    assert main(["replay-tool-workflow-plan", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"verified": 1, **value}

    assert main(["tool-workflow-plan", *args[:-1], str(inputs)]) == 1
    assert "overwrite input" in capsys.readouterr().err
    assert json.loads(inputs.read_bytes())["fee"] == 0
    inputs.write_text(json.dumps({"delivery": True, "price": 35, "fee": 6}))
    assert main(["replay-tool-workflow-plan", *args]) == 1
    assert "binding differs" in capsys.readouterr().err
    assert json.loads(report.read_bytes()) == value
