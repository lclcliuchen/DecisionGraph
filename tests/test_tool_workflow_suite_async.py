import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ldp.experiment import ReplayMismatchError
from ldp.formats import encode
from ldp.tooling import (
    AsyncToolTimeoutError,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    evaluate_tool_workflow,
    evaluate_tool_workflow_async,
    verify_tool_workflow_evaluation,
)
from ldp.tooling.tools import ToolResult
from ldp.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def inputs():
    raw = _read("delivery.selection-training.tool-workflow-suite.json")
    holdout = _read("delivery.selection-holdout.tool-workflow-suite.json")
    raw["cases"].append(holdout["cases"][1])
    return (
        ToolEpisode.from_dict(_read("delivery.workflow-episode.json")),
        ToolWorkflow.from_dict(_read("delivery.batch.tool-workflow.json")),
        ToolWorkflowSuite.from_dict(raw),
    )


def test_async_suite_keeps_report_order_and_replenishes_work_under_shared_limit(inputs):
    completion = []

    async def exercise():
        first_price_ready = asyncio.Event()
        active = 0
        peak = 0

        class CoordinatedExecutor:
            async def execute(self, tool, call):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    if (
                        tool.name == "unit_price"
                        and json.loads(call.arguments)["key"] == "starter"
                    ):
                        await first_price_ready.wait()
                    await asyncio.sleep(0)
                    result = tool.execute(call)
                    if tool.name == "add":
                        completion.append(result.value)
                        if result.value == 35.5:
                            first_price_ready.set()
                    return result
                finally:
                    active -= 1

        observed = await asyncio.wait_for(
            evaluate_tool_workflow_async(
                *inputs,
                case_workers=2,
                executor=CoordinatedExecutor(),
                tool_concurrency=3,
            ),
            timeout=2,
        )
        return observed, peak, active

    asynchronous, peak, active = asyncio.run(exercise())
    assert completion == [22.0, 35.5, 79.0]
    assert peak == 3
    assert active == 0
    assert [case.trace.transcript.id for case in asynchronous.results] == [
        case.id for case in inputs[2].cases
    ]
    assert asynchronous.metrics().model_turns == 12
    raw = asynchronous.to_dict()
    assert encode(raw) == encode(evaluate_tool_workflow(*inputs).to_dict())
    assert verify_tool_workflow_evaluation(*inputs, raw) == asynchronous


def test_async_suite_cancels_other_cases_when_a_tool_result_fails_replay(inputs):
    started = []
    cleaned = []

    async def exercise():
        prices_ready = asyncio.Event()
        never = asyncio.Event()

        class WrongPrice:
            async def execute(self, tool, call):
                if tool.name != "unit_price":
                    return tool.execute(call)
                key = json.loads(call.arguments)["key"]
                started.append(key)
                if len(started) == 2:
                    prices_ready.set()
                try:
                    if key == "starter":
                        await prices_ready.wait()
                        return ToolResult(call.id, -1.0)
                    await never.wait()
                    return tool.execute(call)
                finally:
                    cleaned.append(key)

        return await asyncio.wait_for(
            evaluate_tool_workflow_async(
                *inputs, case_workers=2, executor=WrongPrice(), tool_concurrency=2
            ),
            timeout=2,
        )

    with pytest.raises(ReplayMismatchError, match="differs from its declaration"):
        asyncio.run(exercise())
    assert started == ["starter", "sensor"]
    assert set(cleaned) == set(started)


def test_cancelled_suite_cleans_active_executor_and_unadmitted_calls(inputs):
    started = []
    cleaned = []

    async def exercise():
        ready = asyncio.Event()
        never = asyncio.Event()

        class Waiting:
            async def execute(self, tool, call):
                started.append(call.id)
                ready.set()
                try:
                    await never.wait()
                    return tool.execute(call)
                finally:
                    cleaned.append(call.id)

        task = asyncio.create_task(
            evaluate_tool_workflow_async(
                *inputs, case_workers=3, executor=Waiting(), tool_concurrency=1
            )
        )
        try:
            await asyncio.wait_for(ready.wait(), timeout=2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(exercise())
    assert started == ["workflow-read_price"]
    assert cleaned == started


def test_async_suite_propagates_tool_deadline_and_drains_its_executor(inputs):
    started = []
    cleaned = []

    async def exercise():
        never = asyncio.Event()

        class Delayed:
            async def execute(self, tool, call):
                started.append(call.id)
                try:
                    await never.wait()
                    return tool.execute(call)
                finally:
                    cleaned.append(call.id)

        return await asyncio.wait_for(
            evaluate_tool_workflow_async(
                *inputs,
                case_workers=2,
                executor=Delayed(),
                tool_concurrency=1,
                tool_timeout=0.01,
            ),
            timeout=2,
        )

    with pytest.raises(AsyncToolTimeoutError, match="workflow-read_price"):
        asyncio.run(exercise())
    assert started
    assert cleaned == started


def test_async_suite_validates_all_cases_before_starting_an_executor(inputs):
    episode, workflow, suite = inputs
    first, second, last = suite.cases
    invalid = replace(last, inputs={**last.inputs, "quantity": "invalid"})
    suite = replace(suite, cases=(first, second, invalid))

    class Unexpected:
        async def execute(self, _tool, _call):
            pytest.fail("an invalid suite started its executor")

    with pytest.raises(FormatError, match="quantity"):
        asyncio.run(
            evaluate_tool_workflow_async(
                episode, workflow, suite, executor=Unexpected()
            )
        )
