import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ldp import ReplayMismatchError
from ldp.tooling import (
    StopReason,
    ToolEpisode,
    ToolWorkflow,
    bind_tool_workflow,
    run_tool_workflow,
    run_tool_workflow_async,
    verify_tool_workflow,
)
from ldp.tooling.tools import ToolResult

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def bound():
    return bind_tool_workflow(
        ToolEpisode.from_dict(_read("delivery.workflow-episode.json")),
        ToolWorkflow.from_dict(_read("delivery.batch.tool-workflow.json")),
        _read("delivery.workflow-inputs.json"),
    )


def test_async_workflow_awaits_group_without_reordering_observations(bound):
    completed = []

    async def exercise():
        fee_done = asyncio.Event()

        class ReverseFirstGroup:
            async def execute(self, tool, call):
                if tool.name == "unit_price":
                    await fee_done.wait()
                if tool.name == "delivery_fee":
                    fee_done.set()
                completed.append(tool.name)
                return tool.execute(call)

        return await asyncio.wait_for(
            run_tool_workflow_async(
                bound, executor=ReverseFirstGroup(), tool_parallelism=2
            ),
            timeout=2,
        )

    asynchronous = asyncio.run(exercise())
    assert completed == ["delivery_fee", "unit_price", "multiply", "add"]
    assert [
        result.call_id for result in asynchronous.transcript.attempts[0].tool_results
    ] == [
        "workflow-read_price",
        "workflow-read_fee",
    ]
    assert asynchronous.to_dict() == run_tool_workflow(bound).to_dict()
    verify_tool_workflow(bound, asynchronous)


def test_async_workflow_cancels_every_active_member_of_the_group(bound):
    started = []
    cleaned = []

    async def exercise():
        both_started = asyncio.Event()
        never = asyncio.Event()

        class Waiting:
            async def execute(self, tool, call):
                started.append(call.id)
                if len(started) == 2:
                    both_started.set()
                try:
                    await never.wait()
                    return tool.execute(call)
                finally:
                    cleaned.append(call.id)

        task = asyncio.create_task(
            run_tool_workflow_async(bound, executor=Waiting(), tool_parallelism=2)
        )
        try:
            await asyncio.wait_for(both_started.wait(), timeout=2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(exercise())
    assert set(started) == set(cleaned) == {"workflow-read_price", "workflow-read_fee"}


def test_async_workflow_respects_budget_before_dispatching_batch_suffix(bound):
    observed = []

    class Observe:
        async def execute(self, tool, call):
            observed.append(call.id)
            return tool.execute(call)

    limits = replace(bound.episode.limits, tool_errors=1)
    revised = bind_tool_workflow(
        replace(bound.episode, limits=limits),
        bound.workflow,
        {**bound.inputs, "product": "unknown"},
    )
    asynchronous = asyncio.run(
        run_tool_workflow_async(
            revised,
            executor=Observe(),
            tool_parallelism=2,
        )
    )
    assert observed == []
    assert asynchronous.transcript.stop_reason is StopReason.TOOL_ERRORS
    assert len(asynchronous.transcript.attempts[0].tool_results) == 1
    assert asynchronous.to_dict() == run_tool_workflow(revised).to_dict()


def test_async_workflow_rejects_wrong_results_before_continuing(bound):
    class Forge:
        async def execute(self, tool, call):
            return ToolResult(call.id, 0.0)

    with pytest.raises(ReplayMismatchError, match="differs from its declaration"):
        asyncio.run(
            run_tool_workflow_async(bound, executor=Forge(), tool_parallelism=2)
        )
