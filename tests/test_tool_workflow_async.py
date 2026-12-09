import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph import ReplayMismatchError
from decisiongraph.formats import encode
from decisiongraph.tooling import (
    AsyncToolTimeoutError,
    StopReason,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowProgress,
    bind_tool_workflow,
    iter_tool_workflow,
    iter_tool_workflow_async,
    run_tool_workflow,
    run_tool_workflow_async,
    verify_tool_workflow,
)
from decisiongraph.tooling.tools import ToolResult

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


def test_async_workflow_resume_only_dispatches_new_attempts(bound, tmp_path):
    seen = []
    path = tmp_path / "delivery.checkpoint.json"

    class Observe:
        async def execute(self, tool, call):
            seen.append(tool.name)
            return tool.execute(call)

    async def exercise():
        executor = Observe()
        [opening] = [
            progress
            async for progress in iter_tool_workflow_async(
                bound,
                max_new_attempts=1,
                executor=executor,
                tool_parallelism=2,
            )
        ]
        path.write_text(encode(opening.to_dict()), encoding="utf-8")
        assert seen == ["unit_price", "delivery_fee"]
        seen.clear()
        saved = ToolWorkflowProgress.from_dict(
            json.loads(path.read_text(encoding="utf-8"))
        )
        assert saved == next(iter_tool_workflow(bound, max_new_attempts=1))
        checked = [
            progress
            async for progress in iter_tool_workflow_async(
                bound,
                resume=saved,
                max_new_attempts=0,
                executor=executor,
            )
        ]
        assert checked == [saved]
        assert seen == []

        forged = replace(
            saved, attempts=(replace(saved.attempts[0], request_fingerprint="a" * 64),)
        )
        with pytest.raises(ReplayMismatchError, match="attempt 1 differs"):
            await anext(
                iter_tool_workflow_async(bound, resume=forged, executor=executor)
            )
        assert seen == []

        resumed = [
            progress
            async for progress in iter_tool_workflow_async(
                bound,
                resume=saved,
                executor=executor,
                tool_parallelism=2,
            )
        ]
        assert seen == ["multiply", "add"]
        assert [len(progress.attempts) for progress in resumed] == [2, 3, 4]
        return resumed[-1]

    resumed = asyncio.run(exercise())
    assert resumed.trace().to_dict() == run_tool_workflow(bound).to_dict()


def test_workflow_deadline_can_resume_after_a_complete_group(bound):
    class StalledSubtotal:
        async def execute(self, tool, call):
            if tool.name == "multiply":
                await asyncio.Event().wait()
            return tool.execute(call)

    async def exercise():
        executor = StalledSubtotal()
        with pytest.raises(AsyncToolTimeoutError) as direct:
            await run_tool_workflow_async(bound, executor=executor, tool_timeout=0.02)
        assert direct.value.call_id == "workflow-subtotal"

        saved = next(iter_tool_workflow(bound, max_new_attempts=1))
        payload = encode(saved.to_dict())
        staged = iter_tool_workflow_async(
            bound, resume=saved, executor=executor, tool_timeout=0.02
        )
        with pytest.raises(AsyncToolTimeoutError, match="workflow-subtotal"):
            await anext(staged)
        assert payload == encode(saved.to_dict())
        restore = ToolWorkflowProgress.from_dict(json.loads(payload))
        return [
            checkpoint
            async for checkpoint in iter_tool_workflow_async(bound, resume=restore)
        ][-1]

    recovered = asyncio.run(asyncio.wait_for(exercise(), timeout=2))
    assert recovered.trace().to_dict() == run_tool_workflow(bound).to_dict()
