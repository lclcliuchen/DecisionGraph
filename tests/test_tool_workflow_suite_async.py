import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import decode, encode
from decisiongraph.records import write_document
from decisiongraph.tooling import (
    AsyncToolTimeoutError,
    AsyncWorkflowFailureReason,
    AsyncWorkflowSuiteCheckpoint,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    bind_tool_workflow,
    collect_tool_workflow_async,
    evaluate_tool_workflow,
    evaluate_tool_workflow_async,
    iter_tool_workflow,
    verify_tool_workflow_evaluation,
)
from decisiongraph.tooling.tools import ToolResult
from decisiongraph.values import FormatError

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


@pytest.mark.parametrize("retain", [False, True])
def test_async_collection_isolates_malformed_results_and_deadlines_then_resumes(
    inputs,
    retain,
):
    snapshots = []
    timed_out = []

    async def collect(resume=None):
        never = asyncio.Event()

        class UnreliableExecutor:
            async def execute(self, tool, call):
                arguments = json.loads(call.arguments)
                if tool.name == "unit_price" and arguments["key"] == "starter":
                    return ToolResult(call.id, float("nan"))
                if tool.name == "multiply" and arguments["right"] == 2:
                    try:
                        await never.wait()
                    finally:
                        timed_out.append(call.id)
                return tool.execute(call)

        return await asyncio.wait_for(
            collect_tool_workflow_async(
                *inputs,
                case_workers=3,
                executor=UnreliableExecutor(),
                tool_concurrency=4,
                tool_timeout=0.05,
                resume=resume,
                on_checkpoint=snapshots.append,
                keep_partial_cases=retain,
            ),
            timeout=2,
        )

    partial = asyncio.run(collect())
    assert partial.evaluation is None
    assert partial.checkpoint == snapshots[-1]
    assert [index for index, _ in partial.checkpoint.cases] == [2]
    assert timed_out == ["workflow-subtotal"]
    bad_price, deadline = partial.failures
    assert bad_price.reason is AsyncWorkflowFailureReason.RESULT_MISMATCH
    assert deadline.reason is AsyncWorkflowFailureReason.TOOL_TIMEOUT
    assert len(snapshots) == 1 + int(retain)
    expected = {
        "suite_sha256": inputs[2].fingerprint,
        "total_cases": 3,
        "completed_cases": 1,
        "complete": False,
        "failures": [
            {
                "index": 0,
                "case": inputs[2].cases[0].id,
                "call_id": "workflow-read_price",
                "reason": "result_mismatch",
            },
            {
                "index": 1,
                "case": inputs[2].cases[1].id,
                "call_id": "workflow-subtotal",
                "reason": "tool_timeout",
                "timeout_seconds": 0.05,
            },
        ],
    }
    if retain:
        [(index, progress)] = partial.checkpoint.partial_cases
        assert index == 1
        assert len(progress.attempts) == 1
        assert [result.call_id for result in progress.attempts[0].tool_results] == [
            "workflow-read_price",
            "workflow-read_fee",
        ]
        expected["partial_cases"] = [{"index": 1, "case": progress.id, "attempts": 1}]
    else:
        assert partial.checkpoint.partial_cases == ()
        assert "partial_cases" not in partial.checkpoint.to_dict()
    assert partial.summary() == expected

    invoked = []

    class WorkingExecutor:
        async def execute(self, tool, call):
            invoked.append((tool.name, json.loads(call.arguments)))
            return tool.execute(call)

    restored = AsyncWorkflowSuiteCheckpoint.from_dict(partial.checkpoint.to_dict())
    if retain:
        snapshots.clear()
        failed_again = asyncio.run(collect(resume=restored))
        assert failed_again.checkpoint == restored
        assert failed_again.failures == partial.failures
        assert snapshots == []
    completed = asyncio.run(
        collect_tool_workflow_async(
            *inputs, executor=WorkingExecutor(), resume=restored
        )
    )
    assert completed.failures == ()
    assert completed.checkpoint.complete
    assert completed.checkpoint.partial_cases == ()
    assert completed.evaluation == evaluate_tool_workflow(*inputs)
    assert [args["right"] for name, args in invoked if name == "multiply"] == [6, 2]
    assert len(invoked) == (6 if retain else 8)


def test_async_collection_propagates_unclassified_executor_errors(inputs):
    async def collect():
        sibling_started = asyncio.Event()
        waiting = asyncio.Event()
        cleaned = []

        class UnavailableExecutor:
            async def execute(self, tool, call):
                if tool.name != "unit_price":
                    return tool.execute(call)
                if json.loads(call.arguments)["key"] == "starter":
                    await sibling_started.wait()
                    raise OSError("executor disconnected")
                sibling_started.set()
                try:
                    await waiting.wait()
                    return tool.execute(call)
                finally:
                    cleaned.append(call.id)

        with pytest.raises(OSError, match="executor disconnected"):
            await asyncio.wait_for(
                collect_tool_workflow_async(
                    *inputs,
                    case_workers=2,
                    tool_concurrency=2,
                    executor=UnavailableExecutor(),
                ),
                timeout=2,
            )
        return cleaned

    assert asyncio.run(collect()) == ["workflow-read_price"]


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


def test_async_suite_recovers_nonprefix_cases_without_reusing_their_executor(
    inputs, tmp_path
):
    path = tmp_path / "async.checkpoint.json"
    committed_indices = []
    cleaned = []

    async def interrupt():
        never = asyncio.Event()

        class SlowFirst:
            async def execute(self, tool, call):
                if (
                    tool.name == "unit_price"
                    and json.loads(call.arguments)["key"] == "starter"
                ):
                    try:
                        await never.wait()
                    finally:
                        cleaned.append(call.id)
                await asyncio.sleep(0)
                return tool.execute(call)

        def save(checkpoint):
            write_document(path, checkpoint.to_dict())
            indices = [index for index, _ in checkpoint.cases]
            committed_indices.append(indices)
            if len(indices) == 2:
                raise OSError("stop after saving the later cases")

        return await asyncio.wait_for(
            evaluate_tool_workflow_async(
                *inputs,
                executor=SlowFirst(),
                case_workers=2,
                tool_concurrency=3,
                on_checkpoint=save,
            ),
            timeout=2,
        )

    with pytest.raises(OSError, match="stop after saving"):
        asyncio.run(interrupt())
    assert committed_indices == [[1], [1, 2]]
    assert cleaned == ["workflow-read_price"]
    saved = AsyncWorkflowSuiteCheckpoint.from_dict(decode(path.read_bytes()))
    assert not saved.complete
    invoked = []

    class Recover:
        async def execute(self, tool, call):
            invoked.append((tool.name, json.loads(call.arguments)))
            return tool.execute(call)

    resumed = asyncio.run(
        evaluate_tool_workflow_async(
            *inputs,
            executor=Recover(),
            resume=saved,
            on_checkpoint=lambda checkpoint: write_document(path, checkpoint.to_dict()),
        )
    )
    assert invoked == [
        ("unit_price", {"key": "starter"}),
        ("delivery_fee", {"key": "remote"}),
        ("multiply", {"left": 12, "right": 6}),
        ("add", {"left": 72, "right": 7}),
    ]
    final = AsyncWorkflowSuiteCheckpoint.from_dict(decode(path.read_bytes()))
    assert final.complete
    assert encode(resumed.to_dict()) == encode(
        evaluate_tool_workflow(*inputs).to_dict()
    )
    invoked.clear()
    again = asyncio.run(
        evaluate_tool_workflow_async(*inputs, executor=Recover(), resume=final)
    )
    assert again == resumed
    assert invoked == []


def test_async_checkpoint_validates_case_binding_before_any_new_execution(inputs):
    episode, workflow, suite = inputs
    evaluation = evaluate_tool_workflow(*inputs)
    checkpoint = AsyncWorkflowSuiteCheckpoint(
        episode.fingerprint,
        workflow.fingerprint,
        suite.fingerprint,
        len(suite.cases),
        ((2, evaluation.results[1].trace),),
    )

    class Unexpected:
        async def execute(self, _tool, _call):
            pytest.fail("an invalid checkpoint ran a new tool")

    with pytest.raises(ReplayMismatchError, match="trace binding differs"):
        asyncio.run(
            evaluate_tool_workflow_async(
                *inputs, executor=Unexpected(), resume=checkpoint
            )
        )
    wrong_suite = replace(checkpoint, suite_fingerprint="a" * 64)
    with pytest.raises(ReplayMismatchError, match="checkpoint inputs differ"):
        asyncio.run(
            evaluate_tool_workflow_async(
                *inputs, executor=Unexpected(), resume=wrong_suite
            )
        )


def test_async_checkpoint_verifies_all_partial_attempts_before_new_executor_calls(
    inputs,
):
    episode, workflow, suite = inputs
    case = suite.cases[1]
    bound = bind_tool_workflow(
        replace(episode, id=case.id), workflow, dict(case.inputs)
    )
    progress = next(iter_tool_workflow(bound))
    checkpoint = AsyncWorkflowSuiteCheckpoint(
        episode.fingerprint,
        workflow.fingerprint,
        suite.fingerprint,
        len(suite.cases),
        (),
        ((1, progress),),
    )
    original = checkpoint.to_dict()
    assert AsyncWorkflowSuiteCheckpoint.from_dict(original) == checkpoint

    changed = checkpoint.to_dict()
    changed["partial_cases"][0]["progress"]["attempts"][0]["tool_results"][0][
        "value"
    ] = 9
    wrong_result = AsyncWorkflowSuiteCheckpoint.from_dict(changed)

    class Unexpected:
        async def execute(self, _tool, _call):
            pytest.fail("new tool call happened before the partial-case replay")

    with pytest.raises(ReplayMismatchError, match="attempt 1 differs"):
        asyncio.run(
            evaluate_tool_workflow_async(
                *inputs, executor=Unexpected(), resume=wrong_result
            )
        )

    trace = evaluate_tool_workflow(*inputs).results[1].trace
    overlapping = {**original, "cases": [{"index": 1, "trace": trace.to_dict()}]}
    with pytest.raises(FormatError, match="indices must be disjoint"):
        AsyncWorkflowSuiteCheckpoint.from_dict(overlapping)
    duplicate = {**original, "partial_cases": original["partial_cases"] * 2}
    with pytest.raises(FormatError, match="partial case indices must be unique"):
        AsyncWorkflowSuiteCheckpoint.from_dict(duplicate)
    incomplete = checkpoint.to_dict()
    incomplete["partial_cases"][0]["progress"]["attempts"] = []
    with pytest.raises(FormatError, match="require nonempty incomplete attempts"):
        AsyncWorkflowSuiteCheckpoint.from_dict(incomplete)


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ((1, 1), "unique and ordered"),
        ((2, 1), "unique and ordered"),
        ((1, 3), "checkpoint case index"),
    ],
)
def test_async_checkpoint_rejects_noncanonical_case_indices(inputs, indices, message):
    episode, workflow, suite = inputs
    evaluation = evaluate_tool_workflow(*inputs)
    document = AsyncWorkflowSuiteCheckpoint(
        episode.fingerprint,
        workflow.fingerprint,
        suite.fingerprint,
        len(suite.cases),
        (),
    ).to_dict()
    document["cases"] = [
        {"index": index, "trace": row.trace.to_dict()}
        for index, row in zip(indices, evaluation.results[:2], strict=True)
    ]
    with pytest.raises(FormatError, match=message):
        AsyncWorkflowSuiteCheckpoint.from_dict(document)
