"""Evaluate ordered workflow cases with bounded asynchronous tool execution."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace

from ldp.experiment import ReplayMismatchError
from ldp.values import integer

from .async_episode import AsyncToolExecutor, _executor_limits, _gather_or_cancel
from .episode import ToolEpisode
from .evaluation import _check_report_size
from .evaluation_data import MAX_CASES
from .protocol import MAX_CALLS_PER_REPLY, ToolCall
from .tools import ToolResult, ToolSpec
from .workflow import BoundToolWorkflow, run_tool_workflow_async, verify_tool_workflow
from .workflow_data import ToolWorkflow
from .workflow_suite import (
    ToolWorkflowEvaluation,
    ToolWorkflowSuite,
    WorkflowCaseResult,
    _bind_cases,
    _case_result,
    _evaluation_size,
)
from .workflow_suite_checkpoint import AsyncWorkflowSuiteCheckpoint


class _BoundedToolExecutor:
    def __init__(self, executor: AsyncToolExecutor, concurrency: int):
        self._executor = executor
        self._capacity = asyncio.Semaphore(concurrency)

    async def execute(self, tool: ToolSpec, call: ToolCall, /) -> ToolResult:
        async with self._capacity:
            return await self._executor.execute(tool, call)


def _replay_cases(
    header: AsyncWorkflowSuiteCheckpoint,
    resume: AsyncWorkflowSuiteCheckpoint | None,
    suite: ToolWorkflowSuite,
    prepared: tuple[BoundToolWorkflow, ...],
) -> tuple[dict[int, WorkflowCaseResult], int]:
    completed: dict[int, WorkflowCaseResult] = {}
    size = 0
    if resume is None:
        return completed, size
    if replace(resume, cases=()) != header:
        raise ReplayMismatchError("asynchronous workflow checkpoint inputs differ")
    for index, trace in resume.cases:
        verify_tool_workflow(prepared[index], trace)
        result = _case_result(suite.cases[index], trace)
        size = _evaluation_size(size, result)
        completed[index] = result
    return completed, size


async def evaluate_tool_workflow_async(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    *,
    case_workers: int = 1,
    executor: AsyncToolExecutor | None = None,
    tool_concurrency: int = 1,
    tool_timeout: float | None = None,
    resume: AsyncWorkflowSuiteCheckpoint | None = None,
    on_checkpoint: Callable[[AsyncWorkflowSuiteCheckpoint], None] | None = None,
) -> ToolWorkflowEvaluation:
    """Await a bounded cohort and retain the same ordered report as synchronous execution."""
    workers = integer(case_workers, "workflow case workers", 1, MAX_CASES)
    concurrency = integer(
        tool_concurrency,
        "workflow tool concurrency",
        1,
        MAX_CASES * MAX_CALLS_PER_REPLY,
    )
    parallelism, timeout = _executor_limits(
        executor, min(concurrency, MAX_CALLS_PER_REPLY), tool_timeout
    )
    prepared = _bind_cases(episode, workflow, suite)
    limited = (
        _BoundedToolExecutor(executor, concurrency) if executor is not None else None
    )
    header = AsyncWorkflowSuiteCheckpoint(
        episode.fingerprint, workflow.fingerprint, suite.fingerprint, len(prepared), ()
    )
    completed, size = _replay_cases(header, resume, suite, prepared)
    jobs = iter(
        (index, case, bound)
        for index, (case, bound) in enumerate(zip(suite.cases, prepared, strict=True))
        if index not in completed
    )

    async def worker() -> None:
        nonlocal size
        for index, case, bound in jobs:
            trace = await run_tool_workflow_async(
                bound,
                executor=limited,
                tool_parallelism=parallelism,
                tool_timeout=timeout,
            )
            observed = _case_result(case, trace)
            size = _evaluation_size(size, observed)
            completed[index] = observed
            if on_checkpoint is not None:
                checkpoint = replace(
                    header,
                    cases=tuple(
                        (key, completed[key].trace) for key in sorted(completed)
                    ),
                )
                _check_report_size(checkpoint.to_dict())
                on_checkpoint(checkpoint)

    pending = len(prepared) - len(completed)
    tasks = [asyncio.create_task(worker()) for _ in range(min(workers, pending))]
    await _gather_or_cancel(tasks)
    report = ToolWorkflowEvaluation(
        suite,
        episode,
        workflow,
        tuple(completed[index] for index in range(len(prepared))),
    )
    _check_report_size(report.to_dict())
    return report
