"""Evaluate ordered workflow cases with bounded asynchronous tool execution."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.values import FormatError, integer

from .async_episode import (
    AsyncToolExecutor,
    AsyncToolResultMismatchError,
    AsyncToolTimeoutError,
    _executor_limits,
    _gather_or_cancel,
)
from .episode import ToolEpisode
from .evaluation import _check_report_size
from .evaluation_data import MAX_CASES
from .protocol import MAX_CALLS_PER_REPLY, ToolCall
from .tools import ToolResult, ToolSpec
from .workflow import (
    BoundToolWorkflow,
    ToolWorkflowTrace,
    run_tool_workflow_async,
    verify_tool_workflow,
)
from .workflow_data import ToolWorkflow
from .workflow_progress import (
    ToolWorkflowProgress,
    _finish_workflow_state_async,
    _workflow_state,
    _WorkflowState,
)
from .workflow_progress import _snapshot as _workflow_snapshot
from .workflow_suite import (
    ToolWorkflowEvaluation,
    ToolWorkflowSuite,
    WorkflowCaseResult,
    _bind_cases,
    _case_result,
    _evaluation_size,
)
from .workflow_suite_checkpoint import AsyncWorkflowSuiteCheckpoint


class AsyncWorkflowFailureReason(StrEnum):
    """Executor failures that can be scoped to one case."""

    TOOL_TIMEOUT = "tool_timeout"
    RESULT_MISMATCH = "result_mismatch"


@dataclass(frozen=True, slots=True)
class AsyncWorkflowCaseFailure:
    """A timed out or mismatched tool dispatch in one case."""

    index: int
    case_id: str
    call_id: str
    reason: AsyncWorkflowFailureReason
    timeout_seconds: float | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "index": self.index,
            "case": self.case_id,
            "call_id": self.call_id,
            "reason": self.reason,
        }
        if self.timeout_seconds is not None:
            result["timeout_seconds"] = self.timeout_seconds
        return result


@dataclass(frozen=True, slots=True)
class AsyncWorkflowSuiteCollection:
    """Verified completed cases and executor diagnostics from one invocation."""

    checkpoint: AsyncWorkflowSuiteCheckpoint
    failures: tuple[AsyncWorkflowCaseFailure, ...]
    evaluation: ToolWorkflowEvaluation | None

    def summary(self) -> dict[str, object]:
        result: dict[str, object] = {
            "suite_sha256": self.checkpoint.suite_fingerprint,
            "total_cases": self.checkpoint.total_cases,
            "completed_cases": len(self.checkpoint.cases),
            "complete": self.checkpoint.complete,
            "failures": [case.to_dict() for case in self.failures],
        }
        if self.checkpoint.partial_cases:
            result["partial_cases"] = [
                {
                    "index": index,
                    "case": progress.id,
                    "attempts": len(progress.attempts),
                }
                for index, progress in self.checkpoint.partial_cases
            ]
        return result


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
) -> tuple[dict[int, WorkflowCaseResult], dict[int, _WorkflowState], int]:
    completed: dict[int, WorkflowCaseResult] = {}
    size = 0
    if resume is None:
        return completed, {}, size
    if replace(resume, cases=(), partial_cases=()) != header:
        raise ReplayMismatchError("asynchronous workflow checkpoint inputs differ")
    if resume.partial_cases:
        _check_report_size(resume.to_dict())
    for index, trace in resume.cases:
        verify_tool_workflow(prepared[index], trace)
        result = _case_result(suite.cases[index], trace)
        size = _evaluation_size(size, result)
        completed[index] = result
    partial = {
        index: _workflow_state(prepared[index], progress)
        for index, progress in resume.partial_cases
    }
    return completed, partial, size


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
    collected = await _collect_cases(
        episode,
        workflow,
        suite,
        case_workers=case_workers,
        executor=executor,
        tool_concurrency=tool_concurrency,
        tool_timeout=tool_timeout,
        resume=resume,
        on_checkpoint=on_checkpoint,
        collect_failures=False,
        keep_partial_cases=False,
    )
    assert collected.evaluation is not None
    return collected.evaluation


async def collect_tool_workflow_async(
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
    keep_partial_cases: bool = False,
) -> AsyncWorkflowSuiteCollection:
    """Keep verified cases when other cases time out or return mismatched tool results."""
    if not isinstance(keep_partial_cases, bool):
        raise FormatError("keep_partial_cases must be a boolean")
    return await _collect_cases(
        episode,
        workflow,
        suite,
        case_workers=case_workers,
        executor=executor,
        tool_concurrency=tool_concurrency,
        tool_timeout=tool_timeout,
        resume=resume,
        on_checkpoint=on_checkpoint,
        collect_failures=True,
        keep_partial_cases=keep_partial_cases,
    )


def _case_failure(
    index: int,
    case_id: str,
    error: AsyncToolTimeoutError | AsyncToolResultMismatchError,
) -> AsyncWorkflowCaseFailure:
    if isinstance(error, AsyncToolTimeoutError):
        return AsyncWorkflowCaseFailure(
            index,
            case_id,
            error.call_id,
            AsyncWorkflowFailureReason.TOOL_TIMEOUT,
            error.seconds,
        )
    return AsyncWorkflowCaseFailure(
        index, case_id, error.call_id, AsyncWorkflowFailureReason.RESULT_MISMATCH
    )


def _snapshot(
    header: AsyncWorkflowSuiteCheckpoint,
    completed: dict[int, WorkflowCaseResult],
    partial: dict[int, ToolWorkflowProgress],
) -> AsyncWorkflowSuiteCheckpoint:
    return replace(
        header,
        cases=tuple((index, completed[index].trace) for index in sorted(completed)),
        partial_cases=tuple(sorted(partial.items())),
    )


def _keep_attempt_prefix(
    index: int,
    state: _WorkflowState | None,
    header: AsyncWorkflowSuiteCheckpoint,
    completed: dict[int, WorkflowCaseResult],
    partial: dict[int, ToolWorkflowProgress],
    on_checkpoint: Callable[[AsyncWorkflowSuiteCheckpoint], None] | None,
) -> None:
    if state is None:
        return
    runner, controller, case_header = state
    if not runner.attempts:
        return
    progress = _workflow_snapshot(case_header, runner, controller)
    if progress == partial.get(index):
        return
    partial[index] = progress
    checkpoint = _snapshot(header, completed, partial)
    _check_report_size(checkpoint.to_dict())
    if on_checkpoint is not None:
        on_checkpoint(checkpoint)


async def _finish_case(
    bound: BoundToolWorkflow,
    state: _WorkflowState | None,
    executor: AsyncToolExecutor | None,
    parallelism: int,
    timeout: float | None,
) -> ToolWorkflowTrace:
    if state is not None:
        return await _finish_workflow_state_async(state, executor, parallelism, timeout)
    return await run_tool_workflow_async(
        bound, executor=executor, tool_parallelism=parallelism, tool_timeout=timeout
    )


async def _collect_cases(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    suite: ToolWorkflowSuite,
    *,
    case_workers: int,
    executor: AsyncToolExecutor | None,
    tool_concurrency: int,
    tool_timeout: float | None,
    resume: AsyncWorkflowSuiteCheckpoint | None,
    on_checkpoint: Callable[[AsyncWorkflowSuiteCheckpoint], None] | None,
    collect_failures: bool,
    keep_partial_cases: bool,
) -> AsyncWorkflowSuiteCollection:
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
    completed, states, size = _replay_cases(header, resume, suite, prepared)
    partial = dict(resume.partial_cases) if resume is not None else {}
    failures: dict[int, AsyncWorkflowCaseFailure] = {}
    jobs = iter(
        (index, case, bound)
        for index, (case, bound) in enumerate(zip(suite.cases, prepared, strict=True))
        if index not in completed
    )

    async def worker() -> None:
        nonlocal size
        for index, case, bound in jobs:
            state = states.pop(index, None)
            if state is None and keep_partial_cases:
                state = _workflow_state(bound, None)
            try:
                trace = await _finish_case(bound, state, limited, parallelism, timeout)
            except (AsyncToolTimeoutError, AsyncToolResultMismatchError) as error:
                if not collect_failures:
                    raise
                failures[index] = _case_failure(index, case.id, error)
                if keep_partial_cases:
                    _keep_attempt_prefix(
                        index, state, header, completed, partial, on_checkpoint
                    )
                continue
            observed = _case_result(case, trace)
            size = _evaluation_size(size, observed)
            completed[index] = observed
            partial.pop(index, None)
            if on_checkpoint is not None:
                checkpoint = _snapshot(header, completed, partial)
                _check_report_size(checkpoint.to_dict())
                on_checkpoint(checkpoint)

    pending = len(prepared) - len(completed)
    tasks = [asyncio.create_task(worker()) for _ in range(min(workers, pending))]
    await _gather_or_cancel(tasks)
    checkpoint = _snapshot(header, completed, partial)
    if collect_failures:
        _check_report_size(checkpoint.to_dict())
    report = None
    if checkpoint.complete:
        report = ToolWorkflowEvaluation(
            suite,
            episode,
            workflow,
            tuple(completed[index] for index in range(len(prepared))),
        )
        _check_report_size(report.to_dict())
    return AsyncWorkflowSuiteCollection(
        checkpoint, tuple(failures[index] for index in sorted(failures)), report
    )
