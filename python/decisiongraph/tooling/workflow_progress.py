"""Store and verify local workflow attempts across process restarts."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterator, Mapping
from dataclasses import dataclass, replace

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode, fields
from decisiongraph.values import FormatError, Value, integer

from .async_episode import (
    AsyncToolExecutor,
    _advance_tool_episode_async,
    _executor_limits,
    _finish_tool_episode_async,
)
from .episode import (
    MAX_MODEL_TURNS,
    ModelAttempt,
    StopReason,
    ToolTranscript,
    _replay_progress_prefix,
    _ToolEpisodeRunner,
)
from .protocol import bounded_text, digest
from .workflow import (
    BoundToolWorkflow,
    ToolWorkflowTrace,
    _AsyncWorkflowTransport,
    _WorkflowTransport,
)
from .workflow_data import _output_values

_SCHEMA = "decisiongraph.tool-workflow-progress.v2"


@dataclass(frozen=True, slots=True)
class ToolWorkflowProgress:
    id: str
    episode_fingerprint: str
    workflow_fingerprint: str
    binding_fingerprint: str
    attempts: tuple[ModelAttempt, ...]
    stop_reason: StopReason | None
    outputs: Mapping[str, Value] | None = None

    @classmethod
    def from_dict(cls, raw: object) -> ToolWorkflowProgress:
        document = fields(
            raw,
            "tool workflow checkpoint",
            required={
                "schema",
                "id",
                "episode_sha256",
                "workflow_sha256",
                "binding_sha256",
                "attempts",
                "stop_reason",
            },
            optional={"outputs"},
        )
        if document["schema"] != _SCHEMA:
            raise FormatError(f"tool workflow checkpoint schema must be {_SCHEMA!r}")
        attempts = document["attempts"]
        if not isinstance(attempts, list) or len(attempts) > MAX_MODEL_TURNS:
            raise FormatError("tool workflow checkpoint exceeds its attempt limit")
        raw_stop = document["stop_reason"]
        try:
            stop = StopReason(raw_stop) if raw_stop is not None else None
        except ValueError as error:
            raise FormatError("unknown tool workflow stopping reason") from error
        outputs = None
        if "outputs" in document:
            if stop is not StopReason.COMPLETED:
                raise FormatError(
                    "workflow checkpoint outputs require a completed episode"
                )
            outputs = _output_values(document["outputs"], "workflow outputs")
        return cls(
            bounded_text(
                document["id"], "tool workflow episode ID", 128, nonempty=True
            ),
            digest(document["episode_sha256"], "tool workflow episode SHA-256"),
            digest(document["workflow_sha256"], "tool workflow SHA-256"),
            digest(document["binding_sha256"], "tool workflow binding SHA-256"),
            tuple(ModelAttempt.from_dict(attempt) for attempt in attempts),
            stop,
            outputs,
        )

    @property
    def complete(self) -> bool:
        return self.stop_reason is not None

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "schema": _SCHEMA,
            "id": self.id,
            "episode_sha256": self.episode_fingerprint,
            "workflow_sha256": self.workflow_fingerprint,
            "binding_sha256": self.binding_fingerprint,
            "attempts": [item.to_dict() for item in self.attempts],
            "stop_reason": self.stop_reason,
        }
        if self.outputs is not None:
            document["outputs"] = dict(self.outputs)
        return document

    def summary(self) -> dict[str, object]:
        summary: dict[str, object] = {
            "id": self.id,
            "workflow_sha256": self.workflow_fingerprint,
            "binding_sha256": self.binding_fingerprint,
            "attempts": len(self.attempts),
            "complete": self.complete,
            "stop_reason": self.stop_reason,
        }
        if self.outputs is not None:
            summary["outputs"] = dict(self.outputs)
        return summary

    def trace(self) -> ToolWorkflowTrace:
        if self.stop_reason is None:
            raise FormatError("tool workflow checkpoint is incomplete")
        return ToolWorkflowTrace(
            self.workflow_fingerprint,
            self.binding_fingerprint,
            ToolTranscript(
                self.id, self.episode_fingerprint, self.stop_reason, self.attempts
            ),
            self.outputs,
        )


_WorkflowState = tuple[_ToolEpisodeRunner, _WorkflowTransport, ToolWorkflowProgress]


def _workflow_state(
    bound: BoundToolWorkflow,
    resume: ToolWorkflowProgress | None,
) -> _WorkflowState:
    runner = _ToolEpisodeRunner(bound.episode, None)
    transport = bound.transport()
    header = ToolWorkflowProgress(
        bound.episode.id,
        bound.episode.fingerprint,
        bound.workflow.fingerprint,
        bound.fingerprint,
        (),
        None,
    )
    if resume is not None:
        if replace(resume, attempts=(), stop_reason=None, outputs=None) != header:
            raise ReplayMismatchError("tool workflow checkpoint binding differs")
        _replay_progress_prefix(
            runner,
            lambda: runner.advance(transport),
            resume.attempts,
            resume.stop_reason,
            "tool workflow",
        )
        if encode(dict(resume.outputs or {})) != encode(dict(transport.outputs or {})):
            raise ReplayMismatchError("tool workflow checkpoint outputs differ")
    return runner, transport, header


async def _finish_workflow_state_async(
    state: _WorkflowState,
    executor: AsyncToolExecutor | None,
    parallelism: int,
    timeout: float | None,
) -> ToolWorkflowTrace:
    runner, controller, header = state
    transcript = await _finish_tool_episode_async(
        runner, _AsyncWorkflowTransport(controller), executor, parallelism, timeout
    )
    return ToolWorkflowTrace(
        header.workflow_fingerprint,
        header.binding_fingerprint,
        transcript,
        controller.outputs,
    )


def _snapshot(
    header: ToolWorkflowProgress,
    runner: _ToolEpisodeRunner,
    transport: _WorkflowTransport,
) -> ToolWorkflowProgress:
    return replace(
        header,
        attempts=tuple(runner.attempts),
        stop_reason=runner.stop,
        outputs=transport.outputs,
    )


def iter_tool_workflow(
    bound: BoundToolWorkflow,
    *,
    resume: ToolWorkflowProgress | None = None,
    max_new_attempts: int = MAX_MODEL_TURNS,
) -> Iterator[ToolWorkflowProgress]:
    """Replay a bound prefix and yield a checkpoint after each new attempt."""
    limit = integer(max_new_attempts, "new workflow attempts", 0, MAX_MODEL_TURNS)
    runner, transport, header = _workflow_state(bound, resume)
    if limit == 0 or runner.stop is not None:
        yield _snapshot(header, runner, transport)
        return
    for _ in range(limit):
        runner.advance(transport)
        yield _snapshot(header, runner, transport)
        if runner.stop is not None:
            break


async def iter_tool_workflow_async(
    bound: BoundToolWorkflow,
    *,
    resume: ToolWorkflowProgress | None = None,
    max_new_attempts: int = MAX_MODEL_TURNS,
    executor: AsyncToolExecutor | None = None,
    tool_parallelism: int = 1,
    tool_timeout: float | None = None,
) -> AsyncGenerator[ToolWorkflowProgress, None]:
    """Verify prior local results, await new attempts, and yield complete snapshots."""
    limit = integer(max_new_attempts, "new workflow attempts", 0, MAX_MODEL_TURNS)
    parallelism, timeout = _executor_limits(executor, tool_parallelism, tool_timeout)
    runner, transport, header = _workflow_state(bound, resume)
    if limit == 0 or runner.stop is not None:
        yield _snapshot(header, runner, transport)
        return
    asynchronous = _AsyncWorkflowTransport(transport)
    for _ in range(limit):
        await _advance_tool_episode_async(
            runner, asynchronous, executor, parallelism, timeout
        )
        yield _snapshot(header, runner, transport)
        if runner.stop is not None:
            break


def verify_tool_workflow_progress(
    bound: BoundToolWorkflow, progress: ToolWorkflowProgress
) -> None:
    """Verify a checkpoint's binding and every saved attempt without extending it."""
    next(iter_tool_workflow(bound, resume=progress, max_new_attempts=0))
