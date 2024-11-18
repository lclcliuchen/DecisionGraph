"""Store and verify local workflow attempts across process restarts."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ldp.experiment import ReplayMismatchError
from ldp.formats import fields
from ldp.values import FormatError, integer

from .episode import (
    MAX_MODEL_TURNS,
    ModelAttempt,
    StopReason,
    ToolTranscript,
    _replay_progress_prefix,
    _ToolEpisodeRunner,
)
from .protocol import bounded_text, digest
from .workflow import BoundToolWorkflow, ToolWorkflowTrace

_SCHEMA = "ldp.tool-workflow-progress.v2"


@dataclass(frozen=True, slots=True)
class ToolWorkflowProgress:
    id: str
    episode_fingerprint: str
    workflow_fingerprint: str
    binding_fingerprint: str
    attempts: tuple[ModelAttempt, ...]
    stop_reason: StopReason | None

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
        return cls(
            bounded_text(
                document["id"], "tool workflow episode ID", 128, nonempty=True
            ),
            digest(document["episode_sha256"], "tool workflow episode SHA-256"),
            digest(document["workflow_sha256"], "tool workflow SHA-256"),
            digest(document["binding_sha256"], "tool workflow binding SHA-256"),
            tuple(ModelAttempt.from_dict(attempt) for attempt in attempts),
            stop,
        )

    @property
    def complete(self) -> bool:
        return self.stop_reason is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "id": self.id,
            "episode_sha256": self.episode_fingerprint,
            "workflow_sha256": self.workflow_fingerprint,
            "binding_sha256": self.binding_fingerprint,
            "attempts": [item.to_dict() for item in self.attempts],
            "stop_reason": self.stop_reason,
        }

    def summary(self) -> dict[str, object]:
        return {
            "id": self.id,
            "workflow_sha256": self.workflow_fingerprint,
            "binding_sha256": self.binding_fingerprint,
            "attempts": len(self.attempts),
            "complete": self.complete,
            "stop_reason": self.stop_reason,
        }

    def trace(self) -> ToolWorkflowTrace:
        if self.stop_reason is None:
            raise FormatError("tool workflow checkpoint is incomplete")
        return ToolWorkflowTrace(
            self.workflow_fingerprint,
            self.binding_fingerprint,
            ToolTranscript(
                self.id, self.episode_fingerprint, self.stop_reason, self.attempts
            ),
        )


def iter_tool_workflow(
    bound: BoundToolWorkflow,
    *,
    resume: ToolWorkflowProgress | None = None,
    max_new_attempts: int = MAX_MODEL_TURNS,
) -> Iterator[ToolWorkflowProgress]:
    """Replay a bound prefix and yield a checkpoint after each new attempt."""
    limit = integer(max_new_attempts, "new workflow attempts", 0, MAX_MODEL_TURNS)
    runner = _ToolEpisodeRunner(bound.episode, None)
    transport = bound.transport()
    episode_fingerprint = bound.episode.fingerprint
    workflow_fingerprint = bound.workflow.fingerprint
    binding_fingerprint = bound.fingerprint

    def snapshot() -> ToolWorkflowProgress:
        return ToolWorkflowProgress(
            bound.episode.id,
            episode_fingerprint,
            workflow_fingerprint,
            binding_fingerprint,
            tuple(runner.attempts),
            runner.stop,
        )

    if resume is not None:
        if (
            resume.id != bound.episode.id
            or resume.episode_fingerprint != episode_fingerprint
            or resume.workflow_fingerprint != workflow_fingerprint
            or resume.binding_fingerprint != binding_fingerprint
        ):
            raise ReplayMismatchError("tool workflow checkpoint binding differs")
        _replay_progress_prefix(
            runner,
            lambda: runner.advance(transport),
            resume.attempts,
            resume.stop_reason,
            "tool workflow",
        )
    if limit == 0 or runner.stop is not None:
        yield snapshot()
        return
    for _ in range(limit):
        runner.advance(transport)
        yield snapshot()
        if runner.stop is not None:
            break


def verify_tool_workflow_progress(
    bound: BoundToolWorkflow, progress: ToolWorkflowProgress
) -> None:
    """Verify a checkpoint's binding and every saved attempt without extending it."""
    next(iter_tool_workflow(bound, resume=progress, max_new_attempts=0))
