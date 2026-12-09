"""Bound a workflow's resource use before any tool dispatch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from operator import attrgetter

from decisiongraph.decision import EvaluationError
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import encode, fields
from decisiongraph.values import FormatError, Value

from .evaluation import _check_report_size
from .workflow import BoundToolWorkflow, _evaluate_condition
from .workflow_data import _Answer, _Binding, _BranchStep, _Reference, _Step

_SCHEMA = "decisiongraph.tool-workflow-plan.v2"


class WorkflowPathEnd(StrEnum):
    """Why a possible controller path ended under the episode caps."""

    ANSWER = "answer"
    MODEL_TURNS = "model_turn_budget"
    TOOL_CALLS = "tool_call_budget"
    CONDITION_ERROR = "condition_error"


@dataclass(frozen=True, slots=True)
class WorkflowResourcePath:
    """A maximizing controller path under abstract tool observations."""

    steps: tuple[str, ...]
    model_replies: int
    tool_calls: int
    end: WorkflowPathEnd

    def to_dict(self) -> dict[str, object]:
        return {
            "steps": list(self.steps),
            "model_replies": self.model_replies,
            "tool_calls": self.tool_calls,
            "end": self.end,
        }


@dataclass(frozen=True, slots=True)
class ToolWorkflowPlan:
    """A receipt for separate model-attempt and dispatched-tool upper bounds."""

    binding_fingerprint: str
    model_turns: int
    model_retries: int
    most_replies: WorkflowResourcePath
    most_calls: WorkflowResourcePath

    @property
    def tool_calls(self) -> int:
        return self.most_calls.tool_calls

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "binding_sha256": self.binding_fingerprint,
            "model_turns": self.model_turns,
            "model_retries": self.model_retries,
            "tool_calls": self.tool_calls,
            "most_replies": self.most_replies.to_dict(),
            "most_calls": self.most_calls.to_dict(),
        }


def _targets(step: _Step, inputs: Mapping[str, Value]) -> tuple[str, ...]:
    if isinstance(step, _BranchStep) and all(
        not isinstance(value, _Reference) or value.source == "input"
        for value in step.bindings()
    ):

        def resolve(value: _Binding) -> Value:
            return inputs[value.name] if isinstance(value, _Reference) else value

        try:
            condition = _evaluate_condition(step, resolve)
        except EvaluationError:
            return () if step.on_error is None else (step.on_error,)
        else:
            return (step.when_true if condition else step.when_false,)
    return tuple(sorted({target for target, _success in step.successors()}))


def _path_end(
    steps: tuple[str, ...], model_replies: int, end: WorkflowPathEnd
) -> tuple[WorkflowResourcePath, WorkflowResourcePath]:
    path = WorkflowResourcePath(steps, model_replies, 0, end)
    return path, path


def _extend_paths(
    step_id: str,
    replies: int,
    calls: int,
    suffixes: Sequence[tuple[WorkflowResourcePath, WorkflowResourcePath]],
) -> tuple[WorkflowResourcePath, WorkflowResourcePath]:
    by_replies = max((paths[0] for paths in suffixes), key=attrgetter("model_replies"))
    by_calls = max((paths[1] for paths in suffixes), key=attrgetter("tool_calls"))

    def prepend(path: WorkflowResourcePath) -> WorkflowResourcePath:
        return WorkflowResourcePath(
            (step_id, *path.steps),
            replies + path.model_replies,
            calls + path.tool_calls,
            path.end,
        )

    return prepend(by_replies), prepend(by_calls)


def _resource_paths(
    bound: BoundToolWorkflow,
) -> tuple[WorkflowResourcePath, WorkflowResourcePath]:
    steps = bound.workflow.steps
    limits = bound.episode.limits

    @cache
    def targets(step_id: str) -> tuple[str, ...]:
        return _targets(steps[step_id], bound.inputs)

    @cache
    def visit(
        step_id: str, turns: int, calls: int
    ) -> tuple[WorkflowResourcePath, WorkflowResourcePath]:
        if turns == 0:
            return _path_end((), 0, WorkflowPathEnd.MODEL_TURNS)
        step = steps[step_id]
        if isinstance(step, _Answer):
            return _path_end((step_id,), 1, WorkflowPathEnd.ANSWER)
        if isinstance(step, _BranchStep):
            if not (destinations := targets(step_id)):
                return _path_end((step_id,), 0, WorkflowPathEnd.CONDITION_ERROR)
            return _extend_paths(
                step_id, 0, 0, [visit(target, turns, calls) for target in destinations]
            )
        required = len(step.calls)
        if required > calls:
            return _path_end((step_id,), 1, WorkflowPathEnd.TOOL_CALLS)
        return _extend_paths(
            step_id,
            1,
            required,
            [visit(target, turns - 1, calls - required) for target in targets(step_id)],
        )

    paths = visit(bound.workflow.start, limits.model_turns, limits.tool_calls)
    visit.cache_clear()
    return paths


def plan_tool_workflow(bound: BoundToolWorkflow) -> ToolWorkflowPlan:
    """Plan resource bounds without dispatching tools, using the typed bound inputs."""
    by_replies, by_calls = _resource_paths(bound)
    limits = bound.episode.limits
    retries = (
        min(limits.model_retries, limits.model_turns - by_replies.model_replies)
        if by_replies.model_replies
        else 0
    )
    return ToolWorkflowPlan(
        bound.fingerprint,
        by_replies.model_replies + retries,
        retries,
        by_replies,
        by_calls,
    )


def verify_tool_workflow_plan(
    bound: BoundToolWorkflow, raw: object
) -> ToolWorkflowPlan:
    """Recompute a saved plan against the exact workflow, episode and inputs."""
    document = fields(
        raw,
        "tool workflow plan",
        required={
            "schema",
            "binding_sha256",
            "model_turns",
            "model_retries",
            "tool_calls",
            "most_replies",
            "most_calls",
        },
    )
    if document["schema"] != _SCHEMA:
        raise FormatError(f"tool workflow plan schema must be {_SCHEMA!r}")
    if document["binding_sha256"] != bound.fingerprint:
        raise ReplayMismatchError("tool workflow plan binding differs")
    _check_report_size(document)
    plan = plan_tool_workflow(bound)
    if encode(document) != encode(plan.to_dict()):
        raise ReplayMismatchError("tool workflow plan differs from recomputed bounds")
    return plan
