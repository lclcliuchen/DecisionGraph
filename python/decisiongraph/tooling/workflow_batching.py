"""Propose workflow programs with adjacent independent tool calls grouped."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from itertools import islice

from decisiongraph.values import integer

from .evaluation_data import MAX_CANDIDATES
from .protocol import MAX_CALLS_PER_REPLY
from .workflow_data import (
    ToolWorkflow,
    _Answer,
    _BranchStep,
    _Call,
    _CallGroup,
    _CallStep,
    _Invoke,
    _Reference,
    _Step,
)

_DEFAULT_GROUP_SIZE = 2


@dataclass(frozen=True, slots=True)
class WorkflowBatchProposal:
    call_ids: tuple[str, ...]
    group_id: str
    workflow: ToolWorkflow

    def to_dict(self) -> dict[str, object]:
        return {
            "calls": list(self.call_ids),
            "group_id": self.group_id,
            "workflow": self.workflow.to_dict(),
        }


def _redirect(step: _Step, earlier: str, grouped: str) -> _Step:
    if isinstance(step, _Answer):
        return step
    if isinstance(step, _BranchStep):
        return replace(
            step,
            when_true=grouped if step.when_true == earlier else step.when_true,
            when_false=grouped if step.when_false == earlier else step.when_false,
            on_error=grouped if step.on_error == earlier else step.on_error,
        )
    target = grouped if step.next == earlier else step.next
    failure = grouped if step.on_error == earlier else step.on_error
    if isinstance(step, _Invoke):
        branches = tuple(
            replace(rule, next=grouped) if rule.next == earlier else rule
            for rule in step.branches
        )
        return replace(step, next=target, on_error=failure, branches=branches)
    return replace(step, next=target, on_error=failure)


def _proposal(
    workflow: ToolWorkflow, calls: tuple[_Invoke, ...], group_id: str
) -> WorkflowBatchProposal:
    first = calls[0]
    group = _CallGroup(
        group_id,
        tuple(_Call(call.id, call.tool, call.arguments) for call in calls),
        calls[-1].next,
        first.on_error,
    )
    removed = {call.id for call in calls[1:]}
    program = workflow.to_dict()
    if workflow.start == first.id:
        program["start"] = group_id
    program["steps"] = [
        (
            group if step.id == first.id else _redirect(step, first.id, group_id)
        ).to_dict()
        for step in workflow.steps.values()
        if step.id not in removed
    ]
    return WorkflowBatchProposal(
        tuple(call.id for call in calls), group_id, ToolWorkflow.from_dict(program)
    )


def _next_independent_call(
    tail: _Invoke,
    prior_calls: set[str],
    steps: Mapping[str, _Step],
    incoming: Mapping[str, list[tuple[str, bool]]],
) -> _Invoke | None:
    successor = steps[tail.next]
    if (
        not isinstance(successor, _Invoke)
        or successor.branches
        or incoming[successor.id] != [(tail.id, True)]
        or tail.on_error != successor.on_error
    ):
        return None
    if any(
        isinstance(binding, _Reference)
        and binding.source == "result"
        and binding.name in prior_calls
        for binding in successor.arguments.values()
    ):
        return None
    return successor


def _candidate_groups(
    steps: Mapping[str, _Step], group_size: int
) -> Iterator[tuple[_Invoke, ...]]:
    incoming: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for step in steps.values():
        for target, success in step.successors():
            incoming[target].append((step.id, success))
    for first in steps.values():
        if not isinstance(first, _Invoke) or first.branches:
            continue
        group = [first]
        prior_calls = {first.id}
        while len(group) < group_size:
            successor = _next_independent_call(group[-1], prior_calls, steps, incoming)
            if successor is None:
                break
            group.append(successor)
            prior_calls.add(successor.id)
        for length in range(len(group), _DEFAULT_GROUP_SIZE - 1, -1):
            yield tuple(group[:length])


def propose_tool_workflow_batches(
    workflow: ToolWorkflow,
    *,
    max_candidates: int = MAX_CANDIDATES,
    max_group_size: int = _DEFAULT_GROUP_SIZE,
) -> tuple[WorkflowBatchProposal, ...]:
    """Find independent neighbors for measurement without executing a workflow."""
    count = integer(max_candidates, "workflow batch candidates", 1, MAX_CANDIDATES)
    group_size = integer(
        max_group_size,
        "workflow batch group size",
        _DEFAULT_GROUP_SIZE,
        MAX_CALLS_PER_REPLY,
    )
    identities = set(workflow.steps)
    identities.update(
        call.id
        for step in workflow.steps.values()
        if isinstance(step, _CallStep)
        for call in step.calls
    )
    group_id = next(
        name
        for index in range(len(identities) + 1)
        if (name := f"batch_{index + 1}") not in identities
    )
    return tuple(
        _proposal(workflow, calls, group_id)
        for calls in islice(_candidate_groups(workflow.steps, group_size), count)
    )
