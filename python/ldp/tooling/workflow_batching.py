"""Propose workflow programs with adjacent independent tool calls grouped."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from itertools import islice

from ldp.values import integer

from .evaluation_data import MAX_CANDIDATES
from .workflow_data import (
    ToolWorkflow,
    _Answer,
    _Call,
    _CallGroup,
    _Invoke,
    _Reference,
    _Step,
)


@dataclass(frozen=True, slots=True)
class WorkflowBatchProposal:
    call_ids: tuple[str, str]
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
    workflow: ToolWorkflow, first: _Invoke, second: _Invoke, group_id: str
) -> WorkflowBatchProposal:
    group = _CallGroup(
        group_id,
        (
            _Call(first.id, first.tool, first.arguments),
            _Call(second.id, second.tool, second.arguments),
        ),
        second.next,
        first.on_error,
    )
    program = workflow.to_dict()
    if workflow.start == first.id:
        program["start"] = group_id
    program["steps"] = [
        (
            group if step.id == first.id else _redirect(step, first.id, group_id)
        ).to_dict()
        for step in workflow.steps.values()
        if step.id != second.id
    ]
    return WorkflowBatchProposal(
        (first.id, second.id), group_id, ToolWorkflow.from_dict(program)
    )


def _candidate_pairs(
    steps: Mapping[str, _Step],
) -> Iterator[tuple[_Invoke, _Invoke]]:
    incoming: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for step in steps.values():
        for target, success in step.successors():
            incoming[target].append((step.id, success))
    for first in steps.values():
        if not isinstance(first, _Invoke) or first.branches:
            continue
        second = steps[first.next]
        if (
            not isinstance(second, _Invoke)
            or second.branches
            or incoming[second.id] != [(first.id, True)]
            or first.on_error != second.on_error
        ):
            continue
        reads_first = any(
            isinstance(binding, _Reference)
            and binding.source == "result"
            and binding.name == first.id
            for binding in second.arguments.values()
        )
        if not reads_first:
            yield first, second


def propose_tool_workflow_batches(
    workflow: ToolWorkflow, *, max_candidates: int = MAX_CANDIDATES
) -> tuple[WorkflowBatchProposal, ...]:
    """Find independent neighbors for measurement without executing a workflow."""
    count = integer(max_candidates, "workflow batch candidates", 1, MAX_CANDIDATES)
    identities = set(workflow.steps)
    identities.update(
        call.id
        for step in workflow.steps.values()
        if not isinstance(step, _Answer)
        for call in step.calls
    )
    group_id = next(
        name
        for index in range(len(identities) + 1)
        if (name := f"batch_{index + 1}") not in identities
    )
    return tuple(
        _proposal(workflow, first, second, group_id)
        for first, second in islice(_candidate_pairs(workflow.steps), count)
    )
