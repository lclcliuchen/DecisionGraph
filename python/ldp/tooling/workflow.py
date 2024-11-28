"""Execute a local tool workflow from its actual typed tool results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ldp.experiment import ReplayMismatchError
from ldp.formats import decode, document_hash, encode, fields
from ldp.values import FormatError, Kind, Value, kind_of, scalar_fields

from .episode import ToolEpisode, ToolTranscript, run_tool_episode
from .protocol import (
    MAX_ARGUMENT_BYTES,
    MAX_MESSAGE_BYTES,
    ModelRequest,
    ToolCall,
    bounded_text,
    digest,
)
from .tools import Operation, ToolResult, ToolSpec
from .workflow_data import ToolWorkflow, _Answer, _Binding, _Invoke, _Reference

_TRACE_SCHEMA = "ldp.tool-workflow-trace.v2"
_PARAMETER_TYPES = {
    "boolean": Kind.BOOLEAN,
    "number": Kind.NUMBER,
    "string": Kind.LABEL,
}


def _result_kinds(tool: ToolSpec) -> frozenset[Kind]:
    if tool.graph is not None:
        return frozenset({tool.graph.graph.output_kinds[tool.graph.output]})
    if tool.operation is Operation.LOOKUP:
        return frozenset(map(kind_of, tool.entries.values()))
    return frozenset({Kind.NUMBER})


def _validate_call(
    step: _Invoke,
    tool: ToolSpec,
    inputs: Mapping[str, Kind],
    results: Mapping[str, frozenset[Kind]],
) -> None:
    definition = tool.model_definition()["function"]
    assert isinstance(definition, dict)
    parameters = definition["parameters"]["properties"]
    if step.arguments.keys() != parameters.keys():
        raise FormatError(
            f"workflow step {step.id!r} arguments must match tool {tool.name!r}"
        )
    for name, value in step.arguments.items():
        expected = _PARAMETER_TYPES[parameters[name]["type"]]
        if isinstance(value, _Reference) and value.source == "result":
            allowed = results[value.name]
        elif isinstance(value, _Reference):
            allowed = frozenset({inputs[value.name]})
        else:
            allowed = frozenset({kind_of(value)})
        if expected not in allowed:
            raise FormatError(
                f"workflow argument {step.id!r}.{name} requires {expected}"
            )
    for branch in step.branches:
        kind = kind_of(branch.value)
        if kind not in results[step.id]:
            raise FormatError(
                f"workflow branch at {step.id!r} cannot match {kind} results"
            )


@dataclass(frozen=True, slots=True)
class BoundToolWorkflow:
    episode: ToolEpisode
    workflow: ToolWorkflow
    inputs: Mapping[str, Value]

    @property
    def fingerprint(self) -> str:
        return document_hash({
            "episode_sha256": self.episode.fingerprint,
            "workflow_sha256": self.workflow.fingerprint,
            "inputs": dict(self.inputs),
        })

    def transport(self) -> _WorkflowTransport:
        return _WorkflowTransport(self)


def bind_tool_workflow(
    episode: ToolEpisode, workflow: ToolWorkflow, inputs: object
) -> BoundToolWorkflow:
    """Validate typed inputs and bind each configured call to a declared tool."""
    values = scalar_fields(
        fields(inputs, "workflow inputs", required=set(workflow.inputs)),
        "workflow inputs",
    )
    for name, kind in workflow.inputs.items():
        if kind_of(values[name]) is not kind:
            raise FormatError(f"workflow input {name!r} requires {kind}")
    registry = {tool.name: tool for tool in episode.tools}
    calls: list[tuple[_Invoke, ToolSpec]] = []
    for step in workflow.steps.values():
        if isinstance(step, _Invoke):
            tool = registry.get(step.tool)
            if tool is None:
                raise FormatError(
                    f"workflow step {step.id!r} refers to undeclared tool {step.tool!r}"
                )
            calls.append((step, tool))
    results = {step.id: _result_kinds(tool) for step, tool in calls}
    for step, tool in calls:
        _validate_call(step, tool, workflow.inputs, results)
    return BoundToolWorkflow(episode, workflow, values)


def _observed_result(request: ModelRequest, call_id: str) -> ToolResult:
    messages = request.to_dict().get("messages")
    if not isinstance(messages, list) or not messages:
        raise ReplayMismatchError("workflow request has no tool observation")
    message = fields(
        messages[-1],
        "workflow observation",
        required={"role", "tool_call_id", "content"},
    )
    if message["role"] != "tool" or message["tool_call_id"] != call_id:
        raise ReplayMismatchError(
            f"workflow observation does not bind call {call_id!r}"
        )
    content = bounded_text(
        message["content"],
        "workflow observation content",
        MAX_MESSAGE_BYTES,
        nonempty=True,
    )
    payload = fields(
        decode(content.encode("utf-8")),
        "workflow tool result",
        required={"ok"},
        optional={"value", "error"},
    )
    return ToolResult.from_dict({"call_id": call_id, **payload})


class _WorkflowTransport:
    def __init__(self, bound: BoundToolWorkflow):
        self._bound = bound
        self._current = bound.workflow.start
        self._waiting: _Invoke | None = None
        self._finished = False
        self._values: dict[str, Value] = {}

    def _resolve(self, value: _Binding) -> Value:
        if isinstance(value, _Reference):
            values = self._bound.inputs if value.source == "input" else self._values
            return values[value.name]
        return value

    def _transition(self, request: ModelRequest, step: _Invoke) -> None:
        result = _observed_result(request, f"workflow-{step.id}")
        if result.error is not None:
            self._current = step.on_error
        else:
            value = result.value
            assert value is not None
            self._values[step.id] = value
            self._current = next(
                (
                    branch.next
                    for branch in step.branches
                    if kind_of(branch.value) is kind_of(value) and branch.value == value
                ),
                step.next,
            )
        self._waiting = None

    def complete(self, request: ModelRequest) -> object:
        if self._finished:
            raise ReplayMismatchError(
                "workflow received a request after its final answer"
            )
        if self._waiting is not None:
            self._transition(request, self._waiting)
        step = self._bound.workflow.steps[self._current]
        if isinstance(step, _Answer):
            values = (self._resolve(part) for part in step.parts)
            text = "".join(
                value if isinstance(value, str) else encode(value) for value in values
            )
            bounded_text(text, "workflow answer", MAX_MESSAGE_BYTES, nonempty=True)
            self._finished = True
            return {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }

        arguments = encode({
            name: self._resolve(value) for name, value in step.arguments.items()
        })
        bounded_text(
            arguments, "workflow tool arguments", MAX_ARGUMENT_BYTES, nonempty=True
        )
        call = ToolCall(f"workflow-{step.id}", step.tool, arguments)
        self._waiting = step
        return {
            "finish_reason": "tool_calls",
            "message": {"role": "assistant", "tool_calls": [call.to_dict()]},
        }


@dataclass(frozen=True, slots=True)
class ToolWorkflowTrace:
    workflow_fingerprint: str
    binding_fingerprint: str
    transcript: ToolTranscript

    @classmethod
    def from_dict(cls, raw: object) -> ToolWorkflowTrace:
        document = fields(
            raw,
            "tool workflow trace",
            required={"schema", "workflow_sha256", "binding_sha256", "trace"},
        )
        if document["schema"] != _TRACE_SCHEMA:
            raise FormatError(f"tool workflow trace schema must be {_TRACE_SCHEMA!r}")
        return cls(
            digest(document["workflow_sha256"], "tool workflow SHA-256"),
            digest(document["binding_sha256"], "workflow binding SHA-256"),
            ToolTranscript.from_dict(document["trace"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _TRACE_SCHEMA,
            "workflow_sha256": self.workflow_fingerprint,
            "binding_sha256": self.binding_fingerprint,
            "trace": self.transcript.to_dict(),
        }

    def summary(self) -> dict[str, object]:
        return {
            **self.transcript.summary(),
            "workflow_sha256": self.workflow_fingerprint,
            "binding_sha256": self.binding_fingerprint,
        }


def run_tool_workflow(bound: BoundToolWorkflow) -> ToolWorkflowTrace:
    """Run the bound controller through the normal tool episode state machine."""
    transcript = run_tool_episode(bound.episode, bound.transport())
    return ToolWorkflowTrace(bound.workflow.fingerprint, bound.fingerprint, transcript)


def verify_tool_workflow(bound: BoundToolWorkflow, recorded: ToolWorkflowTrace) -> None:
    """Recompute the actual choices and tool results from the bound inputs."""
    if (
        recorded.workflow_fingerprint != bound.workflow.fingerprint
        or recorded.binding_fingerprint != bound.fingerprint
    ):
        raise ReplayMismatchError("tool workflow trace binding differs")
    if encode(recorded.to_dict()) != encode(run_tool_workflow(bound).to_dict()):
        raise ReplayMismatchError("tool workflow trace differs from local replay")
