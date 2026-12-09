"""Execute a local tool workflow from its actual typed tool results."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

from decisiongraph.decision import EvaluationError
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import decode, document_hash, encode, fields
from decisiongraph.values import FormatError, Kind, Value, kind_of, scalar_fields

from .async_episode import AsyncToolExecutor, run_tool_episode_async
from .episode import (
    StopReason,
    ToolEpisode,
    ToolTranscript,
    _validated_reply,
    run_tool_episode,
)
from .protocol import (
    MAX_ARGUMENT_BYTES,
    MAX_INITIAL_MESSAGES,
    MAX_MESSAGE_BYTES,
    ModelRequest,
    PromptMessage,
    ToolCall,
    bounded_text,
    digest,
)
from .tools import Operation, ToolResult, ToolSpec
from .transport import ToolFixture
from .workflow_data import (
    ToolWorkflow,
    _Answer,
    _Binding,
    _BranchStep,
    _Call,
    _CallGroup,
    _CallStep,
    _GraphCondition,
    _Invoke,
    _output_values,
    _Reference,
)

_TRACE_SCHEMA = "decisiongraph.tool-workflow-trace.v2"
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


def _binding_kinds(
    value: _Binding,
    inputs: Mapping[str, Kind],
    results: Mapping[str, frozenset[Kind]],
) -> frozenset[Kind]:
    if isinstance(value, _Reference):
        if value.source == "result":
            return results[value.name]
        return frozenset({inputs[value.name]})
    return frozenset({kind_of(value)})


def _validate_call(
    step: _Call,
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
        allowed = _binding_kinds(value, inputs, results)
        if expected not in allowed:
            raise FormatError(
                f"workflow argument {step.id!r}.{name} requires {expected}"
            )


def _validate_branches(step: _Invoke, kinds: frozenset[Kind]) -> None:
    for branch in step.branches:
        kind = kind_of(branch.value)
        if kind not in kinds:
            raise FormatError(
                f"workflow branch at {step.id!r} cannot match {kind} results"
            )


def _validate_condition(
    step: _BranchStep,
    inputs: Mapping[str, Kind],
    results: Mapping[str, frozenset[Kind]],
) -> None:
    condition = step.condition
    if isinstance(condition, _GraphCondition):
        for name, expected in condition.predicate.graph.input_kinds.items():
            if _binding_kinds(condition.arguments[name], inputs, results) != {expected}:
                raise FormatError(
                    f"workflow graph condition {step.id!r}.{name} requires {expected}"
                )
    elif _binding_kinds(condition, inputs, results) != {Kind.BOOLEAN}:
        raise FormatError(f"workflow branch {step.id!r} requires a boolean condition")


def _evaluate_condition(
    step: _BranchStep, resolve: Callable[[_Binding], Value]
) -> bool:
    condition = step.condition
    value = (
        condition.predicate.evaluate({
            name: resolve(argument) for name, argument in condition.arguments.items()
        })
        if isinstance(condition, _GraphCondition)
        else resolve(condition)
    )
    if not isinstance(value, bool):
        raise ReplayMismatchError(
            f"workflow branch {step.id!r} observed a nonboolean value"
        )
    return value


def _render_message(values: Iterable[Value]) -> str:
    return "".join(
        value if isinstance(value, str) else encode(value) for value in values
    )


def _bound_episode(
    episode: ToolEpisode, workflow: ToolWorkflow, inputs: Mapping[str, Value]
) -> ToolEpisode:
    if not workflow.input_message:
        return episode
    if len(episode.messages) >= MAX_INITIAL_MESSAGES:
        raise FormatError(
            "workflow input message exceeds the episode message count limit"
        )
    for value in inputs.values():
        if isinstance(value, str):
            bounded_text(value, "workflow context input", MAX_MESSAGE_BYTES)
    text = _render_message(
        inputs[part.name] if isinstance(part, _Reference) else part
        for part in workflow.input_message
    )
    if not text.strip():
        raise FormatError("workflow input message must be nonempty text")
    content = f"{text}\n\nInputs: {encode(dict(inputs))}"
    message = PromptMessage(
        "user",
        bounded_text(content, "workflow input message", MAX_MESSAGE_BYTES),
    )
    return replace(episode, messages=(*episode.messages, message))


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


@dataclass(frozen=True, slots=True)
class WorkflowBranchDecision:
    """A boolean branch resolved while serving a specific model request."""

    step_id: str
    condition: bool | None
    destination: str
    request_fingerprint: str
    graph_fingerprint: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "step": self.step_id,
            "condition": self.condition,
            "destination": self.destination,
            "request_sha256": self.request_fingerprint,
        }
        if self.graph_fingerprint is not None:
            document["graph_sha256"] = self.graph_fingerprint
        if self.error is not None:
            document["error"] = self.error
        return document


def _validate_workflow_tools(episode: ToolEpisode, workflow: ToolWorkflow) -> None:
    registry = {tool.name: tool for tool in episode.tools}
    calls: list[tuple[_Call, ToolSpec]] = []
    for step in workflow.steps.values():
        if not isinstance(step, _CallStep):
            continue
        for call in step.calls:
            tool = registry.get(call.tool)
            if tool is None:
                raise FormatError(
                    f"workflow call {call.id!r} refers to undeclared tool {call.tool!r}"
                )
            calls.append((call, tool))
    results = {call.id: _result_kinds(tool) for call, tool in calls}
    for call, tool in calls:
        _validate_call(call, tool, workflow.inputs, results)
        if isinstance(call, _Invoke):
            _validate_branches(call, results[call.id])
    for step in workflow.steps.values():
        if isinstance(step, _BranchStep):
            _validate_condition(step, workflow.inputs, results)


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
    _validate_workflow_tools(episode, workflow)
    return BoundToolWorkflow(
        _bound_episode(episode, workflow, values), workflow, values
    )


def _call_id(call: _Call) -> str:
    return f"workflow-{call.id}"


def _observed_result(raw: object, call_id: str) -> ToolResult:
    message = fields(
        raw,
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
    def __init__(
        self,
        bound: BoundToolWorkflow,
        *,
        branch_decisions: list[WorkflowBranchDecision] | None = None,
    ):
        self._bound = bound
        self._current = bound.workflow.start
        self._waiting: _CallStep | None = None
        self._finished = False
        self._values: dict[str, Value] = {}
        self._branch_decisions = branch_decisions
        self.outputs: Mapping[str, Value] | None = None

    def _resolve(self, value: _Binding) -> Value:
        if isinstance(value, _Reference):
            values = self._bound.inputs if value.source == "input" else self._values
            return values[value.name]
        return value

    def _success(self, step: _CallStep, results: tuple[ToolResult, ...]) -> str:
        for call, result in zip(step.calls, results, strict=True):
            assert result.value is not None
            self._values[call.id] = result.value
        if isinstance(step, _Invoke):
            value = self._values[step.id]
            for branch in step.branches:
                if kind_of(branch.value) is kind_of(value) and branch.value == value:
                    return branch.next
        return step.next

    def _transition(self, request: ModelRequest, step: _CallStep) -> None:
        messages = request.to_dict().get("messages")
        count = len(step.calls)
        if not isinstance(messages, list) or len(messages) < count:
            raise ReplayMismatchError("workflow request is missing tool observations")
        results = tuple(
            _observed_result(message, _call_id(call))
            for call, message in zip(step.calls, messages[-count:], strict=True)
        )
        if any(result.error is not None for result in results):
            self._current = step.on_error
        else:
            self._current = self._success(step, results)
        self._waiting = None

    def _tool_call(self, call: _Call) -> dict[str, object]:
        arguments = encode({
            name: self._resolve(value) for name, value in call.arguments.items()
        })
        bounded_text(
            arguments, "workflow tool arguments", MAX_ARGUMENT_BYTES, nonempty=True
        )
        return ToolCall(_call_id(call), call.tool, arguments).to_dict()

    def _answer(self, step: _Answer) -> dict[str, object]:
        text = ""
        if not step.json_answer:
            text = _render_message(self._resolve(part) for part in step.parts)
            bounded_text(text, "workflow answer", MAX_MESSAGE_BYTES, nonempty=True)
        if step.outputs:
            self.outputs = _output_values(
                {name: self._resolve(value) for name, value in step.outputs.items()},
                "workflow outputs",
            )
        if step.json_answer:
            assert self.outputs is not None
            text = encode(dict(self.outputs))
            bounded_text(text, "workflow JSON answer", MAX_MESSAGE_BYTES)
        self._finished = True
        return {
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": text},
        }

    def _branch_destination(self, step: _BranchStep, request: ModelRequest) -> str:
        binding = step.condition
        graph = (
            binding.predicate.graph.fingerprint
            if isinstance(binding, _GraphCondition)
            else None
        )
        error = None
        condition: bool | None
        try:
            condition = _evaluate_condition(step, self._resolve)
        except EvaluationError as failure:
            if step.on_error is None:
                raise
            destination = step.on_error
            condition = None
            error = str(failure)
        else:
            destination = step.when_true if condition else step.when_false
        if self._branch_decisions is not None:
            self._branch_decisions.append(
                WorkflowBranchDecision(
                    step.id, condition, destination, request.fingerprint, graph, error
                )
            )
        return destination

    def _next_action(self, request: ModelRequest) -> _CallStep | _Answer:
        steps = self._bound.workflow.steps
        for _ in steps:
            step = steps[self._current]
            if not isinstance(step, _BranchStep):
                return step
            self._current = self._branch_destination(step, request)
        raise ReplayMismatchError("workflow branch traversal exceeded the program size")

    def complete(self, request: ModelRequest) -> object:
        if self._finished:
            raise ReplayMismatchError(
                "workflow received a request after its final answer"
            )
        if self._waiting is not None:
            self._transition(request, self._waiting)
        step = self._next_action(request)
        if isinstance(step, _Answer):
            return self._answer(step)

        proposal = {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "tool_calls": [self._tool_call(call) for call in step.calls],
            },
        }
        if isinstance(step, _CallGroup):
            _validated_reply(proposal, set())
        self._waiting = step
        return proposal


class _AsyncWorkflowTransport:
    def __init__(self, controller: _WorkflowTransport):
        self._controller = controller

    async def complete(self, request: ModelRequest) -> object:
        return self._controller.complete(request)


@dataclass(frozen=True, slots=True)
class ToolWorkflowTrace:
    workflow_fingerprint: str
    binding_fingerprint: str
    transcript: ToolTranscript
    outputs: Mapping[str, Value] | None = None

    @classmethod
    def from_dict(cls, raw: object) -> ToolWorkflowTrace:
        document = fields(
            raw,
            "tool workflow trace",
            required={"schema", "workflow_sha256", "binding_sha256", "trace"},
            optional={"outputs"},
        )
        if document["schema"] != _TRACE_SCHEMA:
            raise FormatError(f"tool workflow trace schema must be {_TRACE_SCHEMA!r}")
        transcript = ToolTranscript.from_dict(document["trace"])
        outputs = None
        if "outputs" in document:
            if transcript.stop_reason is not StopReason.COMPLETED:
                raise FormatError("workflow trace outputs require a completed episode")
            outputs = _output_values(document["outputs"], "workflow outputs")
        return cls(
            digest(document["workflow_sha256"], "tool workflow SHA-256"),
            digest(document["binding_sha256"], "workflow binding SHA-256"),
            transcript,
            outputs,
        )

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "schema": _TRACE_SCHEMA,
            "workflow_sha256": self.workflow_fingerprint,
            "binding_sha256": self.binding_fingerprint,
            "trace": self.transcript.to_dict(),
        }
        if self.outputs is not None:
            document["outputs"] = dict(self.outputs)
        return document

    def summary(self) -> dict[str, object]:
        summary: dict[str, object] = {
            **self.transcript.summary(),
            "workflow_sha256": self.workflow_fingerprint,
            "binding_sha256": self.binding_fingerprint,
        }
        if self.outputs is not None:
            summary["outputs"] = dict(self.outputs)
        return summary


def run_tool_workflow(bound: BoundToolWorkflow) -> ToolWorkflowTrace:
    """Run the bound controller through the normal tool episode state machine."""
    return _run_with_controller(bound, bound.transport())


def _run_with_controller(
    bound: BoundToolWorkflow, controller: _WorkflowTransport
) -> ToolWorkflowTrace:
    transcript = run_tool_episode(bound.episode, controller)
    return ToolWorkflowTrace(
        bound.workflow.fingerprint, bound.fingerprint, transcript, controller.outputs
    )


async def run_tool_workflow_async(
    bound: BoundToolWorkflow,
    *,
    executor: AsyncToolExecutor | None = None,
    tool_parallelism: int = 1,
    tool_timeout: float | None = None,
) -> ToolWorkflowTrace:
    """Await grouped local calls while preserving their original logical order."""
    controller = bound.transport()
    transcript = await run_tool_episode_async(
        bound.episode,
        _AsyncWorkflowTransport(controller),
        executor=executor,
        tool_parallelism=tool_parallelism,
        tool_timeout=tool_timeout,
    )
    return ToolWorkflowTrace(
        bound.workflow.fingerprint, bound.fingerprint, transcript, controller.outputs
    )


def verify_tool_workflow(bound: BoundToolWorkflow, recorded: ToolWorkflowTrace) -> None:
    """Recompute the actual choices and tool results from the bound inputs."""
    _verify_with_controller(bound, recorded)


def _verify_with_controller(
    bound: BoundToolWorkflow,
    recorded: ToolWorkflowTrace,
    *,
    controller: _WorkflowTransport | None = None,
) -> None:
    if (
        recorded.workflow_fingerprint != bound.workflow.fingerprint
        or recorded.binding_fingerprint != bound.fingerprint
    ):
        raise ReplayMismatchError("tool workflow trace binding differs")
    replayed = (
        run_tool_workflow(bound)
        if controller is None
        else _run_with_controller(bound, controller)
    )
    if encode(recorded.to_dict()) != encode(replayed.to_dict()):
        raise ReplayMismatchError("tool workflow trace differs from local replay")


def capture_tool_workflow(
    bound: BoundToolWorkflow, recorded: ToolWorkflowTrace
) -> ToolFixture:
    """Verify a workflow trace and capture its request-bound model reply tape."""
    verify_tool_workflow(bound, recorded)
    return ToolFixture._from_attempts(recorded.transcript.attempts)
