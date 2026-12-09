"""Run and verify finite episodes against a local decision graph."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .decision import DecisionGraph, EvaluationError
from .experiment import ReplayMismatch, Score, run_case, score_traces
from .formats import encode, fields
from .records import Case, Trace, record_id
from .values import FormatError, Kind, Value, identifier, kind_of, scalar_fields

_PLAN_SCHEMA = "decisiongraph.rollout.v2"
_TRACE_SCHEMA = "decisiongraph.rollout-trace.v2"
_MAX_STEPS = 1024


@dataclass(frozen=True, slots=True)
class RolloutPlan:
    """Bind next-state values and a terminal signal to graph outputs."""

    fingerprint: str
    graph_fingerprint: str
    state: Mapping[str, str]
    terminal: str | None

    @classmethod
    def from_dict(cls, graph: DecisionGraph, raw: object) -> RolloutPlan:
        spec = fields(
            raw, "rollout", required={"schema", "state"}, optional={"terminal"}
        )
        if spec["schema"] != _PLAN_SCHEMA:
            raise FormatError(f"rollout schema must be {_PLAN_SCHEMA!r}")
        if not isinstance(spec["state"], dict) or not spec["state"]:
            raise FormatError("rollout.state must be a nonempty object")

        bindings: dict[str, str] = {}
        for key, value in spec["state"].items():
            name = identifier(key, "rollout state input")
            target = identifier(value, f"rollout.state.{name}")
            if name not in graph.input_kinds or target not in graph.output_kinds:
                raise FormatError(
                    f"rollout binding {name!r} to {target!r} references an unknown field"
                )
            if graph.input_kinds[name] != graph.output_kinds[target]:
                raise FormatError(
                    f"rollout binding {name!r} to {target!r} requires matching types"
                )
            bindings[name] = target

        terminal = (
            identifier(spec["terminal"], "rollout.terminal")
            if "terminal" in spec
            else None
        )
        if terminal is not None and graph.output_kinds.get(terminal) != Kind.BOOLEAN:
            raise FormatError("rollout.terminal must name a boolean output")
        fingerprint = hashlib.sha256(encode(spec).encode("ascii")).hexdigest()
        return cls(fingerprint, graph.fingerprint, MappingProxyType(bindings), terminal)


@dataclass(frozen=True, slots=True)
class Observation:
    inputs: Mapping[str, Value]
    expected: Mapping[str, Value]

    @classmethod
    def from_dict(cls, raw: object) -> Observation:
        value = fields(raw, "observation", required={"inputs"}, optional={"expected"})
        return cls(
            scalar_fields(value["inputs"], "observation inputs"),
            scalar_fields(value.get("expected", {}), "observation expected"),
        )


@dataclass(frozen=True, slots=True)
class Episode:
    id: str
    initial: Mapping[str, Value]
    observations: tuple[Observation, ...]

    @classmethod
    def from_dict(cls, raw: object) -> Episode:
        value = fields(raw, "episode", required={"id", "initial", "observations"})
        observations = _steps(value["observations"], "observations")
        return cls(
            record_id(value["id"]),
            scalar_fields(value["initial"], "episode initial"),
            tuple(Observation.from_dict(item) for item in observations),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "initial": dict(self.initial),
            "observations": [
                {"inputs": dict(item.inputs), "expected": dict(item.expected)}
                for item in self.observations
            ],
        }


def _steps(value: object, label: str) -> list[object]:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_STEPS:
        raise FormatError(f"{label} must have between 1 and {_MAX_STEPS} entries")
    return value


@dataclass(frozen=True, slots=True)
class EpisodeTrace:
    plan_fingerprint: str
    episode: Episode
    terminated: bool
    steps: tuple[Trace, ...]

    @property
    def id(self) -> str:
        return self.episode.id

    @classmethod
    def from_dict(cls, raw: object) -> EpisodeTrace:
        value = fields(
            raw,
            "episode trace",
            required={"schema", "rollout_sha256", "episode", "terminated", "steps"},
        )
        if value["schema"] != _TRACE_SCHEMA:
            raise FormatError(f"episode trace schema must be {_TRACE_SCHEMA!r}")
        fingerprint = value["rollout_sha256"]
        if not isinstance(fingerprint, str) or not re.fullmatch(
            r"[0-9a-f]{64}", fingerprint
        ):
            raise FormatError("rollout_sha256 must be a lowercase SHA-256 digest")
        terminated = value["terminated"]
        if not isinstance(terminated, bool):
            raise FormatError("episode trace.terminated must be a boolean")
        episode = Episode.from_dict(value["episode"])
        steps = tuple(Trace.from_dict(item) for item in _steps(value["steps"], "steps"))
        if len(steps) > len(episode.observations) or (
            not terminated and len(steps) != len(episode.observations)
        ):
            raise FormatError("episode trace step count does not match observations")
        for index, item in enumerate(steps, 1):
            if item.id != _step_id(episode.id, index):
                raise FormatError(f"episode trace step {index} has a different case ID")
            if item.graph_fingerprint != steps[0].graph_fingerprint:
                raise FormatError(
                    f"episode trace step {index} has a different graph fingerprint"
                )
        return cls(fingerprint, episode, terminated, steps)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _TRACE_SCHEMA,
            "rollout_sha256": self.plan_fingerprint,
            "episode": self.episode.to_dict(),
            "terminated": self.terminated,
            "steps": [step.to_dict() for step in self.steps],
        }


def _step_id(episode_id: str, index: int) -> str:
    return f"{episode_id}:{index}"


def _validate_values(
    values: Mapping[str, Value], kinds: Mapping[str, Kind], where: str
) -> None:
    for name, value in values.items():
        if name not in kinds:
            raise FormatError(f"{where} has unknown field {name!r}")
        if kind_of(value) != kinds[name]:
            raise FormatError(f"{where} field {name!r} expects {kinds[name]}")


def run_episode(
    graph: DecisionGraph, plan: RolloutPlan, episode: Episode
) -> EpisodeTrace:
    """Evaluate successive observations with state carried between steps."""
    if graph.fingerprint != plan.graph_fingerprint:
        raise EvaluationError("rollout plan was compiled for a different graph")
    if not 1 <= len(episode.observations) <= _MAX_STEPS:
        raise FormatError(f"episode must have between 1 and {_MAX_STEPS} observations")

    state_types = {name: graph.input_kinds[name] for name in plan.state}
    observation_types = {
        name: kind for name, kind in graph.input_kinds.items() if name not in plan.state
    }
    _validate_values(episode.initial, state_types, "initial state")
    if missing := state_types.keys() - episode.initial.keys():
        raise FormatError(
            f"initial state is missing fields: {', '.join(sorted(missing))}"
        )
    for index, observation in enumerate(episode.observations, 1):
        _validate_values(observation.inputs, observation_types, f"observation {index}")
        if missing := observation_types.keys() - observation.inputs.keys():
            raise FormatError(
                f"observation {index} is missing fields: {', '.join(sorted(missing))}"
            )
        _validate_values(
            observation.expected, graph.output_kinds, f"observation {index} expected"
        )

    state = dict(episode.initial)
    traced = []
    terminated = False
    for index, observation in enumerate(episode.observations, 1):
        case = Case(
            _step_id(episode.id, index),
            {**state, **observation.inputs},
            observation.expected,
        )
        try:
            trace = run_case(graph, case)
        except EvaluationError as error:
            raise EvaluationError(f"step {index}: {error}") from error
        traced.append(trace)
        outputs = trace.evaluation.outputs
        if plan.terminal is not None and outputs[plan.terminal] is True:
            terminated = True
            break
        state = {name: outputs[target] for name, target in plan.state.items()}
    return EpisodeTrace(plan.fingerprint, episode, terminated, tuple(traced))


def verify_episode(
    graph: DecisionGraph, plan: RolloutPlan, trace: EpisodeTrace
) -> None:
    """Reconstruct a saved episode and compare its ordered, typed evidence."""
    if trace.plan_fingerprint != plan.fingerprint:
        raise ReplayMismatch("episode trace uses a different rollout fingerprint")
    computed = run_episode(graph, plan, trace.episode)
    if computed.terminated != trace.terminated or len(computed.steps) != len(
        trace.steps
    ):
        raise ReplayMismatch("episode trace has a different termination or step count")
    for index, (current, recorded) in enumerate(
        zip(computed.steps, trace.steps, strict=True), 1
    ):
        if encode(current.to_dict()) != encode(recorded.to_dict()):
            raise ReplayMismatch(f"episode trace step {index} differs")


@dataclass(frozen=True, slots=True)
class RolloutScore:
    episodes: int
    terminated: int
    step_score: Score

    def to_dict(self) -> dict[str, object]:
        return {
            "episodes": self.episodes,
            "terminated": self.terminated,
            "step_score": self.step_score.to_dict(),
        }


def score_episodes(traces: Iterable[EpisodeTrace]) -> RolloutScore:
    """Score the visited steps of episodes from a single rollout plan and graph."""
    episodes = terminated = 0
    plan_fingerprint: str | None = None

    def steps() -> Iterator[Trace]:
        nonlocal episodes, terminated, plan_fingerprint
        for trace in traces:
            if plan_fingerprint is None:
                plan_fingerprint = trace.plan_fingerprint
            elif plan_fingerprint != trace.plan_fingerprint:
                raise FormatError(
                    f"episode {trace.id!r} uses a different rollout fingerprint"
                )
            episodes += 1
            terminated += trace.terminated
            yield from trace.steps

    score = score_traces(steps())
    return RolloutScore(episodes, terminated, score)
