"""Optimize local categorical decision policies by their exact expected return."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .decision import DecisionGraph, EvaluationError
from .formats import fields
from .gradients import LiteralGradient
from .policy import CategoricalPolicy, PolicyEnvironment, PolicyObjective
from .values import FormatError, identifier, integer, number

_SETTINGS_SCHEMA = "ldp.policy-optimizer.v2"
_REPORT_SCHEMA = "ldp.policy-optimization.v2"
_MAX_ITERATIONS = 1000
_LINE_SEARCH_TRIES = 16


@dataclass(frozen=True, slots=True)
class PolicyUpdate:
    graph_fingerprint: str
    parameters: Mapping[str, float]
    objective: PolicyObjective
    step_size: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_sha256": self.graph_fingerprint,
            "parameters": dict(self.parameters),
            **self.objective.to_dict(),
            "step_size": self.step_size,
        }


@dataclass(frozen=True, slots=True)
class PolicyOptimization:
    environment_fingerprint: str
    baseline: PolicyUpdate
    selected: PolicyUpdate
    updates: tuple[PolicyUpdate, ...]
    stop_reason: str
    graph: dict[str, Any]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "environment_sha256": self.environment_fingerprint,
            "baseline": self.baseline.to_dict(),
            "selected": self.selected.to_dict(),
            "updates": [update.to_dict() for update in self.updates],
            "stop_reason": self.stop_reason,
            "graph": self.graph,
        }


@dataclass(frozen=True, slots=True)
class _Settings:
    parameters: tuple[str, ...]
    iterations: int
    learning_rate: float
    gradient_tolerance: float

    @classmethod
    def from_dict(cls, raw: object) -> _Settings:
        spec = fields(
            raw,
            "policy optimizer",
            required={"schema", "parameters", "iterations", "learning_rate"},
            optional={"gradient_tolerance"},
        )
        if spec["schema"] != _SETTINGS_SCHEMA:
            raise FormatError(f"policy optimizer schema must be {_SETTINGS_SCHEMA!r}")
        if not isinstance(spec["parameters"], list) or not spec["parameters"]:
            raise FormatError("policy optimizer parameters must be a nonempty array")
        parameters = tuple(
            identifier(name, "parameter ID") for name in spec["parameters"]
        )
        iterations = integer(
            spec["iterations"], "optimizer.iterations", 1, _MAX_ITERATIONS
        )
        rate = number(spec["learning_rate"], "optimizer.learning_rate")
        tolerance = number(
            spec.get("gradient_tolerance", 1e-12), "optimizer.gradient_tolerance"
        )
        if rate <= 0 or tolerance < 0:
            raise FormatError(
                "optimizer requires a positive learning rate and nonnegative tolerance"
            )
        return cls(parameters, iterations, rate, tolerance)


def _with_literals(
    spec: dict[str, Any], parameters: Mapping[str, float]
) -> dict[str, Any]:
    return {
        **spec,
        "nodes": [
            {**node, "value": parameters[node["id"]]}
            if node["id"] in parameters
            else node
            for node in spec["nodes"]
        ],
    }


def _improve(
    spec: dict[str, Any],
    environment: PolicyEnvironment,
    current: PolicyUpdate,
    learning_rate: float,
) -> tuple[dict[str, Any], PolicyUpdate] | None:
    step_size = learning_rate
    for _ in range(_LINE_SEARCH_TRIES):
        candidate = {
            name: value + step_size * current.objective.gradients[name]
            for name, value in current.parameters.items()
        }
        if candidate == current.parameters:
            break
        if all(math.isfinite(value) for value in candidate.values()):
            graph = _with_literals(spec, candidate)
            compiled = DecisionGraph.from_dict(graph)
            try:
                objective = CategoricalPolicy(compiled, environment).objective(
                    candidate
                )
            except EvaluationError:
                # Some nearby parameters fall outside a scalar operation's domain.
                pass
            else:
                if objective.expected_return > current.objective.expected_return:
                    return graph, PolicyUpdate(
                        compiled.fingerprint,
                        MappingProxyType(candidate),
                        objective,
                        step_size,
                    )
        step_size /= 2
    return None


def optimize_policy(
    graph: object,
    environment: PolicyEnvironment,
    settings: object,
) -> PolicyOptimization:
    """Tune numeric graph literals using deterministic gradient ascent."""
    compiled = DecisionGraph.from_dict(graph)
    spec = fields(graph, "graph", required={"schema", "nodes", "outputs"})
    plan = _Settings.from_dict(settings)
    parameters = LiteralGradient(compiled, plan.parameters).initial
    baseline = PolicyUpdate(
        compiled.fingerprint,
        parameters,
        CategoricalPolicy(compiled, environment).objective(parameters),
        None,
    )
    current = baseline
    selected_graph = spec
    updates = []
    stop = "iteration_limit"
    for _ in range(plan.iterations):
        if (
            max(map(abs, current.objective.gradients.values()))
            <= plan.gradient_tolerance
        ):
            stop = "gradient_tolerance"
            break
        improved = _improve(spec, environment, current, plan.learning_rate)
        if improved is None:
            stop = "no_improvement"
            break
        selected_graph, current = improved
        updates.append(current)
    return PolicyOptimization(
        environment.fingerprint,
        baseline,
        current,
        tuple(updates),
        stop,
        deepcopy(selected_graph),
    )
