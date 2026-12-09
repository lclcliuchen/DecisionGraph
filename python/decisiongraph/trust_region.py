"""Deterministic trust-region updates for exact local categorical policies."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .decision import DecisionGraph, EvaluationError
from .experiment import ReplayMismatch
from .formats import encode, fields
from .gradients import LiteralGradient
from .policy import CategoricalPolicy, PolicyEnvironment, PolicyObjective, _finite_sum
from .policy_optimizer import _with_literals
from .values import FormatError, identifier, integer, number

TRUST_REGION_SCHEMA = "decisiongraph.policy-trust-region.v2"
_REPORT_SCHEMA = "decisiongraph.policy-trust-region-report.v2"
_MAX_PARAMETERS = 32
_MAX_FISHER_TERMS = 4_000_000
_KL_SERIES_LIMIT = 1e-4
_MAX_ITERATIONS = 256
_MAX_BACKTRACKS = 64


def _hash(document: object) -> str:
    return hashlib.sha256(encode(document).encode("ascii")).hexdigest()


def discounted_occupancy(policy: CategoricalPolicy) -> Mapping[str, float]:
    """Normalize the expected discounted number of alive visits to each state."""
    environment = policy.environment
    visits = dict.fromkeys(environment.states, 0.0)
    masses = {environment.initial: 1.0}
    for _ in range(environment.horizon):
        arrived: dict[str, float] = defaultdict(float)
        for state, mass in masses.items():
            visits[state] += mass
            for action, probability in policy.probabilities[state].items():
                action_mass = mass * probability * environment.discount
                if not action_mass:
                    continue
                for edge in environment.states[state].actions[action]:
                    if edge.next_state is not None and (
                        flow := action_mass * edge.probability
                    ):
                        arrived[edge.next_state] += flow
        masses = arrived
        if not masses:
            break
    total = math.fsum(visits.values())
    return MappingProxyType({state: visit / total for state, visit in visits.items()})


def _positive_actions(
    policy: CategoricalPolicy, weights: Mapping[str, float]
) -> Iterable[tuple[str, str, float]]:
    for state, weight in weights.items():
        if weight:
            for action, probability in policy.probabilities[state].items():
                if probability:
                    yield state, action, math.sqrt(weight) * math.sqrt(probability)


def _score(
    policy: CategoricalPolicy, derivative: LiteralGradient, state: str, action: str
) -> Mapping[str, float]:
    probabilities = policy.probabilities[state]
    weights = {name: -probability for name, probability in probabilities.items()}
    # Sum the complementary probabilities directly, including when the
    # chosen action has rounded to 1.0 but tiny alternatives still survive.
    weights[action] = math.fsum(
        probability for name, probability in probabilities.items() if name != action
    )
    return derivative.apply(policy._evaluations[state], weights)


@dataclass(frozen=True, slots=True)
class PolicyFisher:
    parameters: tuple[str, ...]
    state_weights: Mapping[str, float]
    matrix: tuple[tuple[float, ...], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "parameters": list(self.parameters),
            "state_weights": dict(self.state_weights),
            "matrix": [list(row) for row in self.matrix],
        }


def policy_fisher(policy: CategoricalPolicy, parameters: Iterable[str]) -> PolicyFisher:
    """Compute the exact score covariance under discounted current-policy visits."""
    if isinstance(parameters, str):
        raise FormatError("trust-region parameters must be an iterable of names")
    chosen = tuple(parameters)
    if not 1 <= len(chosen) <= _MAX_PARAMETERS:
        raise FormatError(f"trust-region requires 1 to {_MAX_PARAMETERS} parameters")
    derivative = LiteralGradient(policy.graph, chosen)
    names = tuple(derivative.initial)
    size = len(names)
    weights = discounted_occupancy(policy)
    active = sum(1 for _ in _positive_actions(policy, weights))
    terms = active * (len(policy.graph._nodes) + size * size)
    if terms > _MAX_FISHER_TERMS:
        raise FormatError(
            f"Fisher computation exceeds {_MAX_FISHER_TERMS:,} work terms"
        )
    rows = []
    for state, action, scale in _positive_actions(policy, weights):
        score = _score(policy, derivative, state, action)
        rows.append(tuple(scale * score[name] for name in names))
    lower = [
        tuple(
            _finite_sum((row[i] * row[j] for row in rows), "Fisher entry")
            for j in range(i + 1)
        )
        for i in range(size)
    ]
    matrix = tuple(
        tuple(lower[max(i, j)][min(i, j)] for j in range(size)) for i in range(size)
    )
    return PolicyFisher(names, weights, matrix)


def _kl_term(old: float, new: float) -> float:
    if old == new or not old:
        return 0.0 if old == new else new
    if not new:
        return math.inf
    difference = new - old
    if abs(difference) <= old * _KL_SERIES_LIMIT:
        x = difference / old
        # p * (x - log(1 + x)) with a short series in the cancellation region.
        return old * x * x * (0.5 + x * (-1 / 3 + x * (0.25 + x * (-0.2 + x / 6))))
    return max(0.0, old * (math.log(old) - math.log(new)) + difference)


def _expected_kl(
    previous: CategoricalPolicy,
    candidate: CategoricalPolicy,
    weights: Mapping[str, float],
) -> float:
    return math.fsum(
        weight
        * math.fsum(
            _kl_term(probability, candidate.probabilities[state][action])
            for action, probability in previous.probabilities[state].items()
        )
        for state, weight in weights.items()
        if weight
    )


def expected_policy_kl(
    previous: CategoricalPolicy, candidate: CategoricalPolicy
) -> float:
    """Return the old-to-new KL weighted by the previous policy's occupancy."""
    if previous.environment.fingerprint != candidate.environment.fingerprint:
        raise FormatError("expected KL requires the same policy environment")
    return _expected_kl(previous, candidate, discounted_occupancy(previous))


@dataclass(frozen=True, slots=True)
class TrustRegionSettings:
    """Configure the projected move and the maximum number of halvings."""

    parameters: tuple[str, ...]
    iterations: int
    max_kl: float
    damping: float
    gradient_tolerance: float
    max_backtracks: int

    @classmethod
    def from_dict(cls, raw: object) -> TrustRegionSettings:
        plan = fields(
            raw,
            "policy trust region",
            required={"schema", "parameters", "iterations", "max_kl"},
            optional={"damping", "gradient_tolerance", "max_backtracks"},
        )
        if plan["schema"] != TRUST_REGION_SCHEMA:
            raise FormatError(
                f"policy trust-region schema must be {TRUST_REGION_SCHEMA!r}"
            )
        supplied = plan["parameters"]
        if not isinstance(supplied, list) or not 1 <= len(supplied) <= _MAX_PARAMETERS:
            raise FormatError(
                f"trust-region requires 1 to {_MAX_PARAMETERS} parameters"
            )
        parameters = tuple(
            sorted(identifier(name, "trust-region parameter") for name in supplied)
        )
        if len(set(parameters)) != len(parameters):
            raise FormatError("trust-region parameters must be unique")
        max_kl = number(plan["max_kl"], "trust-region.max_kl")
        damping = number(plan.get("damping", 1e-3), "trust-region.damping")
        tolerance = number(
            plan.get("gradient_tolerance", 1e-12), "trust-region.gradient_tolerance"
        )
        if max_kl <= 0 or damping <= 0 or tolerance < 0:
            raise FormatError(
                "trust-region requires positive max_kl and damping, and nonnegative tolerance"
            )
        return cls(
            parameters,
            integer(plan["iterations"], "trust-region.iterations", 1, _MAX_ITERATIONS),
            max_kl,
            damping,
            tolerance,
            integer(
                plan.get("max_backtracks", 16),
                "trust-region.max_backtracks",
                0,
                _MAX_BACKTRACKS,
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": TRUST_REGION_SCHEMA,
            "parameters": list(self.parameters),
            "iterations": self.iterations,
            "max_kl": self.max_kl,
            "damping": self.damping,
            "gradient_tolerance": self.gradient_tolerance,
            "max_backtracks": self.max_backtracks,
        }


def _cholesky(
    matrix: Sequence[Sequence[float]], damping: float
) -> tuple[list[list[float]], float]:
    size = len(matrix)
    scale = max(damping, *(matrix[i][i] for i in range(size)))
    scaled_damping = damping / scale
    factors = [[0.0] * size for _ in range(size)]
    for i, row in enumerate(factors):
        for j in range(i + 1):
            product = _finite_sum(
                (row[k] * factors[j][k] for k in range(j)), "Fisher factorization"
            )
            residual = matrix[i][j] / scale - product
            if i == j:
                pivot = residual + scaled_damping
                if not math.isfinite(pivot) or pivot <= 0:
                    raise EvaluationError("damped Fisher factorization is singular")
                row[j] = math.sqrt(pivot)
            else:
                row[j] = residual / factors[j][j]
    return factors, scale


def _solve(lower: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    size = len(lower)
    forward: list[float] = []
    for i, row in enumerate(lower):
        subtotal = _finite_sum(
            (row[j] * forward[j] for j in range(i)), "Fisher forward solve"
        )
        forward.append((vector[i] - subtotal) / row[i])
    solution = [0.0] * size
    for i in reversed(range(size)):
        subtotal = _finite_sum(
            (lower[j][i] * solution[j] for j in range(i + 1, size)),
            "Fisher backward solve",
        )
        solution[i] = (forward[i] - subtotal) / lower[i][i]
    if not all(map(math.isfinite, solution)):
        raise EvaluationError("Fisher solve produced a non-finite direction")
    return solution


def _projected_step(
    geometry: PolicyFisher, gradient: Mapping[str, float], plan: TrustRegionSettings
) -> tuple[float, ...]:
    peak_gradient = max(map(abs, gradient.values()))
    rhs = tuple(gradient[name] / peak_gradient for name in geometry.parameters)
    factors, matrix_scale = _cholesky(geometry.matrix, plan.damping)
    solution = _solve(factors, rhs)
    peak = max(map(abs, solution))
    if not peak:
        raise EvaluationError("Fisher solve produced no direction")
    direction = tuple(value / peak for value in solution)
    alignment = _finite_sum(
        (a * b for a, b in zip(direction, rhs, strict=True)),
        "natural-gradient alignment",
    )
    if alignment <= 0:
        raise EvaluationError("natural gradient has no positive alignment")
    # If z solves Bz = rhs for scaled B, then the normalized direction's
    # damped quadratic curvature is matrix_scale * alignment / peak.
    log_radius = 0.5 * (
        math.log(2)
        + math.log(plan.max_kl)
        + math.log(peak)
        - math.log(matrix_scale)
        - math.log(alignment)
    )
    try:
        return tuple(
            math.copysign(math.exp(log_radius + math.log(abs(value))), value)
            if value
            else 0.0
            for value in direction
        )
    except OverflowError as error:
        raise EvaluationError("projected trust-region step is not finite") from error


@dataclass(frozen=True, slots=True)
class TrustRegionUpdate:
    graph_fingerprint: str
    parameters: Mapping[str, float]
    objective: PolicyObjective
    expected_kl: float | None = None
    model_kl: float | None = None
    step_fraction: float | None = None
    attempts: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_sha256": self.graph_fingerprint,
            "parameters": dict(self.parameters),
            **self.objective.to_dict(),
            "expected_kl": self.expected_kl,
            "model_kl": self.model_kl,
            "step_fraction": self.step_fraction,
            "attempts": self.attempts,
        }


@dataclass(frozen=True, slots=True)
class TrustRegionReport:
    environment_fingerprint: str
    settings: TrustRegionSettings
    baseline: TrustRegionUpdate
    selected: TrustRegionUpdate
    updates: tuple[TrustRegionUpdate, ...]
    stop_reason: str
    graph: dict[str, Any]
    diagnostic: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "environment_sha256": self.environment_fingerprint,
            "settings_sha256": _hash(self.settings.to_dict()),
            "settings": self.settings.to_dict(),
            "kl_weighting": "normalized_old_discounted_occupancy",
            "baseline": self.baseline.to_dict(),
            "selected": self.selected.to_dict(),
            "updates": [update.to_dict() for update in self.updates],
            "stop_reason": self.stop_reason,
            "diagnostic": self.diagnostic,
            "graph": self.graph,
        }


def _candidate(
    document: dict[str, Any],
    previous: CategoricalPolicy,
    parameters: Mapping[str, float],
    geometry: PolicyFisher,
    max_kl: float,
) -> tuple[CategoricalPolicy, PolicyObjective, float] | None:
    if not all(map(math.isfinite, parameters.values())):
        return None
    try:
        policy = CategoricalPolicy(
            DecisionGraph.from_dict(_with_literals(document, parameters)),
            previous.environment,
        )
        kl = _expected_kl(previous, policy, geometry.state_weights)
        if kl <= max_kl:
            objective = policy.objective(parameters)
            return policy, objective, kl
    except EvaluationError:
        pass
    return None


def _line_search(
    document: dict[str, Any],
    policy: CategoricalPolicy,
    current: TrustRegionUpdate,
    geometry: PolicyFisher,
    step: tuple[float, ...],
    plan: TrustRegionSettings,
) -> tuple[CategoricalPolicy, TrustRegionUpdate] | None:
    for backtracks in range(plan.max_backtracks + 1):
        fraction = 0.5**backtracks
        proposed = {
            name: current.parameters[name] + fraction * change
            for name, change in zip(geometry.parameters, step, strict=True)
        }
        if proposed == current.parameters:
            break
        if found := _candidate(document, policy, proposed, geometry, plan.max_kl):
            updated, objective, kl = found
            if objective.expected_return > current.objective.expected_return:
                return updated, TrustRegionUpdate(
                    updated.graph.fingerprint,
                    MappingProxyType(proposed),
                    objective,
                    kl,
                    plan.max_kl * fraction * fraction,
                    fraction,
                    backtracks + 1,
                )
    return None


def optimize_trust_region(
    graph: object,
    environment: PolicyEnvironment,
    settings: object,
) -> TrustRegionReport:
    """Accept only exact return improvements satisfying the actual weighted KL."""
    spec = fields(graph, "graph", required={"schema", "nodes", "outputs"})
    plan = TrustRegionSettings.from_dict(settings)
    compiled = DecisionGraph.from_dict(spec)
    parameters = LiteralGradient(compiled, plan.parameters).initial
    policy = CategoricalPolicy(compiled, environment)
    baseline = TrustRegionUpdate(
        compiled.fingerprint, parameters, policy.objective(parameters)
    )
    current = baseline
    updates = []
    diagnostic = None
    stop = "iteration_limit"
    for _ in range(plan.iterations):
        gradient = current.objective.gradients
        if max(map(abs, gradient.values())) <= plan.gradient_tolerance:
            stop = "gradient_tolerance"
            break
        try:
            geometry = policy_fisher(policy, parameters)
            step = _projected_step(geometry, gradient, plan)
        except EvaluationError as error:
            stop = "invalid_geometry"
            diagnostic = str(error)
            break
        found = _line_search(spec, policy, current, geometry, step, plan)
        if found is None:
            stop = "no_acceptable_update"
            break
        policy, current = found
        updates.append(current)
    document = _with_literals(spec, current.parameters) if updates else spec
    return TrustRegionReport(
        environment.fingerprint,
        plan,
        baseline,
        current,
        tuple(updates),
        stop,
        deepcopy(document),
        diagnostic,
    )


def verify_trust_region(
    graph: object,
    environment: PolicyEnvironment,
    settings: object,
    raw_report: object,
) -> TrustRegionReport:
    """Recompute the optimizer and verify every saved decision and constraint."""
    report = optimize_trust_region(graph, environment, settings)
    try:
        recorded = encode(raw_report)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatch(
            "trust-region report is not a finite JSON document"
        ) from error
    if recorded != encode(report.to_dict()):
        raise ReplayMismatch("trust-region report differs from deterministic replay")
    return report
