"""Bounded beam search over action sequences in finite policy environments."""

from __future__ import annotations

import hashlib
import math
from bisect import insort
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from enum import StrEnum
from itertools import product

from .decision import EvaluationError
from .experiment import ReplayMismatch
from .formats import encode, fields
from .policy import PolicyEnvironment
from .policy_records import MAX_POLICY_HORIZON
from .values import FormatError, integer

_SETTINGS_SCHEMA = "decisiongraph.policy-search.v2"
_REPORT_SCHEMA = "decisiongraph.policy-search-report.v2"
_MAX_WIDTH = 128
_MAX_EXPANSIONS = 4096
_MAX_TRANSITION_TERMS = 1_000_000
_MAX_REPORT_BYTES = 16 * 1024 * 1024
_SEARCH_CONTEXT = Context(prec=80)


def _digest(document: object) -> str:
    return hashlib.sha256(encode(document).encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class BeamSearchSettings:
    width: int
    max_depth: int
    max_expansions: int
    max_transition_terms: int

    def __post_init__(self) -> None:
        integer(self.width, "search width", 1, _MAX_WIDTH)
        integer(self.max_depth, "search depth", 1, MAX_POLICY_HORIZON)
        integer(self.max_expansions, "search expansions", 1, _MAX_EXPANSIONS)
        integer(
            self.max_transition_terms,
            "search transition terms",
            1,
            _MAX_TRANSITION_TERMS,
        )

    @classmethod
    def from_dict(cls, raw: object) -> BeamSearchSettings:
        value = fields(
            raw,
            "policy search settings",
            required={
                "schema",
                "width",
                "max_depth",
                "max_expansions",
                "max_transition_terms",
            },
        )
        if value["schema"] != _SETTINGS_SCHEMA:
            raise FormatError(f"policy search schema must be {_SETTINGS_SCHEMA!r}")
        return cls(
            value["width"],
            value["max_depth"],
            value["max_expansions"],
            value["max_transition_terms"],
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            "schema": _SETTINGS_SCHEMA,
            "width": self.width,
            "max_depth": self.max_depth,
            "max_expansions": self.max_expansions,
            "max_transition_terms": self.max_transition_terms,
        }

    @property
    def fingerprint(self) -> str:
        return _digest(self.to_dict())


class SearchStop(StrEnum):
    FRONTIER_EXHAUSTED = "frontier_exhausted"
    DEPTH_LIMIT = "depth_limit"
    EXPANSION_LIMIT = "expansion_limit"
    TRANSITION_LIMIT = "transition_limit"


class BranchStatus(StrEnum):
    LIVE = "live"
    TERMINAL = "terminal"
    DEPTH_LIMIT = "depth_limit"


@dataclass(frozen=True, slots=True)
class SearchChoice:
    id: int
    actions: tuple[str, ...]
    expected_return: float
    live_probability: float
    status: BranchStatus

    def rank(self) -> tuple[float, tuple[str, ...]]:
        return (-self.expected_return, self.actions)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "actions": list(self.actions),
            "expected_return": self.expected_return,
            "live_probability": self.live_probability,
            "status": self.status.value,
        }


@dataclass(frozen=True, slots=True)
class SearchExpansion:
    id: int
    parent: int
    action: str
    expected_return: float
    live_probability: float
    state_mass_fingerprint: str
    transition_terms: int
    status: BranchStatus

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "parent": self.parent,
            "action": self.action,
            "expected_return": self.expected_return,
            "live_probability": self.live_probability,
            "state_mass_sha256": self.state_mass_fingerprint,
            "transition_terms": self.transition_terms,
            "status": self.status.value,
        }


@dataclass(frozen=True, slots=True)
class SearchCutoff:
    parent: int
    action: str
    transition_terms: int
    reason: SearchStop

    def to_dict(self) -> dict[str, object]:
        return {
            "parent": self.parent,
            "action": self.action,
            "transition_terms": self.transition_terms,
            "reason": self.reason.value,
        }


@dataclass(frozen=True, slots=True)
class SearchLayer:
    depth: int
    expansions: tuple[SearchExpansion, ...]
    frontier: tuple[int, ...]
    cutoff: SearchCutoff | None

    def to_dict(self) -> dict[str, object]:
        return {
            "depth": self.depth,
            "expansions": [item.to_dict() for item in self.expansions],
            "frontier": list(self.frontier),
            "cutoff": self.cutoff.to_dict() if self.cutoff is not None else None,
        }


@dataclass(frozen=True, slots=True)
class BeamSearchReport:
    environment_fingerprint: str
    settings_fingerprint: str
    depth_limit: int
    stop_reason: SearchStop
    expanded: int
    transition_terms: int
    best: SearchChoice
    rounds: tuple[SearchLayer, ...]

    def summary(self) -> dict[str, object]:
        return {
            "environment_sha256": self.environment_fingerprint,
            "settings_sha256": self.settings_fingerprint,
            "depth_limit": self.depth_limit,
            "stop_reason": self.stop_reason.value,
            "expanded": self.expanded,
            "transition_terms": self.transition_terms,
            "best": self.best.to_dict(),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "summary": self.summary(),
            "rounds": [layer.to_dict() for layer in self.rounds],
        }


@dataclass(frozen=True, slots=True)
class _Prefix:
    choice: SearchChoice
    live: Mapping[str, Decimal]
    total: Decimal

    def rank(self) -> tuple[float, tuple[str, ...]]:
        return self.choice.rank()


def _value(value: Decimal, where: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise EvaluationError(f"policy search {where} is not finite in binary64")
    return result


def _project(
    environment: PolicyEnvironment,
    prefix: _Prefix,
    action: str,
    discount: Decimal,
) -> tuple[dict[str, Decimal], Decimal]:
    next_masses: dict[str, Decimal] = defaultdict(Decimal)
    reward = Decimal(0)
    for state, mass in prefix.live.items():
        outcomes = environment.states[state].actions[action]
        probabilities = tuple(Decimal(edge.probability) for edge in outcomes)
        normalizer = sum(probabilities, Decimal(0))
        for edge, probability in zip(outcomes, probabilities, strict=True):
            joint_mass = mass * probability / normalizer
            reward += joint_mass * Decimal(edge.reward)
            if edge.next_state is not None:
                next_masses[edge.next_state] += joint_mass
    return dict(sorted(next_masses.items())), prefix.total + discount * reward


class _BeamSearch:
    def __init__(self, environment: PolicyEnvironment, settings: BeamSearchSettings):
        self.environment = environment
        self.settings = settings
        self.depth_limit = min(environment.horizon, settings.max_depth)
        self.expanded = 0
        self.terms = 0
        self.evidence_bytes = 0
        self.finished: SearchChoice | None = None

    def _expand(
        self,
        prefix: _Prefix,
        action: str,
        depth: int,
        terms: int,
        discount: Decimal,
    ) -> tuple[_Prefix, SearchExpansion]:
        masses, total = _project(self.environment, prefix, action, discount)
        status = BranchStatus.LIVE
        if not masses:
            status = BranchStatus.TERMINAL
        elif depth == self.depth_limit:
            status = BranchStatus.DEPTH_LIMIT
        self.expanded += 1
        self.terms += terms
        score = _value(total, "expected return")
        live = float(min(Decimal(1), sum(masses.values(), Decimal(0))))
        result = SearchChoice(
            self.expanded, (*prefix.choice.actions, action), score, live, status
        )
        fingerprint = _digest([
            [state, str(mass.normalize())] for state, mass in masses.items()
        ])
        expansion = SearchExpansion(
            result.id, prefix.choice.id, action, score, live, fingerprint, terms, status
        )
        return _Prefix(result, masses, total), expansion

    def _level(
        self,
        frontier: list[_Prefix],
        depth: int,
        discount: Decimal,
    ) -> tuple[SearchLayer, list[_Prefix]]:
        expansions = []
        next_frontier: list[_Prefix] = []
        cutoff = None
        for prefix, action in product(frontier, self.environment.actions):
            terms = sum(
                len(self.environment.states[name].actions[action])
                for name in prefix.live
            )
            if self.expanded == self.settings.max_expansions:
                cutoff = SearchCutoff(
                    prefix.choice.id, action, terms, SearchStop.EXPANSION_LIMIT
                )
                break
            if self.terms + terms > self.settings.max_transition_terms:
                cutoff = SearchCutoff(
                    prefix.choice.id, action, terms, SearchStop.TRANSITION_LIMIT
                )
                break
            branch, record = self._expand(prefix, action, depth, terms, discount)
            self.evidence_bytes += len(encode(record.to_dict()))
            if self.evidence_bytes > _MAX_REPORT_BYTES:
                raise FormatError(
                    f"policy search report exceeds {_MAX_REPORT_BYTES:,} bytes"
                )
            expansions.append(record)
            if branch.choice.status is BranchStatus.LIVE:
                insort(next_frontier, branch, key=_Prefix.rank)
                if len(next_frontier) > self.settings.width:
                    next_frontier.pop()
            elif self.finished is None or branch.choice.rank() < self.finished.rank():
                self.finished = branch.choice

        layer = SearchLayer(
            depth,
            tuple(expansions),
            tuple(item.choice.id for item in next_frontier),
            cutoff,
        )
        return layer, next_frontier

    def run(self) -> BeamSearchReport:
        root = SearchChoice(0, (), 0.0, 1.0, BranchStatus.LIVE)
        frontier = [_Prefix(root, {self.environment.initial: Decimal(1)}, Decimal(0))]
        deepest = root
        layers = []
        stop = SearchStop.DEPTH_LIMIT
        with localcontext(_SEARCH_CONTEXT):
            discount = Decimal(self.environment.discount)
            factor = Decimal(1)
            for depth in range(1, self.depth_limit + 1):
                layer, frontier = self._level(frontier, depth, factor)
                layers.append(layer)
                if frontier:
                    deepest = frontier[0].choice
                if layer.cutoff is not None:
                    stop = layer.cutoff.reason
                    break
                if not frontier:
                    if all(
                        item.status is BranchStatus.TERMINAL
                        for item in layer.expansions
                    ):
                        stop = SearchStop.FRONTIER_EXHAUSTED
                    break
                factor *= discount
        return BeamSearchReport(
            self.environment.fingerprint,
            self.settings.fingerprint,
            self.depth_limit,
            stop,
            self.expanded,
            self.terms,
            self.finished or deepest,
            tuple(layers),
        )


def search_policy_environment(
    environment: PolicyEnvironment, settings: BeamSearchSettings
) -> BeamSearchReport:
    """Search open-loop action sequences using expected discounted prefix rewards."""
    report = _BeamSearch(environment, settings).run()
    if len(encode(report.to_dict())) > _MAX_REPORT_BYTES:
        raise FormatError(f"policy search report exceeds {_MAX_REPORT_BYTES:,} bytes")
    return report


def verify_policy_search(
    environment: PolicyEnvironment,
    settings: BeamSearchSettings,
    raw_report: object,
) -> BeamSearchReport:
    """Recompute branch choices, probability masses, and returns from the environment."""
    document = fields(
        raw_report, "policy search report", required={"schema", "summary", "rounds"}
    )
    if document["schema"] != _REPORT_SCHEMA:
        raise FormatError(f"policy search report schema must be {_REPORT_SCHEMA!r}")
    summary = document["summary"]
    if not isinstance(summary, dict) or (
        summary.get("environment_sha256") != environment.fingerprint
        or summary.get("settings_sha256") != settings.fingerprint
    ):
        raise ReplayMismatch("policy search environment or settings identity differs")
    rounds = document["rounds"]
    if not isinstance(rounds, list) or not 1 <= len(rounds) <= min(
        settings.max_depth, environment.horizon
    ):
        raise ReplayMismatch("policy search round count exceeds the depth limit")
    replayed = search_policy_environment(environment, settings)
    if encode(summary) != encode(replayed.summary()):
        raise ReplayMismatch("policy search summary differs")
    if len(rounds) != len(replayed.rounds):
        raise ReplayMismatch("policy search round count differs")
    for layer, saved in zip(replayed.rounds, rounds, strict=True):
        if encode(saved) != encode(layer.to_dict()):
            raise ReplayMismatch(f"policy search round {layer.depth} differs")
    return replayed
