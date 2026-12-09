"""Admissible integer score bounds for the finite captured tool tree."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from decisiongraph.formats import document_hash
from decisiongraph.values import FormatError, number

from .episode import ToolEpisode
from .protocol import FinishReason, ModelErrorCode
from .search_data import ToolSearchFixtures, ToolSearchSettings
from .tools import Operation

_MAX_SCORE_COMPONENT = 1_000_000_000
_BINDING_ERRORS = frozenset({
    ModelErrorCode.FIXTURE_REQUEST,
    ModelErrorCode.FIXTURE_END,
})


@dataclass(frozen=True, slots=True)
class EdgeBound:
    increment: int
    remainder: int | None
    recorded_error: ModelErrorCode | None


@dataclass(frozen=True, slots=True)
class BoundPlan:
    edges: Mapping[tuple[str, ...], EdgeBound]

    @classmethod
    def compile(
        cls,
        episode: ToolEpisode,
        fixtures: ToolSearchFixtures,
        settings: ToolSearchSettings,
    ) -> BoundPlan:
        ceilings = {}
        for tool in episode.tools:
            if tool.name in settings.reward_tools:
                if tool.operation is not Operation.LOOKUP:
                    raise FormatError("branch-and-bound rewards require lookup tools")
                values = (
                    _bounded_score(value, f"reward lookup {tool.name!r}")
                    for value in tool.entries.values()
                )
                ceilings[tool.name] = max(0, max(values, default=0))
        subtree: dict[tuple[str, ...], int | None] = {}
        edges: dict[tuple[str, ...], EdgeBound] = {}
        for parent in sorted(fixtures.nodes, key=lambda item: (-len(item), item)):
            bounds: list[int] = []
            for candidate in fixtures.nodes[parent]:
                address = (*parent, candidate.id)
                reply, error = candidate.recorded()
                score = _bounded_score(candidate.score, f"score at {address!r}")
                if reply is not None:
                    score += sum(ceilings.get(call.name, 0) for call in reply.calls)
                may_continue = len(address) < episode.limits.model_turns and (
                    (reply is not None and reply.finish_reason is FinishReason.CALLS)
                    or (reply is None and episode.limits.model_retries > 0)
                )
                following = subtree.get(address) if may_continue else 0
                total = (
                    score + following
                    if following is not None and error not in _BINDING_ERRORS
                    else None
                )
                edges[address] = EdgeBound(score, total, error)
                if total is not None:
                    bounds.append(total)
            subtree[parent] = (
                max(bounds) if len(bounds) == len(fixtures.nodes[parent]) else None
            )
        return cls(MappingProxyType(edges))

    @property
    def fingerprint(self) -> str:
        return document_hash([
            {
                "path": list(path),
                "increment_upper_bound": bound.increment,
                "remaining_gain_upper_bound": bound.remainder,
            }
            for path, bound in sorted(self.edges.items())
        ])


def _bounded_score(value: object, where: str) -> int:
    scoped = f"branch-and-bound {where}"
    numeric = number(value, scoped)
    if not numeric.is_integer() or abs(numeric) > _MAX_SCORE_COMPONENT:
        raise FormatError(
            f"{scoped} must be an integer from {-_MAX_SCORE_COMPONENT} to {_MAX_SCORE_COMPONENT}"
        )
    return int(numeric)


@dataclass(frozen=True, slots=True)
class BoundBranch:
    path: tuple[str, ...]
    upper_bound: int | None
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "path": list(self.path),
            "upper_bound": self.upper_bound,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ToolSearchCertificate:
    plan_fingerprint: str
    status: str
    upper_bound: int | None
    gap: int | None
    open: tuple[BoundBranch, ...]
    pruned: tuple[BoundBranch, ...]

    @classmethod
    def establish(
        cls,
        plan: BoundPlan,
        incumbent: int | None,
        unresolved: list[BoundBranch],
        pruned: list[BoundBranch],
    ) -> ToolSearchCertificate:
        active = []
        for branch in unresolved:
            upper = branch.upper_bound
            if incumbent is not None and upper is not None and upper < incumbent:
                pruned.append(branch)
            else:
                active.append(branch)

        if any(item.upper_bound is None for item in active):
            status, upper = "unproved", None
        elif active:
            status = "bounded"
            upper = max(
                item.upper_bound for item in active if item.upper_bound is not None
            )
        elif incumbent is None:
            status, upper = "infeasible", None
        else:
            status, upper = "optimal", incumbent
        gap = upper - incumbent if upper is not None and incumbent is not None else None
        return cls(
            plan.fingerprint,
            status,
            upper,
            gap,
            tuple(sorted(active, key=lambda branch: branch.path)),
            tuple(sorted(pruned, key=lambda branch: branch.path)),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "bound_plan_sha256": self.plan_fingerprint,
            "status": self.status,
            "upper_bound": self.upper_bound,
            "absolute_gap": self.gap,
            "open": [item.to_dict() for item in self.open],
            "pruned": [item.to_dict() for item in self.pruned],
        }
