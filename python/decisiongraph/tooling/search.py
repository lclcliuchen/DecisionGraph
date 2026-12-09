"""Search over typed offline replies and side-effect-free local tools."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from heapq import heappop, heappush

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import encode
from decisiongraph.values import FormatError, number

from .episode import (
    ModelAttempt,
    StopReason,
    ToolEpisode,
    ToolTranscript,
    _execute_calls,
    _reply,
    _request_fields,
    _terminal,
)
from .protocol import MAX_REQUEST_BYTES, FinishReason, ModelErrorCode, ModelRequest
from .search_bounds import BoundBranch, BoundPlan, ToolSearchCertificate
from .search_data import SearchCandidate, ToolSearchFixtures, ToolSearchSettings
from .tools import ToolResult

_REPORT_SCHEMA = "decisiongraph.tool-search-report.v2"
_BOUNDED_REPORT_SCHEMA = "decisiongraph.tool-search-report.v3"


class BranchStop(StrEnum):
    MISSING_FIXTURE = "missing_fixture"
    SEARCH_TOOL_BUDGET = "search_tool_call_budget"
    EXPANSION_BUDGET = "expansion_budget"
    INVALID_SCORE = "invalid_score"


@dataclass(frozen=True, slots=True)
class SearchStep:
    path: tuple[str, ...]
    attempt: ModelAttempt
    candidate_score: float
    tool_reward: float | None
    score: float | None
    stop_reason: StopReason | BranchStop | None

    def to_dict(self) -> dict[str, object]:
        return {
            "path": list(self.path),
            "attempt": self.attempt.to_dict(),
            "candidate_score": self.candidate_score,
            "tool_reward": self.tool_reward,
            "score": self.score,
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True, slots=True)
class _Closure:
    path: tuple[str, ...]
    reason: StopReason | BranchStop

    def to_dict(self) -> dict[str, object]:
        return {"path": list(self.path), "stop_reason": self.reason}


@dataclass(frozen=True, slots=True)
class SearchRound:
    retained: tuple[tuple[str, ...], ...]
    pruned: tuple[tuple[str, ...], ...]
    closed: tuple[_Closure, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "retained": [list(path) for path in self.retained],
            "pruned": [list(path) for path in self.pruned],
            "closed": [item.to_dict() for item in self.closed],
        }


@dataclass(frozen=True, slots=True)
class ToolSearchReport:
    episode_fingerprint: str
    fixture_fingerprint: str
    settings: ToolSearchSettings
    steps: tuple[SearchStep, ...]
    rounds: tuple[SearchRound, ...]
    stop_reason: str
    selected_path: tuple[str, ...] | None
    selected_score: float | None
    selected: ToolTranscript | None
    certificate: ToolSearchCertificate | None = None

    def summary(self) -> dict[str, object]:
        summary: dict[str, object] = {
            "expanded": len(self.steps),
            "tool_calls": sum(len(step.attempt.tool_results) for step in self.steps),
            "stop_reason": self.stop_reason,
            "selected_path": list(self.selected_path)
            if self.selected_path is not None
            else None,
            "selected_score": self.selected_score,
            "final_text": self.selected.summary()["final_text"]
            if self.selected
            else None,
        }
        if self.certificate is not None:
            summary.update({
                "certificate_status": self.certificate.status,
                "score_upper_bound": self.certificate.upper_bound,
                "absolute_gap": self.certificate.gap,
            })
        return summary

    def to_dict(self) -> dict[str, object]:
        report: dict[str, object] = {
            "schema": _REPORT_SCHEMA,
            "episode_sha256": self.episode_fingerprint,
            "fixtures_sha256": self.fixture_fingerprint,
            "settings_sha256": self.settings.fingerprint,
            "settings": self.settings.to_dict(),
            "steps": [item.to_dict() for item in self.steps],
            "rounds": [item.to_dict() for item in self.rounds],
            "selected": self.selected.to_dict() if self.selected else None,
            **self.summary(),
        }
        if self.certificate is not None:
            report["schema"] = _BOUNDED_REPORT_SCHEMA
            report["certificate"] = self.certificate.to_dict()
        return report


@dataclass(frozen=True, slots=True)
class _Branch:
    path: tuple[str, ...] = ()
    attempts: tuple[ModelAttempt, ...] = ()
    score: float = 0.0

    def ranking(self) -> tuple[float, tuple[str, ...]]:
        return -self.score, self.path

    def request(self, episode: ToolEpisode) -> ModelRequest:
        messages = [message.to_dict() for message in episode.messages]
        for attempt in self.attempts:
            if attempt.reply is not None:
                messages.append(attempt.reply.message())
                messages.extend(result.message() for result in attempt.tool_results)
        return ModelRequest(encode(_request_fields(episode, messages)).encode("ascii"))

    @property
    def results(self) -> tuple[ToolResult, ...]:
        return tuple(
            result for attempt in self.attempts for result in attempt.tool_results
        )


@dataclass(frozen=True, slots=True)
class _Outcome:
    attempt: ModelAttempt
    reason: StopReason | BranchStop | None = None


class _ToolSearchRun:
    def __init__(
        self,
        episode: ToolEpisode,
        fixtures: ToolSearchFixtures,
        settings: ToolSearchSettings,
    ):
        self.episode = episode
        self.fixtures = fixtures
        self.settings = settings
        self.registry = {tool.name: tool for tool in episode.tools}
        self.reward_tools = frozenset(settings.reward_tools)
        if unknown := self.reward_tools.difference(self.registry):
            raise FormatError(
                f"reward tools must be declared by the episode: {', '.join(sorted(unknown))}"
            )
        self.steps: list[SearchStep] = []
        self.rounds: list[SearchRound] = []
        self.calls = 0
        self.budget_hit = False
        self.best: _Branch | None = None

    def _try_candidate(
        self, branch: _Branch, request: ModelRequest, candidate: SearchCandidate
    ) -> _Outcome:
        earlier_results = branch.results
        call_ids = {result.call_id for result in earlier_results}
        reply, error = _reply(candidate.transport(), request, call_ids)
        limits = self.episode.limits
        if reply is None:
            retries_used = sum(attempt.error is not None for attempt in branch.attempts)
            return _Outcome(
                ModelAttempt(request.fingerprint, None, error),
                StopReason.MODEL_ERRORS
                if retries_used >= limits.model_retries
                else None,
            )
        attempt = ModelAttempt(request.fingerprint, reply, None)
        if reply.finish_reason is not FinishReason.CALLS:
            return _Outcome(attempt, _terminal(reply))
        if len(reply.calls) > limits.tool_calls - len(earlier_results):
            return _Outcome(attempt, StopReason.TOOL_CALLS)
        if len(reply.calls) > self.settings.max_tool_calls - self.calls:
            return _Outcome(attempt, BranchStop.SEARCH_TOOL_BUDGET)

        errors_left = limits.tool_errors - sum(
            result.error is not None for result in earlier_results
        )
        results, errors = _execute_calls(reply, self.registry, errors_left)
        self.calls += len(results)
        return _Outcome(
            ModelAttempt(request.fingerprint, reply, None, results),
            StopReason.TOOL_ERRORS if errors >= errors_left else None,
        )

    def _score(
        self, attempt: ModelAttempt, score: float, increment: float
    ) -> tuple[float, float]:
        rewards = []
        if attempt.reply is not None:
            for call, result in zip(
                attempt.reply.calls, attempt.tool_results, strict=False
            ):
                if result.error is None and call.name in self.reward_tools:
                    rewards.append(number(result.value, "scored tool observation"))
        reward = math.fsum(rewards)
        return reward, math.fsum((score, increment, reward))

    def _visit(
        self, branch: _Branch, request: ModelRequest, candidate: SearchCandidate
    ) -> _Branch | None:
        path = (*branch.path, candidate.id)
        outcome = self._try_candidate(branch, request, candidate)
        try:
            reward, score = self._score(outcome.attempt, branch.score, candidate.score)
        except (ValueError, OverflowError):
            self.steps.append(
                SearchStep(
                    path,
                    outcome.attempt,
                    candidate.score,
                    None,
                    None,
                    BranchStop.INVALID_SCORE,
                )
            )
            return None
        reason = outcome.reason
        if reason is None and len(path) == self.episode.limits.model_turns:
            reason = StopReason.MODEL_TURNS
        self.steps.append(
            SearchStep(path, outcome.attempt, candidate.score, reward, score, reason)
        )
        child = _Branch(path, (*branch.attempts, outcome.attempt), score)
        if reason is StopReason.COMPLETED and (
            self.best is None or child.ranking() < self.best.ranking()
        ):
            self.best = child
        return child if reason is None else None

    def _expand(self, branch: _Branch, closed: list[_Closure]) -> list[_Branch]:
        candidates = self.fixtures.nodes.get(branch.path)
        if candidates is None:
            closed.append(_Closure(branch.path, BranchStop.MISSING_FIXTURE))
            return []
        request = branch.request(self.episode)
        if len(request.payload) > MAX_REQUEST_BYTES:
            closed.append(_Closure(branch.path, StopReason.REQUEST_LIMIT))
            return []
        following = []
        for candidate in candidates:
            if len(self.steps) == self.settings.max_expansions:
                self.budget_hit = True
                closed.append(_Closure(branch.path, BranchStop.EXPANSION_BUDGET))
                break
            if child := self._visit(branch, request, candidate):
                following.append(child)
        return following

    def run_beam(self) -> ToolSearchReport:
        frontier = [_Branch()]
        while frontier:
            closed: list[_Closure] = []
            following = sorted(
                (
                    child
                    for parent in frontier
                    for child in self._expand(parent, closed)
                ),
                key=_Branch.ranking,
            )
            frontier = following[: self.settings.beam_width]
            self.rounds.append(
                SearchRound(
                    tuple(child.path for child in frontier),
                    tuple(
                        child.path for child in following[self.settings.beam_width :]
                    ),
                    tuple(closed),
                )
            )
        return self.report()

    def report(
        self, certificate: ToolSearchCertificate | None = None
    ) -> ToolSearchReport:
        best = self.best
        transcript = (
            ToolTranscript(
                self.episode.id,
                self.episode.fingerprint,
                StopReason.COMPLETED,
                best.attempts,
            )
            if best is not None
            else None
        )
        return ToolSearchReport(
            self.episode.fingerprint,
            self.fixtures.fingerprint,
            self.settings,
            tuple(self.steps),
            tuple(self.rounds),
            self._stop_reason(certificate),
            best.path if best is not None else None,
            best.score if best is not None else None,
            transcript,
            certificate,
        )

    def _stop_reason(self, certificate: ToolSearchCertificate | None) -> str:
        if self.budget_hit:
            return BranchStop.EXPANSION_BUDGET
        if certificate is not None:
            if any(
                item.reason == BranchStop.SEARCH_TOOL_BUDGET
                for item in certificate.open
            ):
                return BranchStop.SEARCH_TOOL_BUDGET
            if certificate.status == "unproved":
                return "incomplete_search"
        return "frontier_exhausted" if self.best is not None else "no_completed_branch"


@dataclass(frozen=True, slots=True)
class _Expansion:
    parent: _Branch
    request: ModelRequest
    candidate: SearchCandidate
    upper: int | None

    @property
    def path(self) -> tuple[str, ...]:
        return (*self.parent.path, self.candidate.id)


def _invalid_fixture(step: SearchStep, expected: ModelErrorCode | None) -> bool:
    actual = step.attempt.error
    return actual in {ModelErrorCode.FIXTURE_REQUEST, ModelErrorCode.FIXTURE_END} or (
        actual is not None and actual != expected
    )


class _BoundSearch:
    def __init__(self, run: _ToolSearchRun):
        self.run = run
        self.plan = BoundPlan.compile(run.episode, run.fixtures, run.settings)
        self.queue: list[tuple[bool, int, tuple[str, ...], _Expansion]] = []
        self.unresolved: list[BoundBranch] = []
        self.pruned: list[BoundBranch] = []

    def _schedule(self, branch: _Branch) -> None:
        candidates = self.run.fixtures.nodes.get(branch.path)
        if candidates is None:
            self.unresolved.append(
                BoundBranch(branch.path, None, BranchStop.MISSING_FIXTURE)
            )
            return
        request = branch.request(self.run.episode)
        if len(request.payload) > MAX_REQUEST_BYTES:
            self.run.rounds.append(
                SearchRound((), (), (_Closure(branch.path, StopReason.REQUEST_LIMIT),))
            )
            return
        for candidate in candidates:
            bound = self.plan.edges[*branch.path, candidate.id].remainder
            upper = int(branch.score) + bound if bound is not None else None
            expansion = _Expansion(branch, request, candidate, upper)
            # Finite bounds first help establish an incumbent even when an
            # incomplete branch gives no defensible priority.
            heappush(
                self.queue, (upper is None, -(upper or 0), expansion.path, expansion)
            )

    def _expand(self, expansion: _Expansion) -> None:
        child = self.run._visit(
            expansion.parent, expansion.request, expansion.candidate
        )
        step = self.run.steps[-1]
        bound = self.plan.edges[expansion.path]
        if (
            _invalid_fixture(step, bound.recorded_error)
            or step.stop_reason is BranchStop.INVALID_SCORE
        ):
            self.unresolved.append(
                BoundBranch(expansion.path, None, "invalid_fixture_or_score")
            )
            return
        if step.stop_reason is BranchStop.SEARCH_TOOL_BUDGET:
            self.unresolved.append(
                BoundBranch(
                    expansion.path, expansion.upper, BranchStop.SEARCH_TOOL_BUDGET
                )
            )
            return
        if step.score is None or step.score - expansion.parent.score > bound.increment:
            raise FormatError("tool search score exceeds its verified edge bound")
        if child is not None:
            self._schedule(child)

    def search(self) -> ToolSearchReport:
        self._schedule(_Branch())
        while self.queue:
            _, _, path, expansion = heappop(self.queue)
            incumbent = self.run.best
            if (
                incumbent is not None
                and expansion.upper is not None
                and expansion.upper < incumbent.score
            ):
                self.pruned.append(BoundBranch(path, expansion.upper, "dominated"))
            elif len(self.run.steps) == self.run.settings.max_expansions:
                self.run.budget_hit = True
                self.unresolved.append(
                    BoundBranch(path, expansion.upper, BranchStop.EXPANSION_BUDGET)
                )
            else:
                self._expand(expansion)
        best = self.run.best
        certificate = ToolSearchCertificate.establish(
            self.plan,
            int(best.score) if best is not None else None,
            self.unresolved,
            self.pruned,
        )
        return self.run.report(certificate)


def search_tool_episode(
    episode: ToolEpisode, fixtures: ToolSearchFixtures, settings: ToolSearchSettings
) -> ToolSearchReport:
    """Search captured branches without contacting a model or external tool."""
    run = _ToolSearchRun(episode, fixtures, settings)
    return (
        _BoundSearch(run).search()
        if settings.strategy == "branch_and_bound"
        else run.run_beam()
    )


def verify_tool_search(
    episode: ToolEpisode,
    fixtures: ToolSearchFixtures,
    settings: ToolSearchSettings,
    raw_report: object,
) -> ToolSearchReport:
    """Regenerate speculative attempts, local observations, and the same winner."""
    report = search_tool_episode(episode, fixtures, settings)
    try:
        recorded = encode(raw_report)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatch(
            "tool search report is not a finite JSON document"
        ) from error
    if recorded != encode(report.to_dict()):
        raise ReplayMismatch("tool search report differs from deterministic replay")
    return report
