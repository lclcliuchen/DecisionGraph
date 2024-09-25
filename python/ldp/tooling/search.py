"""Beam search over typed offline replies and side-effect-free local tools."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from ldp.experiment import ReplayMismatch
from ldp.formats import encode
from ldp.values import FormatError, number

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
from .protocol import MAX_REQUEST_BYTES, FinishReason, ModelRequest
from .search_data import SearchCandidate, ToolSearchFixtures, ToolSearchSettings
from .tools import ToolResult

_REPORT_SCHEMA = "ldp.tool-search-report.v2"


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

    def summary(self) -> dict[str, object]:
        return {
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

    def to_dict(self) -> dict[str, object]:
        return {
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


class _BeamSearch:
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

    def run(self) -> ToolSearchReport:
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
            self._stop_reason(),
            best.path if best is not None else None,
            best.score if best is not None else None,
            transcript,
        )

    def _stop_reason(self) -> str:
        if self.budget_hit:
            return BranchStop.EXPANSION_BUDGET
        return "frontier_exhausted" if self.best is not None else "no_completed_branch"


def search_tool_episode(
    episode: ToolEpisode, fixtures: ToolSearchFixtures, settings: ToolSearchSettings
) -> ToolSearchReport:
    """Run breadth-first beam search without contacting a model or external tool."""
    return _BeamSearch(episode, fixtures, settings).run()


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
