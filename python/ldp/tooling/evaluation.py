"""Run, rank, and independently replay bounded offline tool evaluations."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice

from ldp.experiment import ReplayMismatch
from ldp.formats import encode, fields
from ldp.values import FormatError, integer

from .episode import StopReason, ToolTranscript, verify_tool_episode
from .evaluation_data import (
    BASELINE,
    FIXTURE_BINDING_ERRORS,
    PromptSearchSettings,
    PromptVariant,
    ToolCase,
    ToolReplyCache,
    ToolSuite,
)
from .memory import document_hash
from .protocol import digest

__all__ = [
    "PromptSearchSettings",
    "ToolEvaluation",
    "ToolPromptSearch",
    "ToolReplyCache",
    "ToolSuite",
    "evaluate_tools",
    "search_tool_prompts",
    "verify_tool_evaluation",
    "verify_tool_prompt_search",
]

_EVALUATION_REPORT = "ldp.tool-evaluation.v2"
_SEARCH_REPORT = "ldp.tool-prompt-report.v2"
_MAX_REPORT_BYTES = 32 * 1024 * 1024 - 1
_MAX_EVALUATION_WORKERS = 16
_MAX_IN_FLIGHT_CASES = 64


@dataclass(frozen=True, slots=True)
class EvaluatedCase:
    case_fingerprint: str
    transcript: ToolTranscript
    matched: bool

    @classmethod
    def from_dict(cls, raw: object) -> EvaluatedCase:
        value = fields(
            raw, "evaluated case", required={"case_sha256", "trace", "matched"}
        )
        matched = value["matched"]
        if not isinstance(matched, bool):
            raise FormatError("evaluated case matched must be boolean")
        return cls(
            digest(value["case_sha256"], "case SHA-256"),
            ToolTranscript.from_dict(value["trace"]),
            matched,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "case_sha256": self.case_fingerprint,
            "trace": self.transcript.to_dict(),
            "matched": self.matched,
        }


@dataclass(frozen=True, slots=True)
class ToolMetrics:
    cases: int
    matches: int
    completed: int
    model_turns: int
    model_errors: int
    tool_calls: int
    tool_errors: int
    stop_reasons: tuple[tuple[str, int], ...]

    @classmethod
    def measure(cls, records: tuple[EvaluatedCase, ...]) -> ToolMetrics:
        stops: Counter[str] = Counter()
        matches = model_turns = model_errors = calls = tool_errors = 0
        for record in records:
            trace = record.transcript
            stops[trace.stop_reason.value] += 1
            matches += record.matched
            model_turns += len(trace.attempts)
            for attempt in trace.attempts:
                model_errors += attempt.error is not None
                calls += len(attempt.tool_results)
                tool_errors += sum(
                    result.error is not None for result in attempt.tool_results
                )
        return cls(
            len(records),
            matches,
            stops[StopReason.COMPLETED],
            model_turns,
            model_errors,
            calls,
            tool_errors,
            tuple(sorted(stops.items())),
        )

    def rank(self) -> tuple[int, ...]:
        return (
            self.matches,
            self.completed,
            -self.model_errors,
            -self.tool_errors,
            -self.model_turns,
            -self.tool_calls,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "cases": self.cases,
            "matches": self.matches,
            "completed": self.completed,
            "accuracy": self.matches / self.cases,
            "model_turns": self.model_turns,
            "model_errors": self.model_errors,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "stop_reasons": dict(self.stop_reasons),
        }


@dataclass(frozen=True, slots=True)
class ToolEvaluation:
    suite_id: str
    suite_fingerprint: str
    cache_fingerprint: str
    prompt: PromptVariant
    records: tuple[EvaluatedCase, ...]

    @property
    def metrics(self) -> ToolMetrics:
        return ToolMetrics.measure(self.records)

    def summary(self) -> dict[str, object]:
        return {
            "suite": self.suite_id,
            "suite_sha256": self.suite_fingerprint,
            "prompt": self.prompt.id,
            **self.metrics.to_dict(),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _EVALUATION_REPORT,
            "suite": self.suite_id,
            "suite_sha256": self.suite_fingerprint,
            "cache_sha256": self.cache_fingerprint,
            "prompt": self.prompt.to_dict(),
            "metrics": self.metrics.to_dict(),
            "cases": [item.to_dict() for item in self.records],
        }


def _matched(case: ToolCase, trace: ToolTranscript) -> bool:
    if trace.stop_reason is not StopReason.COMPLETED or not trace.attempts:
        return False
    final = trace.attempts[-1].reply
    if final is None or final.content != case.expected_final:
        return False
    if case.expected_tools is None:
        return True
    actual = []
    for attempt in trace.attempts:
        if attempt.reply is not None:
            for call, result in zip(
                attempt.reply.calls, attempt.tool_results, strict=False
            ):
                if result.error is not None:
                    return False
                actual.append(call.name)
    return tuple(actual) == case.expected_tools


class _EvaluationRun:
    def __init__(
        self, fixtures: ToolReplyCache, *, workers: int, max_in_flight: int | None
    ):
        self.fixtures = fixtures
        self.workers = integer(
            workers, "evaluation workers", 1, _MAX_EVALUATION_WORKERS
        )
        self.max_in_flight = (
            self.workers
            if max_in_flight is None
            else integer(
                max_in_flight,
                "evaluation max_in_flight",
                self.workers,
                _MAX_IN_FLIGHT_CASES,
            )
        )
        self.traces: dict[str, ToolTranscript] = {}
        self.evidence_bytes = 0

    def _record(self, case: ToolCase, trace: ToolTranscript) -> EvaluatedCase:
        record = EvaluatedCase(case.fingerprint, trace, _matched(case, trace))
        self.evidence_bytes += len(encode(record.to_dict()))
        if self.evidence_bytes > _MAX_REPORT_BYTES:
            raise FormatError(f"evaluation report exceeds {_MAX_REPORT_BYTES:,} bytes")
        return record

    def _serial(
        self, jobs: Iterator[tuple[ToolCase, PromptVariant]]
    ) -> Iterator[EvaluatedCase]:
        for case, prompt in jobs:
            episode = prompt.apply(case.episode)
            key = episode.fingerprint
            if key not in self.traces:
                self.traces[key] = self.fixtures.play(episode)
            yield self._record(case, self.traces[key])

    def _concurrent(
        self, jobs: Iterator[tuple[ToolCase, PromptVariant]]
    ) -> tuple[EvaluatedCase, ...]:
        executor = ThreadPoolExecutor(max_workers=self.workers)
        scheduled: deque[tuple[ToolCase, str | FormatError]] = deque()
        pending: dict[str, Future[ToolTranscript]] = {}
        records = []

        def submit(case: ToolCase, prompt: PromptVariant) -> None:
            try:
                episode = prompt.apply(case.episode)
                key = episode.fingerprint
            except FormatError as error:
                scheduled.append((case, error))
                return
            if key not in self.traces and key not in pending:
                pending[key] = executor.submit(self.fixtures.play, episode)
            scheduled.append((case, key))

        try:
            for job in islice(jobs, self.max_in_flight):
                submit(*job)
            while scheduled:
                case, key = scheduled.popleft()
                if isinstance(key, FormatError):
                    raise key
                if key not in self.traces:
                    self.traces[key] = pending.pop(key).result()
                records.append(self._record(case, self.traces[key]))
                if (next_job := next(jobs, None)) is not None:
                    submit(*next_job)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        return tuple(records)

    def records(
        self, jobs: Iterator[tuple[ToolCase, PromptVariant]]
    ) -> Iterator[EvaluatedCase]:
        return self._serial(jobs) if self.workers == 1 else iter(self._concurrent(jobs))

    def evaluate(
        self, suite: ToolSuite, prompts: tuple[PromptVariant, ...]
    ) -> tuple[ToolEvaluation, ...]:
        records = self.records(
            (case, prompt) for prompt in prompts for case in suite.cases
        )
        suite_fingerprint = suite.fingerprint
        return tuple(
            ToolEvaluation(
                suite.id,
                suite_fingerprint,
                self.fixtures.fingerprint,
                prompt,
                tuple(islice(records, len(suite.cases))),
            )
            for prompt in prompts
        )


def _check_report_size(document: dict[str, object]) -> None:
    if len(encode(document)) > _MAX_REPORT_BYTES:
        raise FormatError(f"evaluation report exceeds {_MAX_REPORT_BYTES:,} bytes")


def evaluate_tools(
    suite: ToolSuite,
    fixtures: ToolReplyCache,
    *,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> ToolEvaluation:
    """Evaluate all cases with their original instructions and recorded replies."""
    run = _EvaluationRun(fixtures, workers=workers, max_in_flight=max_in_flight)
    (report,) = run.evaluate(suite, (BASELINE,))
    _check_report_size(report.to_dict())
    return report


def _verify_case(
    case: ToolCase,
    prompt: PromptVariant,
    raw: object,
    fixtures: ToolReplyCache | None,
) -> EvaluatedCase:
    record = EvaluatedCase.from_dict(raw)
    trace = record.transcript
    episode = prompt.apply(case.episode)
    if record.case_fingerprint != case.fingerprint or trace.memory is not None:
        raise ReplayMismatch(f"tool evaluation case binding differs for {episode.id!r}")
    try:
        verify_tool_episode(episode, trace)
    except ReplayMismatch as error:
        raise ReplayMismatch(f"tool evaluation case {episode.id!r}: {error}") from error
    if record.matched != _matched(case, trace):
        raise ReplayMismatch(f"tool evaluation score differs for case {episode.id!r}")
    if any(attempt.error in FIXTURE_BINDING_ERRORS for attempt in trace.attempts):
        raise ReplayMismatch(
            f"tool evaluation contains a fixture binding error for case {episode.id!r}"
        )
    if fixtures is not None and encode(trace.to_dict()) != encode(
        fixtures.play(episode).to_dict()
    ):
        raise ReplayMismatch(f"cached model replies differ for case {episode.id!r}")
    return record


def _verify_evaluation(
    suite: ToolSuite,
    prompt: PromptVariant,
    raw: object,
    fixtures: ToolReplyCache | None,
) -> ToolEvaluation:
    value = fields(
        raw,
        "tool evaluation report",
        required={
            "schema",
            "suite",
            "suite_sha256",
            "cache_sha256",
            "prompt",
            "metrics",
            "cases",
        },
    )
    if value["schema"] != _EVALUATION_REPORT:
        raise FormatError(f"tool evaluation schema must be {_EVALUATION_REPORT!r}")
    if value["suite"] != suite.id or value["suite_sha256"] != suite.fingerprint:
        raise ReplayMismatch("tool evaluation suite identity differs")
    if encode(value["prompt"]) != encode(prompt.to_dict()):
        raise ReplayMismatch("tool evaluation prompt identity differs")
    cache = digest(value["cache_sha256"], "reply cache SHA-256")
    if fixtures is not None and cache != fixtures.fingerprint:
        raise ReplayMismatch("tool reply cache identity differs")
    raw_cases = value["cases"]
    if not isinstance(raw_cases, list) or len(raw_cases) != len(suite.cases):
        raise ReplayMismatch("tool evaluation case count differs")
    records = tuple(
        _verify_case(case, prompt, raw_case, fixtures)
        for case, raw_case in zip(suite.cases, raw_cases, strict=True)
    )
    replayed = ToolEvaluation(suite.id, suite.fingerprint, cache, prompt, records)
    if encode(value["metrics"]) != encode(replayed.metrics.to_dict()):
        raise ReplayMismatch("tool evaluation metrics differ")
    return replayed


def verify_tool_evaluation(
    suite: ToolSuite,
    raw_report: object,
    *,
    fixtures: ToolReplyCache | None = None,
) -> ToolEvaluation:
    """Recompute case outcomes and metrics, optionally cross-checking the reply cache."""
    replayed = _verify_evaluation(suite, BASELINE, raw_report, fixtures)
    _check_report_size(replayed.to_dict())
    return replayed


@dataclass(frozen=True, slots=True)
class ToolPromptSearch:
    settings_fingerprint: str
    cache_fingerprint: str
    training: tuple[ToolEvaluation, ...]
    heldout: tuple[ToolEvaluation, ...]
    selected_id: str
    reserved_model_turns: int
    reserved_tool_calls: int

    def summary(self) -> dict[str, object]:
        selected = next(
            report for report in self.training if report.prompt.id == self.selected_id
        )
        reports = (*self.training, *self.heldout)
        metrics = [report.metrics for report in reports]
        return {
            "selected": self.selected_id,
            "training_baseline": self.training[0].metrics.to_dict(),
            "training_selected": selected.metrics.to_dict(),
            "heldout_baseline": self.heldout[0].metrics.to_dict(),
            "heldout_selected": self.heldout[-1].metrics.to_dict(),
            "reserved_model_turns": self.reserved_model_turns,
            "reserved_tool_calls": self.reserved_tool_calls,
            "model_turns": sum(item.model_turns for item in metrics),
            "tool_calls": sum(item.tool_calls for item in metrics),
            "unique_recorded_episodes": len({
                item.transcript.episode_fingerprint
                for report in reports
                for item in report.records
            }),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SEARCH_REPORT,
            "settings_sha256": self.settings_fingerprint,
            "cache_sha256": self.cache_fingerprint,
            "summary": self.summary(),
            "training": [item.to_dict() for item in self.training],
            "heldout": [item.to_dict() for item in self.heldout],
        }


def _validate_tool_split(training: ToolSuite, holdout: ToolSuite) -> None:
    ids = {case.episode.id for case in training.cases}
    inputs = {case.user_input for case in training.cases}
    if any(
        case.episode.id in ids or case.user_input in inputs for case in holdout.cases
    ):
        raise FormatError(
            "training and held-out tool cases must have distinct IDs and normalized user inputs"
        )


def _reserve(
    settings: PromptSearchSettings, training: ToolSuite, holdout: ToolSuite
) -> tuple[int, int]:
    _validate_tool_split(training, holdout)
    development_runs = len(settings.candidates) + 1
    model_turns = development_runs * sum(
        case.episode.limits.model_turns for case in training.cases
    ) + 2 * sum(case.episode.limits.model_turns for case in holdout.cases)
    tool_calls = development_runs * sum(
        case.episode.limits.tool_calls for case in training.cases
    ) + 2 * sum(case.episode.limits.tool_calls for case in holdout.cases)
    if (
        model_turns > settings.model_turn_budget
        or tool_calls > settings.tool_call_budget
    ):
        raise FormatError(
            f"prompt search reserves {model_turns} model turns and {tool_calls} tool calls beyond the declared budget"
        )
    return model_turns, tool_calls


def _winner(trials: tuple[ToolEvaluation, ...]) -> PromptVariant:
    return max(trials, key=lambda trial: trial.metrics.rank()).prompt


def _heldout_prompts(selected: PromptVariant) -> tuple[PromptVariant, ...]:
    return (BASELINE,) if selected == BASELINE else (BASELINE, selected)


def search_tool_prompts(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    *,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> ToolPromptSearch:
    """Select by training results and evaluate only the frozen prompts on holdout."""
    return _run_prompt_search(
        settings,
        training,
        holdout,
        fixtures,
        choose=_winner,
        workers=workers,
        max_in_flight=max_in_flight,
    )


def _run_prompt_search(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    *,
    choose: Callable[[tuple[ToolEvaluation, ...]], PromptVariant],
    workers: int,
    max_in_flight: int | None,
) -> ToolPromptSearch:
    reservation = _reserve(settings, training, holdout)
    run = _EvaluationRun(fixtures, workers=workers, max_in_flight=max_in_flight)
    trials = run.evaluate(training, (BASELINE, *settings.candidates))
    selected = choose(trials)
    heldout = run.evaluate(holdout, _heldout_prompts(selected))
    report = ToolPromptSearch(
        settings.fingerprint,
        fixtures.fingerprint,
        trials,
        heldout,
        selected.id,
        *reservation,
    )
    _check_report_size(report.to_dict())
    return report


def verify_tool_prompt_search(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    raw_report: object,
    *,
    fixtures: ToolReplyCache | None = None,
) -> ToolPromptSearch:
    """Recompute training ranks and verify the frozen evaluations on holdout."""
    reservation = _reserve(settings, training, holdout)
    value = fields(
        raw_report,
        "prompt search report",
        required={
            "schema",
            "settings_sha256",
            "cache_sha256",
            "summary",
            "training",
            "heldout",
        },
    )
    if value["schema"] != _SEARCH_REPORT:
        raise FormatError(f"prompt search report schema must be {_SEARCH_REPORT!r}")
    if value["settings_sha256"] != settings.fingerprint:
        raise ReplayMismatch("prompt search settings identity differs")
    cache = digest(value["cache_sha256"], "reply cache SHA-256")
    variants = (BASELINE, *settings.candidates)
    raw_training = value["training"]
    if not isinstance(raw_training, list) or len(raw_training) != len(variants):
        raise ReplayMismatch("prompt search training report count differs")
    trials = tuple(
        _verify_evaluation(training, prompt, raw, fixtures)
        for prompt, raw in zip(variants, raw_training, strict=True)
    )
    selected = _winner(trials)
    frozen = _heldout_prompts(selected)
    raw_holdout = value["heldout"]
    if not isinstance(raw_holdout, list) or len(raw_holdout) != len(frozen):
        raise ReplayMismatch("prompt search held-out report count differs")
    heldout = tuple(
        _verify_evaluation(holdout, prompt, raw, fixtures)
        for prompt, raw in zip(frozen, raw_holdout, strict=True)
    )
    traces: dict[str, str] = {}
    for report in (*trials, *heldout):
        if report.cache_fingerprint != cache:
            raise ReplayMismatch("prompt search reply cache bindings differ")
        for record in report.records:
            trace = record.transcript
            fingerprint = document_hash(trace.to_dict())
            if traces.setdefault(trace.episode_fingerprint, fingerprint) != fingerprint:
                raise ReplayMismatch(
                    "reused episode transcript differs between prompt trials"
                )
    replayed = ToolPromptSearch(
        settings.fingerprint, cache, trials, heldout, selected.id, *reservation
    )
    if encode(value["summary"]) != encode(replayed.summary()):
        raise ReplayMismatch("prompt search results or selected prompt differ")
    _check_report_size(replayed.to_dict())
    return replayed
