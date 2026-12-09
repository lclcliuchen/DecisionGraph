"""Resume offline prompt search from a verified case prefix."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import product

from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.formats import document_hash, encode, fields
from decisiongraph.values import FormatError, integer

from .evaluation import (
    EvaluatedCase,
    ToolEvaluation,
    ToolPromptSearch,
    _check_report_size,
    _EvaluationRun,
    _heldout_prompts,
    _reserve,
    _verify_case,
    _winner,
)
from .evaluation_data import (
    BASELINE,
    MAX_CANDIDATES,
    MAX_CASES,
    PromptSearchSettings,
    PromptVariant,
    ToolReplyCache,
    ToolSuite,
)
from .prompt_objective import (
    ToolPromptOptimization,
    _prompt_optimization_report,
    _rank_prompt_trials,
)
from .protocol import digest, token
from .tool_objective import _ObjectiveScorer

_SCHEMA = "decisiongraph.tool-prompt-search-checkpoint.v2"
_OBJECTIVE_SCHEMA = "decisiongraph.tool-prompt-optimization-checkpoint.v2"
_MAX_TRAINING_CASES = (MAX_CANDIDATES + 1) * MAX_CASES
_MAX_EVALUATED_CASES = _MAX_TRAINING_CASES + 2 * MAX_CASES


@dataclass(frozen=True, slots=True)
class ToolPromptSearchCheckpoint:
    """An ordered case prefix with the training choice locked before holdout."""

    binding_fingerprint: str
    training_cases: int
    holdout_cases: int
    selected_id: str | None
    records: tuple[EvaluatedCase, ...]
    graph_fingerprint: str | None = None

    def __post_init__(self) -> None:
        integer(
            self.training_cases, "checkpoint training cases", 2, _MAX_TRAINING_CASES
        )
        integer(self.holdout_cases, "checkpoint holdout cases", 1, MAX_CASES)
        total = self.total_cases
        if total is None:
            if len(self.records) >= self.training_cases:
                raise FormatError(
                    "checkpoint must freeze the choice at the training boundary"
                )
        elif not self.training_cases <= len(self.records) <= total:
            raise FormatError("checkpoint contains an invalid holdout prefix")

    @property
    def total_cases(self) -> int | None:
        if self.selected_id is None:
            return None
        heldout_trials = 1 if self.selected_id == BASELINE.id else 2
        return self.training_cases + heldout_trials * self.holdout_cases

    @property
    def complete(self) -> bool:
        return self.total_cases == len(self.records)

    def summary(self) -> dict[str, object]:
        return self._with_graph({
            "binding_sha256": self.binding_fingerprint,
            "completed_training_cases": min(self.training_cases, len(self.records)),
            "training_cases": self.training_cases,
            "selected": self.selected_id,
            "completed_holdout_cases": max(0, len(self.records) - self.training_cases),
            "total_cases": self.total_cases,
            "complete": self.complete,
        })

    def to_dict(self) -> dict[str, object]:
        return self._with_graph({
            "schema": _SCHEMA if self.graph_fingerprint is None else _OBJECTIVE_SCHEMA,
            "binding_sha256": self.binding_fingerprint,
            "training_cases": self.training_cases,
            "holdout_cases": self.holdout_cases,
            "selected": self.selected_id,
            "cases": [record.to_dict() for record in self.records],
        })

    def _with_graph(self, document: dict[str, object]) -> dict[str, object]:
        if self.graph_fingerprint is not None:
            document["graph_sha256"] = self.graph_fingerprint
        return document

    @classmethod
    def from_dict(cls, raw: object) -> ToolPromptSearchCheckpoint:
        document = fields(
            raw,
            "prompt search checkpoint",
            required={
                "schema",
                "binding_sha256",
                "training_cases",
                "holdout_cases",
                "selected",
                "cases",
            },
            optional={"graph_sha256"},
        )
        graph = None
        if document["schema"] == _OBJECTIVE_SCHEMA:
            graph = digest(
                document.get("graph_sha256"), "prompt objective graph SHA-256"
            )
        elif document["schema"] != _SCHEMA or "graph_sha256" in document:
            raise FormatError(
                f"prompt search checkpoint schema must match {_SCHEMA!r} or {_OBJECTIVE_SCHEMA!r}"
            )
        records = document["cases"]
        if not isinstance(records, list) or len(records) > _MAX_EVALUATED_CASES:
            raise FormatError(
                "prompt search checkpoint must contain a bounded case prefix"
            )
        _check_report_size(document)
        selected = document["selected"]
        return cls(
            digest(
                document["binding_sha256"], "prompt search checkpoint binding SHA-256"
            ),
            integer(
                document["training_cases"],
                "checkpoint training cases",
                2,
                _MAX_TRAINING_CASES,
            ),
            integer(
                document["holdout_cases"], "checkpoint holdout cases", 1, MAX_CASES
            ),
            None if selected is None else token(selected, "checkpoint selected prompt"),
            tuple(EvaluatedCase.from_dict(record) for record in records),
            graph,
        )


@dataclass(frozen=True, slots=True)
class _PromptSearchPlan:
    settings: PromptSearchSettings
    training: ToolSuite
    holdout: ToolSuite
    fixtures: ToolReplyCache
    objective: DecisionGraph | None = None

    def __post_init__(self) -> None:
        if self.objective is not None:
            _ObjectiveScorer(self.objective, "prompt")

    @property
    def graph_fingerprint(self) -> str | None:
        return self.objective.fingerprint if self.objective is not None else None

    @property
    def fingerprint(self) -> str:
        inputs = {
            "settings_sha256": self.settings.fingerprint,
            "training_sha256": self.training.fingerprint,
            "holdout_sha256": self.holdout.fingerprint,
            "cache_sha256": self.fixtures.fingerprint,
        }
        if (graph := self.graph_fingerprint) is not None:
            inputs["graph_sha256"] = graph
        return document_hash(inputs)

    @property
    def training_prompts(self) -> tuple[PromptVariant, ...]:
        return BASELINE, *self.settings.candidates

    @property
    def training_count(self) -> int:
        return len(self.training_prompts) * len(self.training.cases)

    def reports(
        self,
        suite: ToolSuite,
        prompts: tuple[PromptVariant, ...],
        records: tuple[EvaluatedCase, ...],
    ) -> tuple[ToolEvaluation, ...]:
        count = len(suite.cases)
        return tuple(
            ToolEvaluation(
                suite.id,
                suite.fingerprint,
                self.fixtures.fingerprint,
                prompt,
                records[index * count : (index + 1) * count],
            )
            for index, prompt in enumerate(prompts)
        )

    def training_reports(
        self, records: tuple[EvaluatedCase, ...]
    ) -> tuple[ToolEvaluation, ...]:
        return self.reports(self.training, self.training_prompts, records)

    def choose(self, records: tuple[EvaluatedCase, ...]) -> PromptVariant:
        trials = self.training_reports(records)
        if self.objective is None:
            return _winner(trials)
        winner, _ = _rank_prompt_trials(
            _ObjectiveScorer(self.objective, "prompt"), trials
        )
        return winner

    def verify_prefix(
        self,
        suite: ToolSuite,
        prompts: tuple[PromptVariant, ...],
        records: tuple[EvaluatedCase, ...],
    ) -> None:
        for (prompt, case), record in zip(
            product(prompts, suite.cases), records, strict=False
        ):
            _verify_case(case, prompt, record.to_dict(), self.fixtures)

    def pending_trial(
        self, checkpoint: ToolPromptSearchCheckpoint
    ) -> tuple[ToolSuite, PromptVariant, int]:
        start = len(checkpoint.records)
        if checkpoint.selected_id is None:
            trial, offset = divmod(start, len(self.training.cases))
            return self.training, self.training_prompts[trial], offset
        selected = self.frozen_prompt(checkpoint)
        trial, offset = divmod(start - self.training_count, len(self.holdout.cases))
        return self.holdout, _heldout_prompts(selected)[trial], offset

    def frozen_prompt(self, checkpoint: ToolPromptSearchCheckpoint) -> PromptVariant:
        return next(
            prompt
            for prompt in self.training_prompts
            if prompt.id == checkpoint.selected_id
        )

    def report(
        self, checkpoint: ToolPromptSearchCheckpoint, reservation: tuple[int, int]
    ) -> ToolPromptSearch:
        training = self.training_reports(checkpoint.records)
        selected = self.frozen_prompt(checkpoint)
        heldout = self.reports(
            self.holdout,
            _heldout_prompts(selected),
            checkpoint.records[self.training_count :],
        )
        report = ToolPromptSearch(
            self.settings.fingerprint,
            self.fixtures.fingerprint,
            training,
            heldout,
            selected.id,
            *reservation,
        )
        _check_report_size(report.to_dict())
        return report

    def objective_report(self, search: ToolPromptSearch) -> ToolPromptOptimization:
        assert self.objective is not None
        scorer = _ObjectiveScorer(self.objective, "prompt")
        _, scores = _rank_prompt_trials(scorer, search.training)
        return _prompt_optimization_report(scorer, search, scores)

    def verify_training(
        self, checkpoint: ToolPromptSearchCheckpoint
    ) -> PromptVariant | None:
        if (
            checkpoint.binding_fingerprint != self.fingerprint
            or checkpoint.graph_fingerprint != self.graph_fingerprint
            or checkpoint.training_cases != self.training_count
            or checkpoint.holdout_cases != len(self.holdout.cases)
        ):
            raise ReplayMismatchError("prompt search checkpoint input bindings differ")
        _check_report_size(checkpoint.to_dict())
        self.verify_prefix(
            self.training,
            self.training_prompts,
            checkpoint.records[: self.training_count],
        )
        if checkpoint.selected_id is None:
            return None
        selected = self.choose(checkpoint.records)
        if checkpoint.selected_id != selected.id:
            raise ReplayMismatchError(
                "checkpoint's frozen prompt differs from training winner"
            )
        return selected

    def verify(self, checkpoint: ToolPromptSearchCheckpoint) -> None:
        selected = self.verify_training(checkpoint)
        if selected is not None:
            self.verify_prefix(
                self.holdout,
                _heldout_prompts(selected),
                checkpoint.records[self.training_count :],
            )


def verify_tool_prompt_search_checkpoint(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    checkpoint: ToolPromptSearchCheckpoint,
) -> ToolPromptSearch | None:
    """Replay a saved search prefix and return the ordinary report once complete."""
    reservation = _reserve(settings, training, holdout)
    plan = _PromptSearchPlan(settings, training, holdout, fixtures)
    plan.verify(checkpoint)
    return plan.report(checkpoint, reservation) if checkpoint.complete else None


def verify_tool_prompt_optimization_checkpoint(
    graph: DecisionGraph,
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    checkpoint: ToolPromptSearchCheckpoint,
) -> ToolPromptOptimization | None:
    """Replay a graph-bound search prefix and export complete optimization evidence."""
    reservation = _reserve(settings, training, holdout)
    plan = _PromptSearchPlan(settings, training, holdout, fixtures, graph)
    plan.verify(checkpoint)
    if not checkpoint.complete:
        return None
    return plan.objective_report(plan.report(checkpoint, reservation))


def verify_frozen_prompt_training(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    checkpoint: ToolPromptSearchCheckpoint,
    *,
    objective: DecisionGraph | None = None,
) -> ToolEvaluation:
    """Verify the frozen prompt choice and return its training cases only."""
    _reserve(settings, training, holdout)
    if checkpoint.selected_id is None:
        raise FormatError("prompt search checkpoint has no frozen training choice")
    plan = _PromptSearchPlan(settings, training, holdout, fixtures, objective)
    selected = plan.verify_training(checkpoint)
    assert selected is not None
    start = plan.training_prompts.index(selected) * len(training.cases)
    [report] = plan.reports(
        training, (selected,), checkpoint.records[start : start + len(training.cases)]
    )
    return report


def extend_prompt_search_cache(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    checkpoint: ToolPromptSearchCheckpoint,
    *,
    expanded: ToolReplyCache,
    objective: DecisionGraph | None = None,
) -> ToolPromptSearchCheckpoint:
    """Verify a checkpoint and bind it to an expanded cache preserving every original tape."""
    _reserve(settings, training, holdout)
    fixtures.verify_extension(expanded)
    original = _PromptSearchPlan(settings, training, holdout, fixtures, objective)
    original.verify(checkpoint)
    return replace(
        checkpoint, binding_fingerprint=replace(original, fixtures=expanded).fingerprint
    )


def iter_tool_prompt_search(
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    *,
    resume: ToolPromptSearchCheckpoint | None = None,
    max_new_cases: int = _MAX_EVALUATED_CASES,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> Iterator[ToolPromptSearchCheckpoint]:
    """Yield at each trial boundary or at the end of a bounded partial trial."""
    return _iter_prompt_checkpoints(
        _PromptSearchPlan(settings, training, holdout, fixtures),
        resume=resume,
        max_new_cases=max_new_cases,
        workers=workers,
        max_in_flight=max_in_flight,
    )


def iter_tool_prompt_optimization(
    graph: DecisionGraph,
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    *,
    resume: ToolPromptSearchCheckpoint | None = None,
    max_new_cases: int = _MAX_EVALUATED_CASES,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> Iterator[ToolPromptSearchCheckpoint]:
    """Yield resumable graph-scored checkpoints with a training-only utility choice."""
    return _iter_prompt_checkpoints(
        _PromptSearchPlan(settings, training, holdout, fixtures, graph),
        resume=resume,
        max_new_cases=max_new_cases,
        workers=workers,
        max_in_flight=max_in_flight,
    )


def _iter_prompt_checkpoints(
    plan: _PromptSearchPlan,
    *,
    resume: ToolPromptSearchCheckpoint | None,
    max_new_cases: int,
    workers: int,
    max_in_flight: int | None,
) -> Iterator[ToolPromptSearchCheckpoint]:
    remaining = integer(
        max_new_cases, "new prompt search cases", 0, _MAX_EVALUATED_CASES
    )
    reservation = _reserve(plan.settings, plan.training, plan.holdout)
    run = _EvaluationRun(plan.fixtures, workers=workers, max_in_flight=max_in_flight)
    checkpoint = resume
    if checkpoint is None:
        checkpoint = ToolPromptSearchCheckpoint(
            plan.fingerprint,
            plan.training_count,
            len(plan.holdout.cases),
            None,
            (),
            plan.graph_fingerprint,
        )
    else:
        plan.verify(checkpoint)
        for record in checkpoint.records:
            trace = record.transcript
            run.traces[trace.episode_fingerprint] = trace
            run.evidence_bytes += len(encode(record.to_dict()))
    if not remaining or checkpoint.complete:
        yield checkpoint
        return
    while remaining and not checkpoint.complete:
        suite, prompt, offset = plan.pending_trial(checkpoint)
        cases = suite.cases[offset : offset + remaining]
        records = checkpoint.records + tuple(
            run.records((case, prompt) for case in cases)
        )
        selected = checkpoint.selected_id
        if len(records) == plan.training_count:
            selected = plan.choose(records).id
        checkpoint = replace(checkpoint, records=records, selected_id=selected)
        _check_report_size(checkpoint.to_dict())
        if checkpoint.complete:
            report = plan.report(checkpoint, reservation)
            if plan.objective is not None:
                plan.objective_report(report)
        yield checkpoint
        remaining -= len(cases)
