"""Resume offline prompt search from a verified case prefix."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import product

from ldp.experiment import ReplayMismatchError
from ldp.formats import document_hash, encode, fields
from ldp.values import FormatError, integer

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
from .protocol import digest, token

_SCHEMA = "ldp.tool-prompt-search-checkpoint.v2"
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
        return {
            "binding_sha256": self.binding_fingerprint,
            "completed_training_cases": min(self.training_cases, len(self.records)),
            "training_cases": self.training_cases,
            "selected": self.selected_id,
            "completed_holdout_cases": max(0, len(self.records) - self.training_cases),
            "total_cases": self.total_cases,
            "complete": self.complete,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "binding_sha256": self.binding_fingerprint,
            "training_cases": self.training_cases,
            "holdout_cases": self.holdout_cases,
            "selected": self.selected_id,
            "cases": [record.to_dict() for record in self.records],
        }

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
        )
        if document["schema"] != _SCHEMA:
            raise FormatError(f"prompt search checkpoint schema must be {_SCHEMA!r}")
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
        )


@dataclass(frozen=True, slots=True)
class _PromptSearchPlan:
    settings: PromptSearchSettings
    training: ToolSuite
    holdout: ToolSuite
    fixtures: ToolReplyCache

    @property
    def fingerprint(self) -> str:
        return document_hash({
            "settings_sha256": self.settings.fingerprint,
            "training_sha256": self.training.fingerprint,
            "holdout_sha256": self.holdout.fingerprint,
            "cache_sha256": self.fixtures.fingerprint,
        })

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
        selected = next(
            prompt
            for prompt in self.training_prompts
            if prompt.id == checkpoint.selected_id
        )
        trial, offset = divmod(start - self.training_count, len(self.holdout.cases))
        return self.holdout, _heldout_prompts(selected)[trial], offset

    def report(
        self, checkpoint: ToolPromptSearchCheckpoint, reservation: tuple[int, int]
    ) -> ToolPromptSearch:
        training = self.training_reports(checkpoint.records)
        selected = _winner(training)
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

    def verify(self, checkpoint: ToolPromptSearchCheckpoint) -> None:
        if (
            checkpoint.binding_fingerprint != self.fingerprint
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
        if checkpoint.selected_id is not None:
            selected = _winner(self.training_reports(checkpoint.records))
            if checkpoint.selected_id != selected.id:
                raise ReplayMismatchError(
                    "checkpoint's frozen prompt differs from training winner"
                )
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
    remaining = integer(
        max_new_cases, "new prompt search cases", 0, _MAX_EVALUATED_CASES
    )
    reservation = _reserve(settings, training, holdout)
    plan = _PromptSearchPlan(settings, training, holdout, fixtures)
    run = _EvaluationRun(fixtures, workers=workers, max_in_flight=max_in_flight)
    checkpoint = resume
    if checkpoint is None:
        checkpoint = ToolPromptSearchCheckpoint(
            plan.fingerprint, plan.training_count, len(holdout.cases), None, ()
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
            selected = _winner(plan.training_reports(records)).id
        checkpoint = replace(checkpoint, records=records, selected_id=selected)
        _check_report_size(checkpoint.to_dict())
        if checkpoint.complete:
            plan.report(checkpoint, reservation)
        yield checkpoint
        remaining -= len(cases)
