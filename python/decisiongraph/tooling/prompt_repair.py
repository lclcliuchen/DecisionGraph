"""Generate local prompt candidates from verified training outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import starmap

from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import document_hash, encode, fields
from decisiongraph.values import FormatError, integer

from .episode import StopReason, ToolTranscript
from .evaluation import (
    EvaluatedCase,
    ToolEvaluation,
    ToolPromptSearch,
    _check_report_size,
    _run_prompt_search,
    _validate_tool_split,
    _winner,
    verify_tool_evaluation,
)
from .evaluation_data import (
    PromptSearchSettings,
    PromptVariant,
    ToolCase,
    ToolReplyCache,
    ToolSuite,
)
from .tool_expectations import (
    WorkflowCallIssue,
    WorkflowCallMismatch,
    _first_tool_mismatch,
)

_SETTINGS_SCHEMA = "decisiongraph.tool-prompt-repair.v2"
_PROPOSAL_SCHEMA = "decisiongraph.tool-prompt-proposals.v2"
_REPORT_SCHEMA = "decisiongraph.tool-prompt-repair-report.v2"
_DEFAULT_CANDIDATES = 4


class PromptIssue(StrEnum):
    CONTROL = "control"
    TOOL_RECOVERY = "tool-recovery"
    TOOL_SEQUENCE = "tool-sequence"
    TOOL_ARGUMENTS = "tool-arguments"
    TOOL_RESULT = "tool-result"
    ANSWER_GROUNDING = "answer-grounding"
    NONACTIONABLE_STOP = "nonactionable-stop"
    NONACTIONABLE_TOOL_RESULT = "nonactionable-tool-result"


_GUIDANCE = {
    PromptIssue.TOOL_RECOVERY: (
        "Use only declared tools and supply all required arguments. Correct recoverable tool "
        "errors before using a result. Never replace a failed lookup with an invented value."
    ),
    PromptIssue.TOOL_SEQUENCE: (
        "Use the declared tools for requested lookups or calculations and follow any specified "
        "operation order. Use successful tool results as inputs to later calculations."
    ),
    PromptIssue.TOOL_ARGUMENTS: (
        "Populate tool parameters with the requested input values and scalar types. "
        "Check the parameter names and values before dispatch."
    ),
    PromptIssue.TOOL_RESULT: (
        "Check that the lookup inputs identify the requested object, units, and operation. "
        "Use the verified tool result for the requested outcome."
    ),
    PromptIssue.ANSWER_GROUNDING: (
        "Return the requested result in the requested format. Use the most recent verified tool "
        "value when a tool produced the answer, and avoid unsupported estimates."
    ),
}


@dataclass(frozen=True, slots=True)
class PromptRepairSettings:
    model_turn_budget: int
    tool_call_budget: int
    max_candidates: int

    @classmethod
    def from_dict(cls, raw: object) -> PromptRepairSettings:
        data = fields(
            raw,
            "prompt repair settings",
            required={"schema", "model_turn_budget", "tool_call_budget"},
            optional={"max_candidates"},
        )
        if data["schema"] != _SETTINGS_SCHEMA:
            raise FormatError(
                f"prompt repair settings schema must be {_SETTINGS_SCHEMA!r}"
            )
        limit = len(_GUIDANCE) + 1
        return cls(
            integer(data["model_turn_budget"], "repair model turn budget", 1, 4096),
            integer(data["tool_call_budget"], "repair tool call budget", 0, 16384),
            integer(
                data.get("max_candidates", _DEFAULT_CANDIDATES),
                "repair max_candidates",
                1,
                limit,
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SETTINGS_SCHEMA,
            "model_turn_budget": self.model_turn_budget,
            "tool_call_budget": self.tool_call_budget,
            "max_candidates": self.max_candidates,
        }


@dataclass(frozen=True, slots=True)
class RepairEvidence:
    case_id: str
    case_fingerprint: str
    trace_fingerprint: str
    issue: PromptIssue
    stop_reason: StopReason
    call_mismatch: WorkflowCallMismatch | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "case": self.case_id,
            "case_sha256": self.case_fingerprint,
            "trace_sha256": self.trace_fingerprint,
            "issue": self.issue,
            "stop_reason": self.stop_reason,
        }
        if self.call_mismatch is not None:
            result["call_mismatch"] = self.call_mismatch.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class ProposedRepair:
    variant: PromptVariant
    issues: tuple[PromptIssue, ...]
    cases: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "prompt": self.variant.to_dict(),
            "issues": list(self.issues),
            "cases": list(self.cases),
        }


@dataclass(frozen=True, slots=True)
class ToolPromptProposals:
    settings: PromptRepairSettings
    training_fingerprint: str
    source_fingerprint: str
    source_cache_fingerprint: str
    instruction_fingerprint: str
    evidence: tuple[RepairEvidence, ...]
    repairs: tuple[ProposedRepair, ...]

    @property
    def search_settings(self) -> PromptSearchSettings | None:
        if not self.repairs:
            return None
        return PromptSearchSettings(
            tuple(repair.variant for repair in self.repairs),
            self.settings.model_turn_budget,
            self.settings.tool_call_budget,
        )

    def summary(self) -> dict[str, object]:
        return {
            "training_cases": len(self.evidence),
            "controls": sum(
                item.issue is PromptIssue.CONTROL for item in self.evidence
            ),
            "actionable_failures": sum(
                item.issue in _GUIDANCE for item in self.evidence
            ),
            "proposed": len(self.repairs),
        }

    def to_dict(self) -> dict[str, object]:
        search = self.search_settings
        return {
            "schema": _PROPOSAL_SCHEMA,
            "settings": self.settings.to_dict(),
            "training_sha256": self.training_fingerprint,
            "source_report_sha256": self.source_fingerprint,
            "source_cache_sha256": self.source_cache_fingerprint,
            "base_instruction_sha256": self.instruction_fingerprint,
            "summary": self.summary(),
            "evidence": [item.to_dict() for item in self.evidence],
            "repairs": [repair.to_dict() for repair in self.repairs],
            "search_settings": search.to_dict() if search is not None else None,
        }


def _successful_tools(trace: ToolTranscript) -> tuple[str, ...]:
    return tuple(
        call.name
        for attempt in trace.attempts
        if attempt.reply is not None
        for call, result in zip(attempt.reply.calls, attempt.tool_results, strict=False)
        if result.error is None
    )


def _issue(case: ToolCase, observed: EvaluatedCase) -> PromptIssue:
    if observed.matched:
        return PromptIssue.CONTROL
    trace = observed.transcript
    if any(
        result.error is not None
        for step in trace.attempts
        for result in step.tool_results
    ):
        return PromptIssue.TOOL_RECOVERY
    if trace.stop_reason is not StopReason.COMPLETED:
        return PromptIssue.NONACTIONABLE_STOP
    if (
        case.expected_tools is not None
        and _successful_tools(trace) != case.expected_tools
    ):
        return PromptIssue.TOOL_SEQUENCE
    return PromptIssue.ANSWER_GROUNDING


def _typed_tool_issue(
    case: ToolCase, observed: EvaluatedCase
) -> tuple[PromptIssue, WorkflowCallMismatch] | None:
    expected = case.expected_calls
    if (
        observed.matched
        or expected is None
        or not any(
            call.arguments is not None or call.value is not None for call in expected
        )
    ):
        return None
    mismatch = _first_tool_mismatch(expected, observed.transcript)
    if mismatch is None:
        return None
    if mismatch.issue is WorkflowCallIssue.TOOL_ARGUMENTS:
        return PromptIssue.TOOL_ARGUMENTS, mismatch
    if mismatch.issue is WorkflowCallIssue.TOOL_VALUE:
        assert mismatch.expected is not None
        if mismatch.expected.arguments is not None:
            return PromptIssue.NONACTIONABLE_TOOL_RESULT, mismatch
        return PromptIssue.TOOL_RESULT, mismatch
    return None


def _repair_evidence(case: ToolCase, observed: EvaluatedCase) -> RepairEvidence:
    typed = _typed_tool_issue(case, observed)
    issue, mismatch = (_issue(case, observed), None) if typed is None else typed
    trace = observed.transcript
    return RepairEvidence(
        case.episode.id,
        case.fingerprint,
        document_hash(trace.to_dict()),
        issue,
        trace.stop_reason,
        mismatch,
    )


def _base_instruction(training: ToolSuite) -> str:
    instructions = {
        first.content if first.role != "user" else ""
        for case in training.cases
        for first in case.episode.messages[:1]
    }
    if len(instructions) != 1:
        raise FormatError(
            "prompt repair requires a shared baseline instruction across training cases"
        )
    return instructions.pop()


def _proposals(
    base: str, evidence: tuple[RepairEvidence, ...], max_candidates: int
) -> tuple[ProposedRepair, ...]:
    sources = {
        issue: tuple(row.case_id for row in evidence if row.issue is issue)
        for issue in _GUIDANCE
    }
    ranked = sorted(
        (issue for issue in sources if sources[issue]),
        key=lambda issue: (-len(sources[issue]), issue),
    )
    groups: list[tuple[str, tuple[PromptIssue, ...]]] = [
        (issue.value, (issue,)) for issue in ranked
    ]
    if len(ranked) > 1:
        groups.append(("combined", tuple(ranked)))
    candidates = []
    for name, issues in groups[:max_candidates]:
        addition = "\n".join(_GUIDANCE[issue] for issue in issues)
        instruction = f"{base}\n\n{addition}" if base else addition
        variant = PromptVariant.from_dict({
            "id": f"repair-{name}",
            "instruction": instruction,
        })
        candidates.append(
            ProposedRepair(
                variant,
                issues,
                tuple(row.case_id for row in evidence if row.issue in issues),
            )
        )
    return tuple(candidates)


def propose_tool_prompts(
    settings: PromptRepairSettings,
    training: ToolSuite,
    baseline: object,
    source_cache: ToolReplyCache,
) -> ToolPromptProposals:
    """Derive fixed repair guidance only after verifying the baseline."""
    baseline_report = verify_tool_evaluation(training, baseline, fixtures=source_cache)
    base = _base_instruction(training)
    paired = zip(training.cases, baseline_report.records, strict=True)
    evidence = tuple(starmap(_repair_evidence, paired))
    repairs = _proposals(base, evidence, settings.max_candidates)
    for repair in repairs:
        for case in training.cases:
            repair.variant.apply(case.episode)
    return ToolPromptProposals(
        settings,
        training.fingerprint,
        document_hash(baseline_report.to_dict()),
        source_cache.fingerprint,
        document_hash(base),
        evidence,
        repairs,
    )


@dataclass(frozen=True, slots=True)
class RepairDecision:
    candidate_id: str
    new_matches: tuple[str, ...]
    regressions: tuple[str, ...]

    @property
    def accepted(self) -> bool:
        return bool(self.new_matches) and not self.regressions

    def to_dict(self) -> dict[str, object]:
        return {
            "prompt": self.candidate_id,
            "new_matches": list(self.new_matches),
            "regressions": list(self.regressions),
            "accepted": self.accepted,
        }


def _decisions(trials: tuple[ToolEvaluation, ...]) -> tuple[RepairDecision, ...]:
    baseline, *candidates = trials
    return tuple(
        RepairDecision(
            trial.prompt.id,
            tuple(
                old.transcript.id
                for old, new in zip(baseline.records, trial.records, strict=True)
                if not old.matched and new.matched
            ),
            tuple(
                old.transcript.id
                for old, new in zip(baseline.records, trial.records, strict=True)
                if old.matched and not new.matched
            ),
        )
        for trial in candidates
    )


def _winner_preserving_controls(trials: tuple[ToolEvaluation, ...]) -> PromptVariant:
    accepted = {
        decision.candidate_id for decision in _decisions(trials) if decision.accepted
    }
    return _winner((
        trials[0],
        *(trial for trial in trials[1:] if trial.prompt.id in accepted),
    ))


@dataclass(frozen=True, slots=True)
class ToolPromptRepair:
    proposals: ToolPromptProposals
    holdout_fingerprint: str
    trial_cache_fingerprint: str
    search: ToolPromptSearch | None

    def summary(self) -> dict[str, object]:
        if self.search is None:
            return {
                **self.proposals.summary(),
                "selected": "baseline",
                "status": "no_proposals",
                "holdout_evaluated": False,
            }
        status = (
            "baseline_retained" if self.search.selected_id == "baseline" else "repaired"
        )
        return {
            **self.proposals.summary(),
            **self.search.summary(),
            "status": status,
            "holdout_evaluated": True,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _REPORT_SCHEMA,
            "proposals": self.proposals.to_dict(),
            "holdout_sha256": self.holdout_fingerprint,
            "trial_cache_sha256": self.trial_cache_fingerprint,
            "summary": self.summary(),
            "decisions": [item.to_dict() for item in _decisions(self.search.training)]
            if self.search is not None
            else [],
            "search": self.search.to_dict() if self.search is not None else None,
        }


def repair_tool_prompts(
    settings: PromptRepairSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    baseline: object,
    source_cache: ToolReplyCache,
    trial_cache: ToolReplyCache,
    *,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> ToolPromptRepair:
    """Freeze a control-preserving repair, then evaluate it on separate cases."""
    _validate_tool_split(training, holdout)
    proposals = propose_tool_prompts(settings, training, baseline, source_cache)
    plan = proposals.search_settings
    search = None
    if plan is not None:
        source_cache.verify_matching_tapes(
            trial_cache, (case.episode.fingerprint for case in training.cases)
        )
        search = _run_prompt_search(
            plan,
            training,
            holdout,
            trial_cache,
            choose=_winner_preserving_controls,
            workers=workers,
            max_in_flight=max_in_flight,
        )
    report = ToolPromptRepair(
        proposals, holdout.fingerprint, trial_cache.fingerprint, search
    )
    _check_report_size(report.to_dict())
    return report


def verify_tool_prompt_repair(
    settings: PromptRepairSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    baseline: object,
    source_cache: ToolReplyCache,
    trial_cache: ToolReplyCache,
    raw_report: object,
) -> ToolPromptRepair:
    """Replay the verification, diagnosis, candidate derivation and selection."""
    result = repair_tool_prompts(
        settings, training, holdout, baseline, source_cache, trial_cache
    )
    try:
        recorded = encode(raw_report)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatch(
            "prompt repair report is not a finite JSON document"
        ) from error
    if recorded != encode(result.to_dict()):
        raise ReplayMismatch("prompt repair report differs from deterministic replay")
    return result
