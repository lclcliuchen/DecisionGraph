"""Learn workflow demonstrations from verified tool evaluation reports."""

from __future__ import annotations

from dataclasses import dataclass

from decisiongraph.decision import DecisionGraph
from decisiongraph.formats import document_hash

from .evaluation import ToolEvaluation, _final_answer, verify_tool_evaluation
from .evaluation_data import PromptSearchSettings, ToolReplyCache, ToolSuite
from .memory import MemoryFeedback
from .memory_store import MemoryStore
from .prompt_search_checkpoint import (
    ToolPromptSearchCheckpoint,
    verify_frozen_prompt_training,
)


@dataclass(frozen=True, slots=True)
class LearnedToolCase:
    case_id: str
    case_fingerprint: str
    demonstration_fingerprint: str
    feedback_id: str
    added: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "case": self.case_id,
            "case_sha256": self.case_fingerprint,
            "demonstration_sha256": self.demonstration_fingerprint,
            "feedback_id": self.feedback_id,
            "added": self.added,
        }


@dataclass(frozen=True, slots=True)
class ToolMemoryLearning:
    suite_fingerprint: str
    report_fingerprint: str
    case_count: int
    learned: tuple[LearnedToolCase, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "decisiongraph.tool-memory-learning.v2",
            "suite_sha256": self.suite_fingerprint,
            "evaluation_sha256": self.report_fingerprint,
            "evaluated_cases": self.case_count,
            "matched_cases": len(self.learned),
            "added": sum(case.added for case in self.learned),
            "cases": [case.to_dict() for case in self.learned],
        }


def learn_tool_evaluation(
    store: MemoryStore,
    suite: ToolSuite,
    fixtures: ToolReplyCache,
    raw_report: object,
) -> ToolMemoryLearning:
    """Record one positive rating per matched, replay-verified training case."""
    report = verify_tool_evaluation(suite, raw_report, fixtures=fixtures)
    return _learn_verified_training(store, suite, report)


def learn_frozen_prompt_training(
    store: MemoryStore,
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    checkpoint: ToolPromptSearchCheckpoint,
    *,
    objective: DecisionGraph | None = None,
) -> ToolMemoryLearning:
    """Learn matched cases for the frozen training prompt from a search checkpoint."""
    report = verify_frozen_prompt_training(
        settings, training, holdout, fixtures, checkpoint, objective=objective
    )
    return _learn_verified_training(store, training, report)


def _learn_verified_training(
    store: MemoryStore, suite: ToolSuite, report: ToolEvaluation
) -> ToolMemoryLearning:
    report_fingerprint = document_hash(report.to_dict())
    matched = []
    for case, record in zip(suite.cases, report.records, strict=True):
        if record.matched:
            feedback = MemoryFeedback(
                f"evaluation-{record.case_fingerprint}",
                1.0,
                _final_answer(record.transcript),
            )
            matched.append((report.prompt.apply(case.episode), record, feedback))
    outcomes = store.learn_many(
        (episode, record.transcript, feedback) for episode, record, feedback in matched
    )
    learned = tuple(
        LearnedToolCase(
            episode.id,
            record.case_fingerprint,
            entry.demonstration.id,
            feedback.id,
            added,
        )
        for (episode, record, feedback), (entry, added) in zip(
            matched, outcomes, strict=True
        )
    )
    return ToolMemoryLearning(
        suite.fingerprint, report_fingerprint, len(suite.cases), learned
    )
