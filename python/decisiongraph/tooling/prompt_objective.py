"""Rank offline prompt variants with a typed, replayable utility graph."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from operator import itemgetter

from decisiongraph.decision import DecisionGraph
from decisiongraph.experiment import ReplayMismatch
from decisiongraph.formats import encode, fields
from decisiongraph.records import Trace
from decisiongraph.values import FormatError

from .evaluation import (
    ToolEvaluation,
    ToolPromptSearch,
    _check_report_size,
    _run_prompt_search,
)
from .evaluation_data import (
    PromptSearchSettings,
    PromptVariant,
    ToolReplyCache,
    ToolSuite,
)
from .tool_objective import _ObjectiveScorer, _trial_utility

_SCHEMA = "decisiongraph.tool-prompt-optimization.v2"


@dataclass(frozen=True, slots=True)
class PromptUtility:
    prompt_id: str
    utility: Fraction
    eligible: bool
    traces: tuple[Trace, ...]

    def summary(self) -> dict[str, object]:
        return {
            "prompt": self.prompt_id,
            "mean_utility": float(self.utility),
            "eligible": self.eligible,
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.summary(), "cases": [trace.to_dict() for trace in self.traces]}


def _measure_prompt(scorer: _ObjectiveScorer, trial: ToolEvaluation) -> PromptUtility:
    traces = tuple(scorer.case(record) for record in trial.records)
    utility, eligible = _trial_utility(traces)
    return PromptUtility(trial.prompt.id, utility, eligible, traces)


def _rank_prompt_trials(
    scorer: _ObjectiveScorer, trials: tuple[ToolEvaluation, ...]
) -> tuple[PromptVariant, tuple[PromptUtility, ...]]:
    scores = tuple(_measure_prompt(scorer, trial) for trial in trials)
    eligible = (
        (score.utility, trial.prompt)
        for score, trial in zip(scores, trials, strict=True)
        if score.eligible
    )
    winner = max(eligible, key=itemgetter(0), default=None)
    if winner is None:
        raise FormatError("prompt objective excluded every training prompt")
    return winner[1], scores


@dataclass(frozen=True, slots=True)
class ToolPromptOptimization:
    graph_fingerprint: str
    search: ToolPromptSearch
    training: tuple[PromptUtility, ...]
    heldout: tuple[PromptUtility, ...]

    def summary(self) -> dict[str, object]:
        return {
            **self.search.summary(),
            "graph_sha256": self.graph_fingerprint,
            "training_utility": [score.summary() for score in self.training],
            "heldout_utility": [score.summary() for score in self.heldout],
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "graph_sha256": self.graph_fingerprint,
            "search": self.search.to_dict(),
            "training_utility": [score.to_dict() for score in self.training],
            "heldout_utility": [score.to_dict() for score in self.heldout],
        }


def _prompt_optimization_report(
    scorer: _ObjectiveScorer,
    search: ToolPromptSearch,
    training_scores: tuple[PromptUtility, ...],
) -> ToolPromptOptimization:
    heldout_scores = tuple(_measure_prompt(scorer, trial) for trial in search.heldout)
    result = ToolPromptOptimization(
        scorer.graph.fingerprint, search, training_scores, heldout_scores
    )
    _check_report_size(result.to_dict())
    return result


def optimize_tool_prompts(
    graph: DecisionGraph,
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    *,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> ToolPromptOptimization:
    """Choose by eligible training utility and measure only frozen prompts on holdout."""
    scorer = _ObjectiveScorer(graph, "prompt")
    training_scores: tuple[PromptUtility, ...] = ()

    def choose(trials: tuple[ToolEvaluation, ...]) -> PromptVariant:
        nonlocal training_scores
        winner, training_scores = _rank_prompt_trials(scorer, trials)
        return winner

    search = _run_prompt_search(
        settings,
        training,
        holdout,
        fixtures,
        choose=choose,
        workers=workers,
        max_in_flight=max_in_flight,
    )
    return _prompt_optimization_report(scorer, search, training_scores)


def verify_tool_prompt_optimization(
    graph: DecisionGraph,
    settings: PromptSearchSettings,
    training: ToolSuite,
    holdout: ToolSuite,
    fixtures: ToolReplyCache,
    raw_report: object,
) -> ToolPromptOptimization:
    """Recompute request traces, scoring inputs, objective decisions and selection."""
    document = fields(
        raw_report,
        "prompt optimization report",
        required={
            "schema",
            "graph_sha256",
            "search",
            "training_utility",
            "heldout_utility",
        },
    )
    if document["schema"] != _SCHEMA:
        raise FormatError(f"prompt optimization schema must be {_SCHEMA!r}")
    if document["graph_sha256"] != graph.fingerprint:
        raise ReplayMismatch("prompt optimization graph identity differs")
    result = optimize_tool_prompts(graph, settings, training, holdout, fixtures)
    try:
        recorded = encode(document)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatch("prompt optimization report is not finite JSON") from error
    if recorded != encode(result.to_dict()):
        raise ReplayMismatch(
            "prompt optimization report differs from deterministic replay"
        )
    return result
