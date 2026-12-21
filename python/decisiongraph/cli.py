"""Command-line operations over local graph and evidence files."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from stat import S_ISREG
from typing import Protocol

from . import __version__
from .adaptive import (
    AdaptivePolicySettings,
    solve_adaptive_policy,
    verify_adaptive_policy,
)
from .case_folds import partition_case_folds, verify_case_folds
from .composition import ModuleGraph
from .decision import DecisionGraph
from .doubly_robust import (
    DoublyRobustSettings,
    evaluate_doubly_robust,
    verify_doubly_robust,
)
from .experiment import run_case, score_traces, verify_trace
from .formats import decode, encode
from .trace_diff import compare_traces
from .trace_summary import summarize_traces
from .gradient_report import GradientRequest, evaluate_gradient, verify_gradient_report
from .literal_fit import fit_literals, verify_literal_fit
from .literal_fit_checkpoint import (
    LiteralFitCheckpoint,
    complete_literal_fit,
    iter_literal_fit,
)
from .literal_fit_search import search_literal_fits, verify_literal_fit_search
from .literal_fit_validation import select_literal_fit, verify_literal_fit_selection
from .off_policy import OffPolicySettings, evaluate_off_policy, verify_off_policy
from .policy import CategoricalPolicy, PolicyEnvironment
from .policy_batch import PolicyBatchManifest, run_policy_batch, verify_policy_batch
from .policy_batch_checkpoint import MAX_BATCH_EPISODES
from .policy_optimizer import optimize_policy
from .policy_records import MAX_POLICY_SEED, PolicyEpisode
from .policy_trace_source import read_trace_episodes
from .policy_training import (
    PolicyTrainingManifest,
    run_policy_training,
    verify_policy_training,
)
from .records import Case, Trace, read_records, write_document, write_traces
from .rollout import (
    Episode,
    EpisodeTrace,
    RolloutPlan,
    run_episode,
    score_episodes,
    verify_episode,
)
from .search import BeamSearchSettings, search_policy_environment, verify_policy_search
from .tooling import (
    BoundToolWorkflow,
    ChatCompletionsTransport,
    FixtureTransport,
    MemoryEmbeddingTable,
    MemoryFeedback,
    MemorySelection,
    MemoryStore,
    ModelTransport,
    RetrievalLimits,
    ToolEpisode,
    ToolFixture,
    ToolFixtureProgress,
    ToolTranscript,
    ToolWorkflow,
    ToolWorkflowProgress,
    ToolWorkflowSelectionCheckpoint,
    ToolWorkflowSuite,
    ToolWorkflowSuiteProgress,
    ToolWorkflowTrace,
    WorkflowCaseProjection,
    WorkflowSelectionLimits,
    bind_tool_workflow,
    bind_tool_workflow_suite,
    capture_tool_workflow,
    capture_tool_workflow_evaluation,
    compare_tool_workflows,
    complete_tool_workflow_optimization,
    complete_tool_workflow_selection,
    complete_tool_workflow_suite,
    diagnose_tool_workflow_evaluation,
    evaluate_tool_workflow,
    iter_tool_fixture,
    iter_tool_workflow,
    iter_tool_workflow_selection,
    iter_tool_workflow_suite,
    optimize_tool_workflow_batches,
    optimize_tool_workflows,
    plan_tool_workflow,
    project_tool_workflow_cases,
    run_tool_episode,
    run_tool_workflow,
    select_tool_workflow,
    verify_projected_workflow_cases,
    verify_tool_episode,
    verify_tool_fixture_progress,
    verify_tool_workflow,
    verify_tool_workflow_batch_optimization,
    verify_tool_workflow_comparison,
    verify_tool_workflow_diagnostics,
    verify_tool_workflow_evaluation,
    verify_tool_workflow_optimization,
    verify_tool_workflow_plan,
    verify_tool_workflow_progress,
    verify_tool_workflow_selection,
    verify_tool_workflow_suite_progress,
)
from .tooling.evaluation import (
    PromptSearchSettings,
    ToolReplyCache,
    ToolSuite,
    evaluate_tools,
    search_tool_prompts,
    verify_tool_evaluation,
    verify_tool_prompt_search,
)
from .tooling.evaluation_checkpoint import (
    ToolEvaluationCheckpoint,
    advance_tool_evaluation,
    verify_tool_evaluation_checkpoint,
)
from .tooling.evaluation_data import MAX_CANDIDATES
from .tooling.memory_evaluation import (
    learn_frozen_prompt_training,
    learn_tool_evaluation,
)
from .tooling.prompt_holdout import (
    review_tool_prompt_holdout,
    verify_tool_prompt_holdout_review,
)
from .tooling.prompt_objective import (
    optimize_tool_prompts,
    verify_tool_prompt_optimization,
)
from .tooling.prompt_repair import (
    PromptRepairSettings,
    propose_tool_prompts,
    repair_tool_prompts,
    verify_tool_prompt_repair,
)
from .tooling.prompt_search_checkpoint import (
    ToolPromptSearchCheckpoint,
    extend_prompt_search_cache,
    iter_tool_prompt_optimization,
    iter_tool_prompt_search,
    verify_tool_prompt_optimization_checkpoint,
    verify_tool_prompt_search_checkpoint,
)
from .tooling.search import search_tool_episode, verify_tool_search
from .tooling.search_data import ToolSearchFixtures, ToolSearchSettings
from .tooling.workflow_batching import _DEFAULT_GROUP_SIZE
from .tooling.workflow_branches import (
    review_tool_workflow_branches,
    verify_tool_workflow_branch_review,
)
from .tooling.workflow_selection import MAX_SELECTION_CALLS, MAX_SELECTION_TURNS
from .trust_region import optimize_trust_region, verify_trust_region
from .tuning import tune_literals
from .values import FormatError, integer

_MAX_SAMPLED_EPISODES = 4096
_MAX_TOOL_DOCUMENT_BYTES = 32 * 1024 * 1024


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decisiongraph", description="Evaluate local decision graphs"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    _decision_parsers(commands.add_parser)
    _case_fold_parsers(commands.add_parser)
    _literal_fit_parsers(commands.add_parser)
    _literal_fit_search_parsers(commands.add_parser)
    _literal_fit_selection_parsers(commands.add_parser)
    _rollout_parsers(commands.add_parser)
    _policy_parsers(commands.add_parser)
    _policy_batch_parsers(commands.add_parser)
    _neural_parsers(commands.add_parser)
    _neural_policy_training_parsers(commands.add_parser)
    _replay_buffer_parsers(commands.add_parser)
    _tool_parsers(commands.add_parser)
    _tool_stage_parsers(commands.add_parser)
    _tool_workflow_parsers(commands.add_parser)
    _workflow_branch_review_parsers(commands.add_parser)
    _workflow_plan_parsers(commands.add_parser)
    _workflow_export_parsers(commands.add_parser)
    _workflow_suite_export_parsers(commands.add_parser)
    _tool_workflow_suite_parsers(commands.add_parser)
    _workflow_comparison_parsers(commands.add_parser)
    _workflow_selection_parsers(commands.add_parser)
    _workflow_batch_optimization_parsers(commands.add_parser)
    _evaluation_parsers(commands.add_parser)
    _reply_cache_parsers(commands.add_parser)
    return parser


def _decision_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    inspect = add_parser("inspect", help="show graph fingerprints and scalar types")
    inspect.add_argument("graph", type=Path)
    modules = add_parser("compile-modules", help="link typed modules into a graph")
    modules.add_argument("manifest", type=Path)
    modules.add_argument("graph", type=Path)
    modules.set_defaults(handler=_compile_modules)
    run = add_parser("run", help="generate an atomic trace from JSONL cases")
    run.add_argument("graph", type=Path)
    run.add_argument("cases", type=Path)
    run.add_argument("trace", type=Path)
    replay = add_parser("replay", help="verify individual decisions against the graph")
    replay.add_argument("graph", type=Path)
    replay.add_argument("trace", type=Path)
    score = add_parser("score", help="compare recorded outputs with expected values")
    score.add_argument("trace", type=Path)
    score.add_argument(
        "--verify-graph",
        type=Path,
        metavar="GRAPH",
        help="replay each trace against this graph before counting its labels",
    )
    score.add_argument("--abs-tol", type=float, default=0.0)
    score.add_argument("--rel-tol", type=float, default=0.0)
    compare_trace_files = add_parser(
        "compare-traces", help="compare two decision trace files by case ID"
    )
    compare_trace_files.add_argument("baseline", type=Path)
    compare_trace_files.add_argument("candidate", type=Path)
    compare_trace_files.add_argument(
        "--details", action="store_true", help="include changed output values"
    )
    summarize_trace_files = add_parser(
        "summarize-traces", help="summarize recorded outputs and step counts"
    )
    summarize_trace_files.add_argument("trace", type=Path)
    tune = add_parser("tune", help="compare typed literal settings on local cases")
    tune.add_argument("graph", type=Path)
    tune.add_argument("cases", type=Path)
    tune.add_argument("sweep", type=Path)
    tune.add_argument(
        "--holdout", type=Path, help="score the selected graph on separate JSONL cases"
    )
    gradient = add_parser(
        "gradient", help="compute mixed reverse gradients for local graph cases"
    )
    replay_gradient = add_parser(
        "replay-gradient", help="recompute and verify a mixed gradient report"
    )
    for parser in (gradient, replay_gradient):
        for name in ("graph", "request", "report"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_graph_gradient)
    inspect.set_defaults(handler=_graph_inspect)
    run.set_defaults(handler=_graph_run)
    replay.set_defaults(handler=_graph_replay)
    score.set_defaults(handler=_graph_score)
    compare_trace_files.set_defaults(handler=_graph_compare_traces)
    summarize_trace_files.set_defaults(handler=_graph_summarize_traces)
    tune.set_defaults(handler=_graph_tune)


def _case_fold_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    make = add_parser(
        "case-folds", help="partition cases into deterministic grouped folds"
    )
    replay = add_parser("replay-case-folds", help="verify a grouped case partition")
    export = add_parser(
        "case-fold-export", help="export one cohort from a verified fold"
    )
    for parser in (make, replay, export):
        for name in ("cases", "settings", "report"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_case_folds)
    export.add_argument("fold", type=int, help="zero-based validation fold index")
    export.add_argument("cohort", choices=("training", "validation"))
    export.add_argument("output", type=Path)


def _literal_fit_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    fit = add_parser(
        "fit-literals", help="fit numeric graph literals on labeled training cases"
    )
    replay = add_parser(
        "replay-literal-fit", help="recompute a literal fit and verify its saved report"
    )
    for parser in (fit, replay):
        for name in ("graph", "training", "settings", "report"):
            parser.add_argument(name, type=Path)
        parser.add_argument(
            "--holdout", type=Path, help="score the fitted graph on separate cases"
        )
        parser.set_defaults(handler=_graph_fit)
    replay.add_argument(
        "--graph-out", type=Path, help="write the verified fitted graph"
    )
    stage = add_parser(
        "fit-literals-stage",
        help="save literal fitting after each verified training update",
    )
    replay_stage = add_parser(
        "replay-literal-fit-stage", help="verify a staged literal fit"
    )
    for parser in (stage, replay_stage):
        for name in ("graph", "training", "settings", "checkpoint"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_graph_fit_stage)
    stage.add_argument(
        "--resume", action="store_true", help="continue a verified training prefix"
    )
    stage.add_argument("--max-new-updates", type=int, default=1)
    replay_stage.add_argument(
        "--report-out", type=Path, help="write the completed fit report"
    )
    replay_stage.add_argument(
        "--holdout", type=Path, help="score the completed fit on separate cases"
    )


def _literal_fit_search_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    search = add_parser(
        "fit-literals-search", help="compare fixed graph choices with numeric fitting"
    )
    replay = add_parser(
        "replay-literal-fit-search",
        help="verify every training fit and the frozen selection",
    )
    for parser in (search, replay):
        for name in ("graph", "training", "settings", "sweep", "report"):
            parser.add_argument(name, type=Path)
        parser.add_argument(
            "--holdout", type=Path, help="score the frozen graph choices"
        )
        parser.set_defaults(handler=_graph_fit_search)
    replay.add_argument(
        "--graph-out", type=Path, help="write the verified fitted graph"
    )


def _literal_fit_selection_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    fit = add_parser(
        "fit-literals-select",
        help="select the best gradient training point on separate validation cases",
    )
    replay = add_parser(
        "replay-literal-fit-selection",
        help="verify the training trajectory and selected validation point",
    )
    for parser in (fit, replay):
        for name in ("graph", "training", "validation", "settings", "report"):
            parser.add_argument(name, type=Path)
        parser.add_argument(
            "--holdout",
            type=Path,
            help="score frozen training points on a third cohort",
        )
        parser.add_argument(
            "--patience",
            type=int,
            help="stop after this many updates without validation improvement",
        )
        parser.set_defaults(handler=_graph_fit_selection)
    replay.add_argument(
        "--graph-out", type=Path, help="write the verified selected graph"
    )


def _rollout_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    rollout = add_parser("rollout", help="evaluate local episodes with carried state")
    rollout.add_argument("graph", type=Path)
    rollout.add_argument("plan", type=Path)
    rollout.add_argument("episodes", type=Path)
    rollout.add_argument("trace", type=Path)
    replay_rollouts = add_parser("replay-rollouts", help="verify saved episode traces")
    replay_rollouts.add_argument("graph", type=Path)
    replay_rollouts.add_argument("plan", type=Path)
    replay_rollouts.add_argument("trace", type=Path)
    score_rollouts = add_parser("score-rollouts", help="score visited episode steps")
    score_rollouts.add_argument("trace", type=Path)
    rollout.set_defaults(handler=_rollout)
    replay_rollouts.set_defaults(handler=_rollout)
    score_rollouts.set_defaults(handler=_score_rollouts)


def _policy_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    policy_evaluate = add_parser(
        "policy-evaluate", help="calculate expected policy return"
    )
    policy_optimize = add_parser(
        "policy-optimize", help="fit numeric policy parameters"
    )
    policy_sample = add_parser("policy-sample", help="record seeded policy episodes")
    replay_policy = add_parser("replay-policy", help="verify seeded policy episodes")
    for policy in (policy_evaluate, policy_optimize, policy_sample, replay_policy):
        policy.add_argument("graph", type=Path)
        policy.add_argument("environment", type=Path)
    policy_evaluate.add_argument(
        "--parameter", action="append", default=[], help="literal ID to differentiate"
    )
    policy_optimize.add_argument("settings", type=Path)
    policy_sample.add_argument("trace", type=Path)
    policy_sample.add_argument("--count", type=int, default=1)
    policy_sample.add_argument("--seed", type=int, default=0)
    replay_policy.add_argument("trace", type=Path)
    replay_policy.add_argument(
        "--expected-source-sha256", help="require this SHA-256 of the raw trace bytes"
    )
    policy_evaluate.set_defaults(handler=_policy)
    policy_optimize.set_defaults(handler=_policy)
    policy_sample.set_defaults(handler=_policy)
    replay_policy.set_defaults(handler=_policy)
    search = add_parser(
        "policy-search", help="search action prefixes in a local environment"
    )
    replay_search = add_parser(
        "replay-policy-search", help="verify a recorded search frontier"
    )
    for command in (search, replay_search):
        command.add_argument("environment", type=Path)
        command.add_argument("settings", type=Path)
        command.add_argument("report", type=Path)
        command.set_defaults(handler=_policy_search)
    solve = add_parser("policy-solve", help="solve a finite state-adaptive policy")
    replay_solve = add_parser(
        "replay-policy-solve", help="recompute a sealed state-adaptive policy"
    )
    for command in (solve, replay_solve):
        command.add_argument("environment", type=Path)
        command.add_argument("settings", type=Path)
        command.add_argument("report", type=Path)
        command.set_defaults(handler=_policy_solve)
    off_policy = add_parser(
        "policy-off-policy",
        help="estimate a target policy from verified behavior traces",
    )
    replay_off_policy = add_parser(
        "replay-policy-off-policy", help="recompute a sealed off-policy evaluation"
    )
    for command in (off_policy, replay_off_policy):
        command.add_argument("behavior", type=Path)
        command.add_argument("target", type=Path)
        command.add_argument("environment", type=Path)
        command.add_argument("trace", type=Path)
        command.add_argument("settings", type=Path)
        command.add_argument("report", type=Path)
        command.add_argument(
            "--expected-source-sha256",
            help="require this SHA-256 of the raw behavior trace bytes",
        )
        command.set_defaults(handler=_off_policy)
    doubly_robust = add_parser(
        "policy-doubly-robust",
        help="adjust a working policy model with verified logged residuals",
    )
    replay_doubly_robust = add_parser(
        "replay-policy-doubly-robust", help="recompute a sealed doubly robust report"
    )
    for command in (doubly_robust, replay_doubly_robust):
        for field in (
            "behavior",
            "target",
            "environment",
            "model",
            "trace",
            "settings",
            "report",
        ):
            command.add_argument(field, type=Path)
        command.add_argument(
            "--expected-source-sha256",
            help="require this SHA-256 of the raw behavior trace bytes",
        )
        command.set_defaults(handler=_doubly_robust)
    trust = add_parser(
        "policy-trust-region",
        help="optimize literals within a weighted KL trust region",
    )
    replay_trust = add_parser(
        "replay-policy-trust-region", help="verify a recorded trust-region optimization"
    )
    for command in (trust, replay_trust):
        for field in ("graph", "environment", "settings", "report"):
            command.add_argument(field, type=Path)
        command.set_defaults(handler=_trust_region)


def _policy_batch_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    batch = add_parser(
        "policy-batch",
        help="collect and resume deterministic training and holdout batches",
    )
    replay = add_parser(
        "replay-policy-batch", help="verify a policy batch report or committed prefix"
    )
    train = add_parser(
        "policy-train", help="train graph literals on seeded on-policy rollouts"
    )
    replay_train = add_parser(
        "replay-policy-train", help="rebuild and verify an on-policy training run"
    )
    for command in (batch, replay, train, replay_train):
        command.add_argument("manifest", type=Path)
        if command is batch or command is train:
            command.add_argument("checkpoint", type=Path)
            command.add_argument("--workers", type=int, default=1)
            command.add_argument("--max-in-flight", type=int)
            command.add_argument("--max-new-jobs", type=int, default=MAX_BATCH_EPISODES)
        command.add_argument("report", type=Path)
        command.set_defaults(
            handler=_policy_batch
            if command is batch or command is replay
            else _policy_training
        )
    for command in (train, replay_train):
        command.add_argument(
            "--paired-holdout",
            action="store_true",
            help="report matched holdout return changes",
        )


def _neural_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    neural_train = add_parser("neural-train", help="train an optional PyTorch policy")
    neural_train.add_argument("settings", type=Path)
    neural_train.add_argument("checkpoint", type=Path)
    neural_train.add_argument("environments", nargs="+", type=Path)
    neural_train.add_argument("--steps", type=int, required=True)
    neural_train.add_argument("--resume", type=Path)
    neural_train.add_argument(
        "--checkpoint-every", type=int, help="save after this many updates"
    )
    neural_evaluate = add_parser(
        "neural-evaluate", help="score a frozen neural checkpoint"
    )
    neural_evaluate.add_argument("checkpoint", type=Path)
    neural_evaluate.add_argument("environments", nargs="+", type=Path)
    neural_sample = add_parser(
        "neural-sample", help="record seeded neural policy episodes"
    )
    replay_neural = add_parser("replay-neural", help="verify neural policy episodes")
    for actor in (neural_sample, replay_neural):
        actor.add_argument("checkpoint", type=Path)
        actor.add_argument("environment", type=Path)
        actor.add_argument("trace", type=Path)
    neural_sample.add_argument("--count", type=int, default=1)
    neural_sample.add_argument("--seed", type=int, default=0)
    replay_neural.add_argument(
        "--expected-source-sha256", help="require this SHA-256 of the raw trace bytes"
    )
    neural_train.set_defaults(handler=_neural)
    neural_evaluate.set_defaults(handler=_neural)
    neural_sample.set_defaults(handler=_neural)
    replay_neural.set_defaults(handler=_neural)


def _neural_policy_training_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    train = add_parser(
        "neural-policy-train",
        help="train a neural actor on verified on-policy rollouts",
    )
    replay = add_parser(
        "replay-neural-policy-train", help="verify and replay neural on-policy training"
    )
    for command in (train, replay):
        command.add_argument("manifest", type=Path)
        if command is train:
            command.add_argument("checkpoint", type=Path)
            command.add_argument(
                "--actor", type=Path, help="save a portable neural actor checkpoint"
            )
            command.add_argument("--workers", type=int, default=1)
            command.add_argument("--max-in-flight", type=int)
            command.add_argument("--max-new-jobs", type=int, default=MAX_BATCH_EPISODES)
        command.add_argument("report", type=Path)
        command.add_argument(
            "--paired-holdout",
            action="store_true",
            help="report matched holdout return changes",
        )
        command.set_defaults(handler=_neural_policy_training)


def _replay_buffer_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    initialize = add_parser(
        "replay-buffer-init", help="create a bounded experience buffer"
    )
    initialize.add_argument("buffer", type=Path)
    initialize.add_argument("--capacity", type=int, required=True)
    append = add_parser("replay-buffer-add", help="verify and append seeded episodes")
    append.add_argument("buffer", type=Path)
    append.add_argument("behavior", type=Path)
    append.add_argument("environment", type=Path)
    append.add_argument("trace", type=Path)
    append.add_argument(
        "--expected-source-sha256", help="require this SHA-256 of the raw trace bytes"
    )
    status = add_parser(
        "replay-buffer-status", help="verify and summarize an experience buffer"
    )
    status.add_argument("buffer", type=Path)
    for command in (initialize, append, status):
        command.set_defaults(handler=_replay_buffer)

    train = add_parser(
        "neural-replay-train", help="train a PyTorch policy on recorded experience"
    )
    train.add_argument("settings", type=Path)
    train.add_argument("buffer", type=Path)
    train.add_argument("checkpoint", type=Path)
    train.add_argument("environments", nargs="+", type=Path)
    train.add_argument("--steps", type=int, required=True)
    train.add_argument("--resume", type=Path)
    train.add_argument("--priority-alpha", type=float)
    train.set_defaults(handler=_train_from_replay)
    evaluate = add_parser(
        "neural-replay-evaluate", help="score a frozen replay-trained policy"
    )
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("environments", nargs="+", type=Path)
    evaluate.set_defaults(handler=_evaluate_replay_checkpoint)

    adaptive = add_parser(
        "neural-adaptive-replay-train",
        help="train with refreshed and corrected replay priorities",
    )
    for path in ("settings", "sampler", "buffer", "checkpoint"):
        adaptive.add_argument(path, type=Path)
    adaptive.add_argument("environments", nargs="+", type=Path)
    adaptive.add_argument("--steps", type=int, required=True)
    adaptive.add_argument("--resume", type=Path)
    adaptive_evaluate = add_parser(
        "neural-adaptive-replay-evaluate", help="score an adaptive replay checkpoint"
    )
    adaptive_evaluate.add_argument("checkpoint", type=Path)
    adaptive_evaluate.add_argument("environments", nargs="+", type=Path)
    for command in (adaptive, adaptive_evaluate):
        command.set_defaults(handler=_adaptive_replay)

    conservative = add_parser(
        "neural-conservative-replay-train",
        help="train replay with guarded policy and return changes",
    )
    for path in ("settings", "sampler", "guard", "buffer", "checkpoint"):
        conservative.add_argument(path, type=Path)
    conservative.add_argument("environments", nargs="+", type=Path)
    conservative.add_argument("--steps", type=int, required=True)
    conservative.add_argument("--resume", type=Path)
    conservative_evaluate = add_parser(
        "neural-conservative-replay-evaluate",
        help="score a conservative replay checkpoint",
    )
    conservative_evaluate.add_argument("checkpoint", type=Path)
    conservative_evaluate.add_argument("environments", nargs="+", type=Path)
    for command in (conservative, conservative_evaluate):
        command.set_defaults(handler=_conservative_replay)


def _tool_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    bind = add_parser(
        "tool-bind-graph", help="attach a local decision graph to a tool episode"
    )
    for argument in ("episode", "graph", "bound_episode"):
        bind.add_argument(argument, type=Path)
    bind.add_argument("--name", required=True, help="tool function name")
    bind.add_argument(
        "--graph-output", required=True, help="scalar output of the decision graph"
    )
    bind.add_argument("--description", required=True, help="model-visible description")
    bind.set_defaults(handler=_bind_graph_tool)
    tool_run = add_parser("tool-run", help="run a bounded text and tool episode")
    tool_run.add_argument("episode", type=Path)
    tool_run.add_argument("trace", type=Path)
    model = tool_run.add_mutually_exclusive_group(required=True)
    model.add_argument("--fixture", type=Path, help="use local model replies from JSON")
    model.add_argument(
        "--base-url", help="use an explicit Chat Completions server base URL"
    )
    tool_run.add_argument(
        "--api-key-env", help="read a bearer token from the named variable"
    )
    tool_run.add_argument(
        "--timeout", type=float, help="HTTP socket timeout in seconds"
    )
    tool_run.add_argument(
        "--memory", type=Path, help="retrieve examples from a memory store"
    )
    tool_replay = add_parser("replay-tools", help="verify a recorded tool episode")
    tool_replay.add_argument("episode", type=Path)
    tool_replay.add_argument("trace", type=Path)
    tool_replay.add_argument(
        "--memory", type=Path, help="also verify the original memory snapshot"
    )
    learn = add_parser(
        "memory-learn", help="store feedback for a verified tool episode"
    )
    learn.add_argument("memory", type=Path)
    learn.add_argument("episode", type=Path)
    learn.add_argument("trace", type=Path)
    learn.add_argument("feedback", type=Path)
    learn_suite = add_parser(
        "memory-learn-evaluation",
        help="learn matched cases from a verified tool evaluation",
    )
    for name in ("memory", "suite", "fixtures", "report"):
        learn_suite.add_argument(name, type=Path)
    learn_suite.set_defaults(handler=_learn_memory_evaluation)
    learn_prompt = add_parser(
        "memory-learn-prompt-training",
        help="learn the frozen prompt's verified training cases",
    )
    for name in ("memory", "settings", "training", "holdout", "fixtures", "checkpoint"):
        learn_prompt.add_argument(name, type=Path)
    learn_prompt.add_argument(
        "--graph", type=Path, help="objective bound to the checkpoint"
    )
    learn_prompt.set_defaults(handler=_learn_memory_prompt_training)
    search = add_parser(
        "memory-search", help="inspect the examples selected for a tool episode"
    )
    search.add_argument("memory", type=Path)
    search.add_argument("episode", type=Path)
    for retrieval in (tool_run, search):
        retrieval.add_argument(
            "--memory-top-k", type=int, help="maximum number of examples"
        )
        retrieval.add_argument(
            "--memory-bytes", type=int, help="maximum UTF-8 bytes of example context"
        )
    for retrieval in (tool_run, tool_replay, search):
        retrieval.add_argument(
            "--memory-embeddings",
            type=Path,
            help="fixed offline memory embedding table",
        )
    tool_run.set_defaults(handler=_run_tools)
    tool_replay.set_defaults(handler=_replay_tools)
    learn.set_defaults(handler=_learn_memory)
    search.set_defaults(handler=_search_memory)


def _tool_stage_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    stage = add_parser(
        "tool-stage", help="advance a local tool episode one attempt at a time"
    )
    replay = add_parser("replay-tool-stage", help="verify a saved tool episode prefix")
    for parser in (stage, replay):
        parser.add_argument("episode", type=Path)
        parser.add_argument("checkpoint", type=Path)
        parser.add_argument("--fixture", type=Path, required=True)
        parser.set_defaults(handler=_tool_stage)
    stage.add_argument("--resume", action="store_true", help="advance the saved prefix")
    stage.add_argument("--max-new-attempts", type=int, default=1)
    replay.add_argument("--trace", type=Path, help="export a completed tool transcript")


def _tool_workflow_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    run = add_parser(
        "tool-workflow-run", help="execute a local workflow from observed tool results"
    )
    replay = add_parser(
        "replay-tool-workflow", help="recompute and verify a local workflow trace"
    )
    for parser in (run, replay):
        for name in ("episode", "workflow", "inputs", "trace"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow)
    stage = add_parser("tool-workflow-stage", help="checkpoint local workflow attempts")
    verify_stage = add_parser(
        "replay-tool-workflow-stage", help="verify a workflow checkpoint prefix"
    )
    for parser in (stage, verify_stage):
        for name in ("episode", "workflow", "inputs", "checkpoint"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow_stage)
    stage.add_argument("--resume", action="store_true", help="advance the saved prefix")
    stage.add_argument("--max-new-attempts", type=int, default=1)
    verify_stage.add_argument(
        "--trace", type=Path, help="export a completed workflow trace"
    )


def _workflow_branch_review_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    review = add_parser(
        "tool-workflow-review-branches",
        help="show boolean decisions from a verified workflow trace",
    )
    replay = add_parser(
        "replay-tool-workflow-branch-review",
        help="verify a saved boolean workflow branch review",
    )
    for parser in (review, replay):
        for name in ("episode", "workflow", "inputs", "trace", "review"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow_branch_review)


def _workflow_plan_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    plan = add_parser(
        "tool-workflow-plan", help="bound local workflow resources before dispatch"
    )
    replay = add_parser(
        "replay-tool-workflow-plan", help="verify a saved workflow resource plan"
    )
    for parser in (plan, replay):
        for name in ("episode", "workflow", "inputs", "report"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow_plan)


def _workflow_export_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    bind = add_parser(
        "tool-workflow-bind", help="write the workflow's bound tool episode"
    )
    capture = add_parser(
        "tool-workflow-capture",
        help="export a verified workflow as a native reply fixture",
    )
    for parser in (bind, capture):
        for name in ("episode", "workflow", "inputs"):
            parser.add_argument(name, type=Path)
    bind.add_argument("bound_episode", type=Path)
    bind.set_defaults(handler=_tool_workflow_bind)
    capture.add_argument("trace", type=Path)
    capture.add_argument("fixture", type=Path)
    capture.set_defaults(handler=_tool_workflow_capture)


def _workflow_suite_export_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    bind = add_parser(
        "tool-workflow-suite-bind",
        help="export native answer and tool contracts from a workflow suite",
    )
    capture = add_parser(
        "tool-workflow-evaluation-capture",
        help="capture a verified suite in a native reply cache",
    )
    for parser in (bind, capture):
        for name in ("episode", "workflow", "suite"):
            parser.add_argument(name, type=Path)
    bind.add_argument("bound_suite", type=Path)
    bind.set_defaults(handler=_tool_workflow_suite_bind)
    capture.add_argument("report", type=Path)
    capture.add_argument("cache", type=Path)
    capture.set_defaults(handler=_tool_workflow_evaluation_capture)
    project = add_parser(
        "tool-workflow-project-cases",
        help="export graph cases from verified workflow observations",
    )
    verify_cases = add_parser(
        "replay-tool-workflow-projected-cases",
        help="verify graph cases against their workflow evaluation",
    )
    for parser in (project, verify_cases):
        for name in ("episode", "workflow", "suite", "report", "projection", "cases"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow_projected_cases)


def _tool_workflow_suite_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    evaluate = add_parser(
        "tool-workflow-evaluate", help="score observed local workflows on a task suite"
    )
    verify = add_parser(
        "replay-tool-workflow-evaluation",
        help="verify workflow task metrics and traces",
    )
    for parser in (evaluate, verify):
        for name in ("episode", "workflow", "suite", "report"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow_evaluation)
    diagnose = add_parser(
        "tool-workflow-diagnose",
        help="explain unmet task contracts in a verified workflow evaluation",
    )
    verify_diagnostics = add_parser(
        "replay-tool-workflow-diagnostics",
        help="verify the source evaluation and its case diagnoses",
    )
    for parser in (diagnose, verify_diagnostics):
        for name in ("episode", "workflow", "suite", "report", "diagnostics"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow_diagnostics)
    stage = add_parser(
        "tool-workflow-evaluate-stage",
        help="checkpoint a workflow suite after each attempt",
    )
    verify_stage = add_parser(
        "replay-tool-workflow-evaluation-stage",
        help="verify a workflow suite checkpoint",
    )
    for parser in (stage, verify_stage):
        for name in ("episode", "workflow", "suite", "checkpoint"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow_evaluation_stage)
    stage.add_argument(
        "--resume", action="store_true", help="advance a verified checkpoint"
    )
    stage.add_argument("--max-new-attempts", type=int, default=1)
    verify_stage.add_argument(
        "--report", type=Path, help="export a completed suite report"
    )


def _workflow_comparison_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    compare = add_parser(
        "tool-workflow-compare", help="compare two workflows on the same task suite"
    )
    replay = add_parser(
        "replay-tool-workflow-comparison",
        help="verify the paired workflow outcomes and costs",
    )
    for parser in (compare, replay):
        for name in ("episode", "baseline", "candidate", "suite", "report"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_workflow_comparison)


def _workflow_selection_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    select = add_parser(
        "tool-workflow-select",
        help="select a workflow on training tasks and measure heldout outcomes",
    )
    replay = add_parser(
        "replay-tool-workflow-selection",
        help="verify workflow selection and optionally export the frozen winner",
    )
    stage = add_parser(
        "tool-workflow-select-stage",
        help="checkpoint completed workflow selection trials",
    )
    replay_stage = add_parser(
        "replay-tool-workflow-selection-stage",
        help="verify a workflow selection checkpoint",
    )
    optimize = add_parser(
        "tool-workflow-optimize",
        help="select a workflow with a decision graph objective",
    )
    replay_objective = add_parser(
        "replay-tool-workflow-optimization",
        help="verify workflow utilities and optionally export the frozen winner",
    )
    optimize_stage = add_parser(
        "tool-workflow-optimize-stage",
        help="checkpoint completed trials bound to a workflow objective",
    )
    replay_objective_stage = add_parser(
        "replay-tool-workflow-optimization-stage",
        help="verify a graph-bound workflow checkpoint",
    )
    for parser in (optimize, replay_objective, optimize_stage, replay_objective_stage):
        parser.add_argument("graph", type=Path)
    for parser in (
        select,
        replay,
        stage,
        replay_stage,
        optimize,
        replay_objective,
        optimize_stage,
        replay_objective_stage,
    ):
        for name in ("episode", "baseline", "training", "holdout"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--candidate", action="append", type=Path, required=True)
        parser.add_argument(
            "--model-turn-budget", type=int, default=MAX_SELECTION_TURNS
        )
        parser.add_argument("--tool-call-budget", type=int, default=MAX_SELECTION_CALLS)
        parser.add_argument(
            "--plan-resources",
            action="store_true",
            help="reserve budgets using bound workflow paths",
        )
    for parser in (select, replay):
        parser.add_argument("report", type=Path)
        parser.set_defaults(handler=_tool_workflow_selection)
    for parser in (optimize, replay_objective):
        parser.add_argument("report", type=Path)
        parser.set_defaults(handler=_tool_workflow_optimization)
    for parser in (stage, replay_stage, optimize_stage, replay_objective_stage):
        parser.add_argument("checkpoint", type=Path)
        parser.set_defaults(handler=_tool_workflow_selection_stage)
    for parser in (stage, optimize_stage):
        parser.add_argument(
            "--resume", action="store_true", help="extend the verified trial prefix"
        )
        parser.add_argument("--max-new-trials", type=int, default=1)
    for parser in (replay_stage, replay_objective_stage):
        parser.add_argument(
            "--report-out", type=Path, help="export the completed selection report"
        )
    for parser in (replay, replay_objective):
        parser.add_argument(
            "--selected-out", type=Path, help="write the verified selected workflow"
        )


def _workflow_batch_optimization_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    optimize = add_parser(
        "tool-workflow-batch-optimize",
        help="propose and verify workflow call batches on disjoint task suites",
    )
    replay = add_parser(
        "replay-tool-workflow-batch-optimization",
        help="verify batch observations and optionally export the accepted workflow",
    )
    for parser in (optimize, replay):
        for name in ("episode", "baseline", "training", "holdout", "report"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
        parser.add_argument(
            "--max-group-size",
            type=int,
            default=_DEFAULT_GROUP_SIZE,
            help="maximum adjacent calls per proposed group",
        )
        parser.add_argument(
            "--model-turn-budget", type=int, default=MAX_SELECTION_TURNS
        )
        parser.add_argument("--tool-call-budget", type=int, default=MAX_SELECTION_CALLS)
        parser.add_argument(
            "--plan-resources",
            action="store_true",
            help="reserve budgets using bound workflow paths",
        )
        parser.set_defaults(handler=_tool_workflow_batch_optimization)
    replay.add_argument("--selected-out", type=Path, help="write the verified workflow")


def _reply_cache_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    capture = add_parser(
        "tool-reply-cache-capture",
        help="verify native transcripts and capture their model replies",
    )
    capture.add_argument("output", type=Path)
    capture.add_argument(
        "--record",
        action="append",
        nargs=2,
        metavar=("EPISODE", "TRANSCRIPT"),
        type=Path,
        required=True,
    )
    capture.set_defaults(handler=_capture_tool_reply_cache)
    merge = add_parser(
        "tool-reply-cache-merge", help="combine compatible request-bound reply tapes"
    )
    merge.add_argument("output", type=Path)
    merge.add_argument("caches", nargs="+", type=Path)
    merge.set_defaults(handler=_merge_tool_reply_cache)


def _evaluation_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    evaluate = add_parser(
        "tool-evaluate", help="score a suite with recorded model replies"
    )
    replay = add_parser(
        "replay-tool-evaluation", help="replay a suite's scores and tool results"
    )
    search = add_parser(
        "prompt-search", help="rank prompts on training cases and score on holdout"
    )
    verify = add_parser(
        "replay-prompt-search", help="verify prompt selection and holdout results"
    )
    for parser in (evaluate, replay):
        parser.add_argument("suite", type=Path)
        parser.set_defaults(handler=_tool_evaluation)
    for parser in (search, verify):
        parser.add_argument("settings", type=Path)
        parser.add_argument("training", type=Path)
        parser.add_argument("holdout", type=Path)
        parser.set_defaults(handler=_tool_prompt_search)

    _prompt_optimization_parsers(add_parser)
    _prompt_holdout_parsers(add_parser)
    for parser in (evaluate, search):
        parser.add_argument("fixtures", type=Path)
        parser.add_argument("report", type=Path)
        parser.add_argument(
            "--workers", type=int, default=1, help="parallel offline episode workers"
        )
        parser.add_argument(
            "--max-in-flight",
            type=int,
            help="maximum outstanding cases (default: workers)",
        )
    for parser in (replay, verify):
        parser.add_argument("report", type=Path)
        parser.add_argument(
            "--fixtures", type=Path, help="also verify the original reply cache"
        )

    _evaluation_stage_parsers(add_parser)
    _prompt_search_stage_parsers(add_parser)

    propose = add_parser(
        "prompt-propose", help="derive prompt repairs from verified failed examples"
    )
    repair = add_parser(
        "prompt-repair", help="evaluate proposed repairs on training and holdout"
    )
    replay_repair = add_parser(
        "replay-prompt-repair", help="verify prompt repair evidence"
    )
    for parser in (propose, repair, replay_repair):
        for argument in ("settings", "training", "baseline", "source_cache"):
            parser.add_argument(argument, type=Path)
        if parser is not propose:
            parser.add_argument("holdout", type=Path)
            parser.add_argument("trial_cache", type=Path)
        parser.add_argument("report", type=Path)
        parser.set_defaults(handler=_tool_prompt_repair)

    beam = add_parser(
        "tool-search",
        help="search captured tool branches with a beam or certified score bounds",
    )
    replay_beam = add_parser(
        "replay-tool-search", help="rebuild and verify an offline tool search"
    )
    for parser in (beam, replay_beam):
        for path in ("episode", "fixtures", "settings", "report"):
            parser.add_argument(path, type=Path)
        parser.set_defaults(handler=_tool_beam)


def _prompt_optimization_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    optimize = add_parser(
        "prompt-optimize", help="select a prompt using a decision graph objective"
    )
    replay = add_parser(
        "replay-prompt-optimization",
        help="verify prompt utility and selection evidence",
    )
    for parser in (optimize, replay):
        for path in ("graph", "settings", "training", "holdout", "fixtures", "report"):
            parser.add_argument(path, type=Path)
        parser.set_defaults(handler=_tool_prompt_optimization)
    optimize.add_argument("--workers", type=int, default=1)
    optimize.add_argument("--max-in-flight", type=int)


def _prompt_holdout_parsers(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    review = add_parser(
        "prompt-review-holdout",
        help="explain verified case changes for the selected prompt",
    )
    replay = add_parser(
        "replay-prompt-holdout-review", help="verify a case-level prompt holdout review"
    )
    for parser in (review, replay):
        for name in ("settings", "training", "holdout", "fixtures", "report", "review"):
            parser.add_argument(name, type=Path)
        parser.add_argument(
            "--graph", type=Path, help="objective used by prompt-optimize"
        )
        parser.set_defaults(handler=_tool_prompt_holdout_review)


def _evaluation_stage_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    stage = add_parser(
        "tool-evaluate-stage", help="advance a verified offline evaluation checkpoint"
    )
    replay = add_parser(
        "replay-tool-evaluation-stage", help="verify a saved evaluation prefix"
    )
    for parser in (stage, replay):
        parser.add_argument("suite", type=Path)
        parser.add_argument("fixtures", type=Path)
        parser.add_argument("checkpoint", type=Path)
        parser.set_defaults(handler=_tool_evaluation_stage)
    stage.add_argument("--resume", action="store_true", help="advance the saved prefix")
    stage.add_argument("--max-new-cases", type=int, default=1)
    stage.add_argument("--workers", type=int, default=1)
    stage.add_argument("--max-in-flight", type=int)
    replay.add_argument("--report", type=Path, help="export a completed evaluation")


def _prompt_search_stage_parsers(
    add_parser: Callable[..., argparse.ArgumentParser],
) -> None:
    stage = add_parser(
        "prompt-search-stage", help="save progress in offline prompt search"
    )
    replay = add_parser(
        "replay-prompt-search-stage",
        help="verify progress and export a completed prompt search",
    )
    optimize = add_parser(
        "prompt-optimize-stage",
        help="save progress in graph-scored prompt optimization",
    )
    replay_optimization = add_parser(
        "replay-prompt-optimization-stage",
        help="verify and export a graph-scored prompt search",
    )
    for parser in (stage, replay):
        parser.set_defaults(graph=None)
    for parser in (optimize, replay_optimization):
        parser.add_argument("graph", type=Path)
    for parser in (stage, replay, optimize, replay_optimization):
        for name in ("settings", "training", "holdout", "fixtures", "checkpoint"):
            parser.add_argument(name, type=Path)
        parser.set_defaults(handler=_tool_prompt_search_stage)
    for parser in (stage, optimize):
        parser.add_argument(
            "--resume", action="store_true", help="verify and extend saved cases"
        )
        parser.add_argument("--max-new-cases", type=int, default=1)
        parser.add_argument("--workers", type=int, default=1)
        parser.add_argument("--max-in-flight", type=int)
    for parser in (replay, replay_optimization):
        parser.add_argument(
            "--report", type=Path, help="export a completed search report"
        )
    extend = add_parser(
        "prompt-search-extend-cache",
        help="verify a saved search against an expanded reply cache",
    )
    for name in (
        "settings",
        "training",
        "holdout",
        "fixtures",
        "expanded",
        "checkpoint",
        "output",
    ):
        extend.add_argument(name, type=Path)
    extend.add_argument("--graph", type=Path, help="objective bound to the checkpoint")
    extend.set_defaults(handler=_extend_prompt_search_cache)


def _run(graph: DecisionGraph, cases: Path) -> Iterator[Trace]:
    for line, case in read_records(cases, Case.from_dict):
        try:
            yield run_case(graph, case)
        except ValueError as error:
            raise FormatError(f"{cases}:{line}: case {case.id!r}: {error}") from error


def _protect_inputs(output: Path, *inputs: Path) -> None:
    for source in inputs:
        if output.resolve() == source.resolve() or (
            output.exists() and source.exists() and output.samefile(source)
        ):
            raise FormatError(f"output would overwrite input {source}")


def _read_json(path: Path) -> object:
    try:
        return decode(path.read_bytes())
    except FormatError as error:
        raise FormatError(f"{path}: {error}") from error


def _run_episodes(
    graph: DecisionGraph, plan: RolloutPlan, path: Path
) -> Iterator[EpisodeTrace]:
    for line, episode in read_records(path, Episode.from_dict, id_label="episode"):
        try:
            yield run_episode(graph, plan, episode)
        except ValueError as error:
            raise FormatError(
                f"{path}:{line}: episode {episode.id!r}: {error}"
            ) from error


def _rollout(command: argparse.Namespace) -> dict[str, object]:
    graph = DecisionGraph.load(command.graph)
    plan = RolloutPlan.from_dict(graph, _read_json(command.plan))
    if command.command == "rollout":
        _protect_inputs(command.trace, command.graph, command.plan, command.episodes)
        traces = _run_episodes(graph, plan, command.episodes)
        return {"written": write_traces(command.trace, traces)}
    verified = 0
    for line, trace in read_records(
        command.trace, EpisodeTrace.from_dict, id_label="episode"
    ):
        try:
            verify_episode(graph, plan, trace)
        except ValueError as error:
            raise FormatError(
                f"{command.trace}:{line}: episode {trace.id!r}: {error}"
            ) from error
        verified += 1
    return {"verified": verified}


def _policy_batch(command: argparse.Namespace) -> dict[str, object]:
    manifest = PolicyBatchManifest.from_dict(
        _read_bounded_json(command.manifest, label="policy batch manifest")
    )
    if command.command == "policy-batch":
        _protect_inputs(command.report, command.manifest, command.checkpoint)
        _protect_inputs(command.checkpoint, command.manifest)
        report = run_policy_batch(
            manifest,
            command.checkpoint,
            workers=command.workers,
            max_in_flight=command.max_in_flight,
            max_new_jobs=command.max_new_jobs,
        )
        document = report.to_dict()
        if len(encode(document)) + 1 > _MAX_TOOL_DOCUMENT_BYTES:
            raise FormatError(
                "policy batch report exceeds the replay document size limit"
            )
        write_document(command.report, document)
    else:
        report = verify_policy_batch(
            manifest, _read_bounded_json(command.report, label="policy batch report")
        )
    return report.summary()


def _policy_training(command: argparse.Namespace) -> dict[str, object]:
    manifest = PolicyTrainingManifest.from_dict(
        _read_bounded_json(command.manifest, label="policy training manifest")
    )
    if command.command == "policy-train":
        _protect_inputs(command.report, command.manifest, command.checkpoint)
        _protect_inputs(command.checkpoint, command.manifest)
        report = run_policy_training(
            manifest,
            command.checkpoint,
            workers=command.workers,
            max_in_flight=command.max_in_flight,
            max_new_jobs=command.max_new_jobs,
        )
        document = report.to_dict()
        if len(encode(document)) + 1 > _MAX_TOOL_DOCUMENT_BYTES:
            raise FormatError(
                "policy training report exceeds the replay document size limit"
            )
        summary = report.summary(include_holdout_pairs=command.paired_holdout)
        write_document(command.report, document)
        return summary
    report = verify_policy_training(
        manifest, _read_bounded_json(command.report, label="policy training report")
    )
    return report.summary(include_holdout_pairs=command.paired_holdout)


def _policy(command: argparse.Namespace) -> dict[str, object]:
    graph = _read_json(command.graph)
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    if command.command == "policy-optimize":
        return optimize_policy(
            graph, environment, _read_json(command.settings)
        ).to_dict()
    policy = CategoricalPolicy(DecisionGraph.from_dict(graph), environment)
    if command.command == "policy-evaluate":
        return {
            "schema": "decisiongraph.policy-objective.v2",
            "graph_sha256": policy.graph.fingerprint,
            "environment_sha256": environment.fingerprint,
            "probabilities": {
                state: dict(values) for state, values in policy.probabilities.items()
            },
            **policy.objective(command.parameter).to_dict(),
        }
    return _policy_records(command, policy, (command.graph, command.environment))


class _TrajectoryPolicy(Protocol):
    def sample(self, episode_id: str, *, seed: int) -> PolicyEpisode: ...
    def verify(self, trace: PolicyEpisode) -> None: ...


def _policy_trace_records(
    path: Path, *, expected_source_sha256: str | None = None
) -> Iterator[tuple[int, PolicyEpisode]]:
    identities: set[str] = set()
    for line, episode in read_trace_episodes(
        path,
        max_bytes=None,
        label="policy traces",
        expected_source_sha256=expected_source_sha256,
    ):
        if episode.id in identities:
            raise FormatError(f"{path}:{line}: duplicate episode ID {episode.id!r}")
        identities.add(episode.id)
        yield line, episode


def _policy_records(
    command: argparse.Namespace,
    policy: _TrajectoryPolicy,
    inputs: tuple[Path, ...],
) -> dict[str, object]:
    if command.command in {"policy-sample", "neural-sample"}:
        _protect_inputs(command.trace, *inputs)
        count = integer(command.count, "episode count", 1, _MAX_SAMPLED_EPISODES)
        seed = integer(
            command.seed, "first policy seed", 0, MAX_POLICY_SEED - count + 1
        )
        traces = (
            policy.sample(f"episode-{index + 1}", seed=seed + index)
            for index in range(count)
        )
        return {"written": write_traces(command.trace, traces)}
    verified = 0
    for line, trace in _policy_trace_records(
        command.trace, expected_source_sha256=command.expected_source_sha256
    ):
        try:
            policy.verify(trace)
        except ValueError as error:
            raise FormatError(f"{command.trace}:{line}: {error}") from error
        verified += 1
    if not verified:
        raise FormatError(f"{command.trace}: policy trace has no episodes")
    return {"verified": verified}


def _policy_search(command: argparse.Namespace) -> dict[str, object]:
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    settings = BeamSearchSettings.from_dict(_read_json(command.settings))
    if command.command == "policy-search":
        _protect_inputs(command.report, command.environment, command.settings)
        report = search_policy_environment(environment, settings)
        write_traces(command.report, (report,))
        return report.summary()
    document = _read_bounded_json(command.report, label="policy search report")
    return verify_policy_search(environment, settings, document).summary()


def _policy_solve(command: argparse.Namespace) -> dict[str, object]:
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    settings = AdaptivePolicySettings.from_dict(_read_json(command.settings))
    if command.command == "policy-solve":
        _protect_inputs(command.report, command.environment, command.settings)
        report = solve_adaptive_policy(environment, settings)
        write_document(command.report, report.to_dict())
        return report.summary()
    document = _read_bounded_json(command.report, label="adaptive policy report")
    return verify_adaptive_policy(environment, settings, document).summary()


def _logged_policies(
    command: argparse.Namespace,
) -> tuple[CategoricalPolicy, CategoricalPolicy, Iterator[PolicyEpisode]]:
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    behavior = CategoricalPolicy(DecisionGraph.load(command.behavior), environment)
    target = CategoricalPolicy(DecisionGraph.load(command.target), environment)
    episodes = (
        episode
        for _, episode in _policy_trace_records(
            command.trace, expected_source_sha256=command.expected_source_sha256
        )
    )
    return behavior, target, episodes


def _off_policy(command: argparse.Namespace) -> dict[str, object]:
    behavior, target, episodes = _logged_policies(command)
    settings = OffPolicySettings.from_dict(_read_json(command.settings))
    if command.command == "policy-off-policy":
        _protect_inputs(
            command.report,
            command.behavior,
            command.target,
            command.environment,
            command.trace,
            command.settings,
        )
        report = evaluate_off_policy(behavior, target, episodes, settings)
        write_document(command.report, report.to_dict())
        return report.summary()
    document = _read_bounded_json(command.report, label="off-policy report")
    return verify_off_policy(behavior, target, episodes, settings, document).summary()


def _doubly_robust(command: argparse.Namespace) -> dict[str, object]:
    behavior, target, episodes = _logged_policies(command)
    model = PolicyEnvironment.from_dict(_read_json(command.model))
    settings = DoublyRobustSettings.from_dict(_read_json(command.settings))
    if command.command == "policy-doubly-robust":
        _protect_inputs(
            command.report,
            command.behavior,
            command.target,
            command.environment,
            command.model,
            command.trace,
            command.settings,
        )
        report = evaluate_doubly_robust(behavior, target, model, episodes, settings)
        write_document(command.report, report.to_dict())
        return report.summary()
    document = _read_bounded_json(command.report, label="doubly robust policy report")
    return verify_doubly_robust(
        behavior, target, model, episodes, settings, document
    ).summary()


def _trust_region(command: argparse.Namespace) -> dict[str, object]:
    graph = _read_json(command.graph)
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    settings = _read_json(command.settings)
    if command.command == "policy-trust-region":
        _protect_inputs(
            command.report, command.graph, command.environment, command.settings
        )
        report = optimize_trust_region(graph, environment, settings)
        write_document(command.report, report.to_dict())
    else:
        document = _read_bounded_json(
            command.report, label="policy trust-region report"
        )
        report = verify_trust_region(graph, environment, settings, document)
    return {
        "accepted_updates": len(report.updates),
        "selected": report.selected.to_dict(),
        "stop_reason": report.stop_reason,
    }


def _neural(command: argparse.Namespace) -> dict[str, object]:
    try:
        from .neural import NeuralCheckpoint, PolicyTrainer, TrainerSpec, evaluate_actor
        from .neural.checkpoint import MAX_CHECKPOINT_STEPS
        from .neural.training import MAX_TRAIN_CALL_STEPS
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "neural policies require PyTorch. Install decisiongraph[neural]."
        ) from error

    if command.command == "neural-train":
        _protect_inputs(command.checkpoint, command.settings, *command.environments)
        spec = TrainerSpec.from_dict(_read_json(command.settings))
        original = (
            NeuralCheckpoint.load(command.resume)
            if command.resume is not None
            else None
        )
        start = original.completed_steps if original is not None else 0
        maximum = min(MAX_TRAIN_CALL_STEPS, MAX_CHECKPOINT_STEPS - start)
        steps = integer(command.steps, "training steps", 1, maximum)
        every = (
            integer(
                command.checkpoint_every, "checkpoint interval", 1, MAX_TRAIN_CALL_STEPS
            )
            if command.checkpoint_every is not None
            else steps
        )
        trainer = PolicyTrainer(
            spec, _environments(command.environments), checkpoint=original
        )
        baseline = trainer.evaluate()
        final = baseline
        remaining = steps
        while remaining:
            count = min(every, remaining)
            trainer.fit(count)
            final = trainer.evaluate()
            trainer.checkpoint().save(command.checkpoint)
            remaining -= count
        return {
            "schema": "decisiongraph.neural-training-report.v2",
            "completed_steps": trainer.completed_steps,
            "updates": steps,
            "baseline": baseline.to_dict(),
            "final": final.to_dict(),
        }
    saved = NeuralCheckpoint.load(command.checkpoint)
    actor = saved.actor()
    if command.command == "neural-evaluate":
        return evaluate_actor(actor, _environments(command.environments)).to_dict()
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    return _policy_records(
        command, actor.bind(environment), (command.checkpoint, command.environment)
    )


def _neural_policy_training(command: argparse.Namespace) -> dict[str, object]:
    try:
        from .neural import (
            NeuralOnPolicyManifest,
            run_neural_on_policy_training,
            verify_neural_on_policy_training,
        )
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "neural policies require PyTorch. Install decisiongraph[neural]."
        ) from error

    manifest = NeuralOnPolicyManifest.from_dict(
        _read_bounded_json(command.manifest, label="neural on-policy manifest")
    )
    if command.command == "replay-neural-policy-train":
        raw = _read_bounded_json(command.report, label="neural on-policy report")
        return verify_neural_on_policy_training(manifest, raw).summary(
            include_reuse_diagnostics=True, include_holdout_pairs=command.paired_holdout
        )
    _protect_inputs(command.checkpoint, command.manifest)
    _protect_inputs(command.report, command.manifest, command.checkpoint)
    if command.actor is not None:
        _protect_inputs(
            command.actor, command.manifest, command.checkpoint, command.report
        )
    report = run_neural_on_policy_training(
        manifest,
        command.checkpoint,
        workers=command.workers,
        max_in_flight=command.max_in_flight,
        max_new_jobs=command.max_new_jobs,
    )
    summary = report.summary(
        include_reuse_diagnostics=True, include_holdout_pairs=command.paired_holdout
    )
    write_document(command.report, report.to_dict())
    if command.actor is not None:
        report.actor_checkpoint.save(command.actor)
    return summary


def _environments(paths: Sequence[Path]) -> list[PolicyEnvironment]:
    environments = []
    for path in paths:
        try:
            environments.append(PolicyEnvironment.from_dict(_read_json(path)))
        except FormatError as error:
            raise FormatError(f"invalid environment {path}: {error}") from error
    return environments


def _replay_buffer(command: argparse.Namespace) -> dict[str, object]:
    try:
        from .neural import NeuralCheckpoint, ReplayBuffer
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "experience replay requires PyTorch. Install decisiongraph[neural]."
        ) from error

    if command.command == "replay-buffer-init":
        return ReplayBuffer.create(command.buffer, capacity=command.capacity).summary()
    buffer = ReplayBuffer(command.buffer)
    if command.command == "replay-buffer-status":
        return buffer.summary()
    _protect_inputs(
        command.buffer, command.behavior, command.environment, command.trace
    )
    checkpoint = NeuralCheckpoint.load(command.behavior)
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    inserted = buffer.append_file(
        checkpoint,
        environment,
        command.trace,
        max_bytes=None,
        expected_source_sha256=command.expected_source_sha256,
    )
    return {**buffer.summary(), "inserted": inserted}


def _train_from_replay(command: argparse.Namespace) -> dict[str, object]:
    try:
        from .neural import ReplayBuffer, ReplayCheckpoint, ReplayTrainer, TrainerSpec
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "experience replay requires PyTorch. Install decisiongraph[neural]."
        ) from error

    _protect_inputs(
        command.checkpoint, command.settings, command.buffer, *command.environments
    )
    original = (
        ReplayCheckpoint.load(command.resume) if command.resume is not None else None
    )
    trainer = ReplayTrainer(
        TrainerSpec.from_dict(_read_json(command.settings)),
        _environments(command.environments),
        ReplayBuffer(command.buffer),
        checkpoint=original,
        priority_alpha=command.priority_alpha,
    )
    before = trainer.evaluate()
    updates = trainer.fit(command.steps)
    after = trainer.evaluate()
    trainer.checkpoint().save(command.checkpoint)
    return {
        "buffer_sha256": trainer.buffer_fingerprint,
        "completed_steps": trainer.completed_steps,
        "updates": len(updates),
        "baseline": before.to_dict(),
        "final": after.to_dict(),
    }


def _evaluate_replay_checkpoint(command: argparse.Namespace) -> dict[str, object]:
    try:
        from .neural import ReplayCheckpoint, evaluate_actor
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "experience replay requires PyTorch. Install decisiongraph[neural]."
        ) from error

    actor = ReplayCheckpoint.load(command.checkpoint).actor()
    return evaluate_actor(actor, _environments(command.environments)).to_dict()


def _adaptive_replay(command: argparse.Namespace) -> dict[str, object]:
    try:
        from .neural import (
            AdaptiveReplayCheckpoint,
            AdaptiveReplaySettings,
            AdaptiveReplayTrainer,
            ReplayBuffer,
            TrainerSpec,
            evaluate_actor,
        )
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "adaptive replay requires PyTorch. Install decisiongraph[neural]."
        ) from error

    environments = _environments(command.environments)
    if command.command == "neural-adaptive-replay-evaluate":
        actor = AdaptiveReplayCheckpoint.load(command.checkpoint).actor()
        return evaluate_actor(
            actor, sorted(environments, key=lambda item: item.fingerprint)
        ).to_dict()
    _protect_inputs(
        command.checkpoint,
        command.settings,
        command.sampler,
        command.buffer,
        *command.environments,
    )
    original = (
        AdaptiveReplayCheckpoint.load(command.resume)
        if command.resume is not None
        else None
    )
    trainer = AdaptiveReplayTrainer(
        TrainerSpec.from_dict(_read_json(command.settings)),
        environments,
        ReplayBuffer(command.buffer),
        settings=AdaptiveReplaySettings.from_dict(_read_json(command.sampler)),
        checkpoint=original,
    )
    before = trainer.evaluate()
    updates = trainer.fit(command.steps)
    after = trainer.evaluate()
    sampling = trainer.sampling_plan().summary()
    trainer.checkpoint().save(command.checkpoint)
    return {
        "buffer_sha256": trainer.buffer_fingerprint,
        "completed_steps": trainer.completed_steps,
        "updates": len(updates),
        "baseline": before.to_dict(),
        "final": after.to_dict(),
        "next_batch": sampling,
    }


def _conservative_replay(command: argparse.Namespace) -> dict[str, object]:
    try:
        from .neural import (
            AdaptiveReplaySettings,
            ConservativeReplayCheckpoint,
            ConservativeReplaySettings,
            ConservativeReplayTrainer,
            ReplayBuffer,
            TrainerSpec,
            evaluate_actor,
        )
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "conservative replay requires PyTorch. Install decisiongraph[neural]."
        ) from error

    environments = _environments(command.environments)
    if command.command == "neural-conservative-replay-evaluate":
        actor = ConservativeReplayCheckpoint.load(command.checkpoint).actor()
        return evaluate_actor(
            actor, sorted(environments, key=lambda item: item.fingerprint)
        ).to_dict()
    _protect_inputs(
        command.checkpoint,
        command.settings,
        command.sampler,
        command.guard,
        command.buffer,
        *command.environments,
    )
    original = (
        ConservativeReplayCheckpoint.load(command.resume)
        if command.resume is not None
        else None
    )
    trainer = ConservativeReplayTrainer(
        TrainerSpec.from_dict(_read_json(command.settings)),
        environments,
        ReplayBuffer(command.buffer),
        sampler=AdaptiveReplaySettings.from_dict(_read_json(command.sampler)),
        settings=ConservativeReplaySettings.from_dict(_read_json(command.guard)),
        checkpoint=original,
    )
    before = trainer.evaluate()
    attempted = trainer.fit(command.steps)
    after = trainer.evaluate()
    trainer.checkpoint().save(command.checkpoint)
    return {
        "buffer_sha256": trainer.buffer_fingerprint,
        "completed_steps": trainer.completed_steps,
        "updates": sum(item.accepted is not None for item in attempted),
        "attempts": len(attempted),
        "baseline": before.to_dict(),
        "final": after.to_dict(),
        "last_attempt": attempted[-1].to_dict(),
    }


def _read_bounded_json(path: Path, *, label: str) -> object:
    limit = _MAX_TOOL_DOCUMENT_BYTES + 1
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        initial = min(opened.st_size + 1, limit) if S_ISREG(opened.st_mode) else limit
        payload = handle.read(initial)
        # The size hint avoids reserving the full limit for small files. A full
        # initial read can mean the file grew or its size was unavailable.
        if len(payload) == initial and initial < limit:
            payload += handle.read(limit - initial)
    if len(payload) >= limit:
        raise FormatError(f"{path}: {label} exceeds {_MAX_TOOL_DOCUMENT_BYTES:,} bytes")
    try:
        return decode(payload)
    except FormatError as error:
        raise FormatError(f"{path}: {error}") from error


def _read_tool_json(path: Path) -> object:
    return _read_bounded_json(path, label="tool document")


def _capture_tool_reply_cache(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(command.output, *(path for pair in command.record for path in pair))
    cache = ToolReplyCache.capture(
        (
            ToolEpisode.from_dict(_read_tool_json(episode)),
            ToolTranscript.from_dict(_read_tool_json(trace)),
        )
        for episode, trace in command.record
    )
    _write_tool_document(command.output, cache.to_dict(), "tool reply cache")
    return {"cache_sha256": cache.fingerprint, "episodes": cache.episode_count}


def _merge_tool_reply_cache(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(command.output, *command.caches)
    cache = ToolReplyCache.merge(
        ToolReplyCache.from_dict(_read_tool_json(path)) for path in command.caches
    )
    _write_tool_document(command.output, cache.to_dict(), "tool reply cache")
    return {"cache_sha256": cache.fingerprint, "episodes": cache.episode_count}


def _tool_beam(command: argparse.Namespace) -> dict[str, object]:
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    fixtures = ToolSearchFixtures.from_dict(_read_tool_json(command.fixtures))
    settings = ToolSearchSettings.from_dict(_read_tool_json(command.settings))
    if command.command == "tool-search":
        _protect_inputs(
            command.report, command.episode, command.fixtures, command.settings
        )
        report = search_tool_episode(episode, fixtures, settings)
        document = report.to_dict()
        if len(encode(document)) + 1 > _MAX_TOOL_DOCUMENT_BYTES:
            raise FormatError(
                f"tool search report exceeds {_MAX_TOOL_DOCUMENT_BYTES:,} bytes"
            )
        write_document(command.report, document)
    else:
        report = verify_tool_search(
            episode, fixtures, settings, _read_tool_json(command.report)
        )
    return report.summary()


def _tool_evaluation(command: argparse.Namespace) -> dict[str, object]:
    suite = ToolSuite.from_dict(_read_tool_json(command.suite))
    if command.command == "tool-evaluate":
        _protect_inputs(command.report, command.suite, command.fixtures)
        fixtures = ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
        evaluated = evaluate_tools(
            suite,
            fixtures,
            workers=command.workers,
            max_in_flight=command.max_in_flight,
        )
        write_traces(command.report, (evaluated,))
        return evaluated.summary()
    original = (
        ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
        if command.fixtures is not None
        else None
    )
    return verify_tool_evaluation(
        suite,
        _read_tool_json(command.report),
        fixtures=original,
    ).summary()


def _tool_evaluation_stage(command: argparse.Namespace) -> dict[str, object]:
    suite = ToolSuite.from_dict(_read_tool_json(command.suite))
    fixtures = ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
    if command.command == "tool-evaluate-stage":
        _protect_inputs(command.checkpoint, command.suite, command.fixtures)
        previous = (
            ToolEvaluationCheckpoint.from_dict(_read_tool_json(command.checkpoint))
            if command.resume
            else None
        )
        checkpoint = advance_tool_evaluation(
            suite,
            fixtures,
            resume=previous,
            max_new_cases=command.max_new_cases,
            workers=command.workers,
            max_in_flight=command.max_in_flight,
        )
        write_document(command.checkpoint, checkpoint.to_dict())
    else:
        checkpoint = ToolEvaluationCheckpoint.from_dict(
            _read_tool_json(command.checkpoint)
        )
        verify_tool_evaluation_checkpoint(suite, fixtures, checkpoint)
        if command.report is not None:
            _protect_inputs(
                command.report, command.suite, command.fixtures, command.checkpoint
            )
            write_traces(command.report, (checkpoint.report(),))
    return checkpoint.summary()


def _tool_prompt_optimization(command: argparse.Namespace) -> dict[str, object]:
    graph = DecisionGraph.from_dict(_read_tool_json(command.graph))
    settings = PromptSearchSettings.from_dict(_read_tool_json(command.settings))
    training = ToolSuite.from_dict(_read_tool_json(command.training))
    holdout = ToolSuite.from_dict(_read_tool_json(command.holdout))
    fixtures = ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
    if command.command == "prompt-optimize":
        _protect_inputs(
            command.report,
            command.graph,
            command.settings,
            command.training,
            command.holdout,
            command.fixtures,
        )
        result = optimize_tool_prompts(
            graph,
            settings,
            training,
            holdout,
            fixtures,
            workers=command.workers,
            max_in_flight=command.max_in_flight,
        )
        write_document(command.report, result.to_dict())
    else:
        result = verify_tool_prompt_optimization(
            graph,
            settings,
            training,
            holdout,
            fixtures,
            _read_tool_json(command.report),
        )
    return result.summary()


def _tool_prompt_search(command: argparse.Namespace) -> dict[str, object]:
    settings = PromptSearchSettings.from_dict(_read_tool_json(command.settings))
    training = ToolSuite.from_dict(_read_tool_json(command.training))
    holdout = ToolSuite.from_dict(_read_tool_json(command.holdout))
    if command.command == "prompt-search":
        _protect_inputs(
            command.report,
            command.settings,
            command.training,
            command.holdout,
            command.fixtures,
        )
        fixtures = ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
        searched = search_tool_prompts(
            settings,
            training,
            holdout,
            fixtures,
            workers=command.workers,
            max_in_flight=command.max_in_flight,
        )
        write_traces(command.report, (searched,))
        return searched.summary()
    original = (
        ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
        if command.fixtures is not None
        else None
    )
    return verify_tool_prompt_search(
        settings,
        training,
        holdout,
        _read_tool_json(command.report),
        fixtures=original,
    ).summary()


def _tool_prompt_search_stage(command: argparse.Namespace) -> dict[str, object]:
    inputs: tuple[Path, ...] = (
        command.settings,
        command.training,
        command.holdout,
        command.fixtures,
    )
    settings = PromptSearchSettings.from_dict(_read_tool_json(command.settings))
    training = ToolSuite.from_dict(_read_tool_json(command.training))
    holdout = ToolSuite.from_dict(_read_tool_json(command.holdout))
    fixtures = ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
    graph = None
    if command.graph is not None:
        inputs += (command.graph,)
        graph = DecisionGraph.from_dict(_read_tool_json(command.graph))
    if command.command in {"prompt-search-stage", "prompt-optimize-stage"}:
        advance = (
            iter_tool_prompt_search
            if graph is None
            else partial(iter_tool_prompt_optimization, graph)
        )
        _protect_inputs(command.checkpoint, *inputs)
        previous = (
            ToolPromptSearchCheckpoint.from_dict(_read_tool_json(command.checkpoint))
            if command.resume
            else None
        )
        for checkpoint in advance(
            settings,
            training,
            holdout,
            fixtures,
            resume=previous,
            max_new_cases=command.max_new_cases,
            workers=command.workers,
            max_in_flight=command.max_in_flight,
        ):
            _write_tool_document(
                command.checkpoint, checkpoint.to_dict(), "prompt search checkpoint"
            )
    else:
        checkpoint = ToolPromptSearchCheckpoint.from_dict(
            _read_tool_json(command.checkpoint)
        )
        verify = (
            verify_tool_prompt_search_checkpoint
            if graph is None
            else partial(verify_tool_prompt_optimization_checkpoint, graph)
        )
        report = verify(settings, training, holdout, fixtures, checkpoint)
        if command.report is not None:
            _protect_inputs(command.report, *inputs, command.checkpoint)
            if report is None:
                raise FormatError("prompt search checkpoint is incomplete")
            write_traces(command.report, (report,))
    return checkpoint.summary()


def _extend_prompt_search_cache(command: argparse.Namespace) -> dict[str, object]:
    paths: tuple[Path, ...] = (
        command.settings,
        command.training,
        command.holdout,
        command.fixtures,
        command.expanded,
        command.checkpoint,
    )
    objective = None
    if command.graph is not None:
        paths += (command.graph,)
        objective = DecisionGraph.from_dict(_read_tool_json(command.graph))
    _protect_inputs(command.output, *paths)
    checkpoint = extend_prompt_search_cache(
        PromptSearchSettings.from_dict(_read_tool_json(command.settings)),
        ToolSuite.from_dict(_read_tool_json(command.training)),
        ToolSuite.from_dict(_read_tool_json(command.holdout)),
        ToolReplyCache.from_dict(_read_tool_json(command.fixtures)),
        ToolPromptSearchCheckpoint.from_dict(_read_tool_json(command.checkpoint)),
        expanded=ToolReplyCache.from_dict(_read_tool_json(command.expanded)),
        objective=objective,
    )
    _write_tool_document(
        command.output, checkpoint.to_dict(), "prompt search checkpoint"
    )
    return checkpoint.summary()


def _tool_prompt_repair(command: argparse.Namespace) -> dict[str, object]:
    settings = PromptRepairSettings.from_dict(_read_tool_json(command.settings))
    training = ToolSuite.from_dict(_read_tool_json(command.training))
    baseline = _read_tool_json(command.baseline)
    source = ToolReplyCache.from_dict(_read_tool_json(command.source_cache))
    inputs = [
        command.settings,
        command.training,
        command.baseline,
        command.source_cache,
    ]
    if command.command == "prompt-propose":
        _protect_inputs(command.report, *inputs)
        proposals = propose_tool_prompts(settings, training, baseline, source)
        write_document(command.report, proposals.to_dict())
        return proposals.summary()

    holdout = ToolSuite.from_dict(_read_tool_json(command.holdout))
    trials = ToolReplyCache.from_dict(_read_tool_json(command.trial_cache))
    if command.command == "prompt-repair":
        _protect_inputs(command.report, *inputs, command.holdout, command.trial_cache)
        report = repair_tool_prompts(
            settings, training, holdout, baseline, source, trials
        )
        write_document(command.report, report.to_dict())
    else:
        recorded = _read_tool_json(command.report)
        report = verify_tool_prompt_repair(
            settings, training, holdout, baseline, source, trials, recorded
        )
    return report.summary()


def _tool_prompt_holdout_review(command: argparse.Namespace) -> dict[str, object]:
    paths: tuple[Path, ...] = (
        command.settings,
        command.training,
        command.holdout,
        command.fixtures,
        command.report,
    )
    objective = None
    if command.graph is not None:
        paths += (command.graph,)
        objective = DecisionGraph.from_dict(_read_tool_json(command.graph))
    settings = PromptSearchSettings.from_dict(_read_tool_json(command.settings))
    training = ToolSuite.from_dict(_read_tool_json(command.training))
    holdout = ToolSuite.from_dict(_read_tool_json(command.holdout))
    fixtures = ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
    report = _read_tool_json(command.report)
    if command.command == "prompt-review-holdout":
        _protect_inputs(command.review, *paths)
        result = review_tool_prompt_holdout(
            settings, training, holdout, fixtures, report, objective=objective
        )
        _write_tool_document(command.review, result.to_dict(), "prompt holdout review")
    else:
        result = verify_tool_prompt_holdout_review(
            settings,
            training,
            holdout,
            fixtures,
            report,
            _read_tool_json(command.review),
            objective=objective,
        )
    return result.summary()


def _learn_memory(command: argparse.Namespace) -> dict[str, object]:
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    store = MemoryStore(command.memory)
    _protect_inputs(command.memory, command.episode, command.trace, command.feedback)
    transcript = ToolTranscript.from_dict(_read_tool_json(command.trace))
    feedback = MemoryFeedback.from_dict(_read_tool_json(command.feedback))
    entry, added = store.learn(episode, transcript, feedback)
    return {
        "added": added,
        "demonstration_sha256": entry.demonstration.id,
        "mean_reward": float(entry.quality),
        "ratings": len(entry.ratings),
    }


def _learn_memory_evaluation(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(command.memory, command.suite, command.fixtures, command.report)
    suite = ToolSuite.from_dict(_read_tool_json(command.suite))
    fixtures = ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
    report = _read_tool_json(command.report)
    return learn_tool_evaluation(
        MemoryStore(command.memory), suite, fixtures, report
    ).to_dict()


def _learn_memory_prompt_training(command: argparse.Namespace) -> dict[str, object]:
    paths: tuple[Path, ...] = (
        command.settings,
        command.training,
        command.holdout,
        command.fixtures,
        command.checkpoint,
    )
    objective = None
    if command.graph is not None:
        paths += (command.graph,)
        objective = DecisionGraph.from_dict(_read_tool_json(command.graph))
    _protect_inputs(command.memory, *paths)
    settings = PromptSearchSettings.from_dict(_read_tool_json(command.settings))
    training = ToolSuite.from_dict(_read_tool_json(command.training))
    holdout = ToolSuite.from_dict(_read_tool_json(command.holdout))
    fixtures = ToolReplyCache.from_dict(_read_tool_json(command.fixtures))
    checkpoint = ToolPromptSearchCheckpoint.from_dict(
        _read_tool_json(command.checkpoint)
    )
    return learn_frozen_prompt_training(
        MemoryStore(command.memory),
        settings,
        training,
        holdout,
        fixtures,
        checkpoint,
        objective=objective,
    ).to_dict()


def _replay_tools(command: argparse.Namespace) -> dict[str, object]:
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    store = MemoryStore(command.memory) if command.memory is not None else None
    embeddings = _read_memory_embeddings(command.memory_embeddings)
    if store is None and embeddings is not None:
        raise FormatError("verifying an embedding table requires --memory")
    transcript = ToolTranscript.from_dict(_read_tool_json(command.trace))
    verify_tool_episode(episode, transcript)
    if store is not None:
        if transcript.memory is None:
            raise FormatError("recorded tool episode has no memory selection")
        store.verify_selection(episode, transcript.memory, embeddings=embeddings)
    return {"verified": 1, **transcript.summary()}


def _read_memory_embeddings(path: Path | None) -> MemoryEmbeddingTable | None:
    return (
        MemoryEmbeddingTable.from_dict(_read_tool_json(path))
        if path is not None
        else None
    )


def _select_tool_memory(
    command: argparse.Namespace, episode: ToolEpisode
) -> MemorySelection | None:
    if command.memory is None:
        if command.memory_embeddings is not None:
            raise FormatError("memory embeddings require --memory")
        if command.memory_top_k is not None or command.memory_bytes is not None:
            raise FormatError("memory retrieval limits require --memory")
        return None
    defaults = RetrievalLimits()
    limits = RetrievalLimits(
        defaults.top_k if command.memory_top_k is None else command.memory_top_k,
        defaults.max_bytes if command.memory_bytes is None else command.memory_bytes,
    )
    return MemoryStore(command.memory).select(
        episode, limits, embeddings=_read_memory_embeddings(command.memory_embeddings)
    )


def _search_memory(command: argparse.Namespace) -> dict[str, object]:
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    selection = _select_tool_memory(command, episode)
    assert selection is not None
    return selection.to_dict()


def _tool_transport(command: argparse.Namespace) -> ModelTransport:
    if command.fixture is not None:
        if command.api_key_env is not None or command.timeout is not None:
            raise FormatError("HTTP token and timeout options require --base-url")
        return FixtureTransport.from_dict(_read_tool_json(command.fixture))
    key = None
    if command.api_key_env is not None:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", command.api_key_env) is None:
            raise FormatError("API key variable must be an environment variable name")
        key = os.environ.get(command.api_key_env)
        if not key:
            raise FormatError("the named API key variable is unset or empty")
    timeout = 20.0 if command.timeout is None else command.timeout
    return ChatCompletionsTransport(command.base_url, api_key=key, timeout=timeout)


def _run_tools(command: argparse.Namespace) -> dict[str, object]:
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    if command.memory_embeddings is not None and command.fixture is None:
        raise FormatError("offline memory embeddings require --fixture")
    selection = _select_tool_memory(command, episode)
    _protect_inputs(
        command.trace,
        command.episode,
        *(
            path
            for path in (command.memory, command.fixture, command.memory_embeddings)
            if path is not None
        ),
    )
    transcript = run_tool_episode(episode, _tool_transport(command), memory=selection)
    write_traces(command.trace, (transcript,))
    return transcript.summary()


def _tool_stage(command: argparse.Namespace) -> dict[str, object]:
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    fixture = ToolFixture.from_dict(_read_tool_json(command.fixture))
    if command.command == "tool-stage":
        _protect_inputs(command.checkpoint, command.episode, command.fixture)
        previous = (
            ToolFixtureProgress.from_dict(_read_tool_json(command.checkpoint))
            if command.resume
            else None
        )
        for progress in iter_tool_fixture(
            episode,
            fixture,
            resume=previous,
            max_new_attempts=command.max_new_attempts,
        ):
            _write_tool_document(
                command.checkpoint, progress.to_dict(), "tool episode checkpoint"
            )
    else:
        progress = ToolFixtureProgress.from_dict(_read_tool_json(command.checkpoint))
        verify_tool_fixture_progress(episode, fixture, progress)
        if command.trace is not None:
            _protect_inputs(
                command.trace, command.episode, command.fixture, command.checkpoint
            )
            write_traces(command.trace, (progress.transcript(),))
    return progress.summary()


def _bound_workflow(command: argparse.Namespace) -> BoundToolWorkflow:
    return bind_tool_workflow(
        ToolEpisode.from_dict(_read_tool_json(command.episode)),
        ToolWorkflow.from_dict(_read_tool_json(command.workflow)),
        _read_tool_json(command.inputs),
    )


def _tool_workflow(command: argparse.Namespace) -> dict[str, object]:
    bound = _bound_workflow(command)
    if command.command == "tool-workflow-run":
        _protect_inputs(
            command.trace, command.episode, command.workflow, command.inputs
        )
        trace = run_tool_workflow(bound)
        _write_tool_document(command.trace, trace.to_dict(), "tool workflow trace")
        return trace.summary()
    trace = ToolWorkflowTrace.from_dict(_read_tool_json(command.trace))
    verify_tool_workflow(bound, trace)
    return {"verified": 1, **trace.summary()}


def _tool_workflow_branch_review(command: argparse.Namespace) -> dict[str, object]:
    bound = _bound_workflow(command)
    trace = ToolWorkflowTrace.from_dict(_read_tool_json(command.trace))
    if command.command == "tool-workflow-review-branches":
        _protect_inputs(
            command.review,
            command.episode,
            command.workflow,
            command.inputs,
            command.trace,
        )
        review = review_tool_workflow_branches(bound, trace)
        _write_tool_document(
            command.review, review.to_dict(), "tool workflow branch review"
        )
    else:
        review = verify_tool_workflow_branch_review(
            bound, trace, _read_tool_json(command.review)
        )
    return review.summary()


def _tool_workflow_plan(command: argparse.Namespace) -> dict[str, object]:
    if command.command == "tool-workflow-plan":
        _protect_inputs(
            command.report, command.episode, command.workflow, command.inputs
        )
        plan = plan_tool_workflow(_bound_workflow(command))
        document = plan.to_dict()
        _write_tool_document(command.report, document, "tool workflow plan")
        return document
    plan = verify_tool_workflow_plan(
        _bound_workflow(command), _read_tool_json(command.report)
    )
    return {"verified": 1, **plan.to_dict()}


def _tool_workflow_bind(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(
        command.bound_episode, command.episode, command.workflow, command.inputs
    )
    bound = _bound_workflow(command)
    _write_tool_document(
        command.bound_episode, bound.episode.to_dict(), "bound tool episode"
    )
    return {
        "id": bound.episode.id,
        "episode_sha256": bound.episode.fingerprint,
        "binding_sha256": bound.fingerprint,
    }


def _tool_workflow_capture(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(
        command.fixture,
        command.episode,
        command.workflow,
        command.inputs,
        command.trace,
    )
    bound = _bound_workflow(command)
    trace = ToolWorkflowTrace.from_dict(_read_tool_json(command.trace))
    fixture = capture_tool_workflow(bound, trace)
    _write_tool_document(command.fixture, fixture.to_dict(), "workflow fixture")
    return {
        "episode_sha256": bound.episode.fingerprint,
        "fixture_sha256": fixture.fingerprint,
        "attempts": len(trace.transcript.attempts),
    }


def _write_tool_document(path: Path, document: dict[str, object], label: str) -> None:
    if len(encode(document)) + 1 > _MAX_TOOL_DOCUMENT_BYTES:
        raise FormatError(f"{label} exceeds the document size limit")
    write_document(path, document)


def _tool_workflow_stage(command: argparse.Namespace) -> dict[str, object]:
    bound = _bound_workflow(command)
    sources = (command.episode, command.workflow, command.inputs)
    if command.command == "tool-workflow-stage":
        _protect_inputs(command.checkpoint, *sources)
        previous = (
            ToolWorkflowProgress.from_dict(_read_tool_json(command.checkpoint))
            if command.resume
            else None
        )
        for progress in iter_tool_workflow(
            bound, resume=previous, max_new_attempts=command.max_new_attempts
        ):
            _write_tool_document(
                command.checkpoint, progress.to_dict(), "tool workflow checkpoint"
            )
    else:
        progress = ToolWorkflowProgress.from_dict(_read_tool_json(command.checkpoint))
        verify_tool_workflow_progress(bound, progress)
        if command.trace is not None:
            _protect_inputs(command.trace, *sources, command.checkpoint)
            _write_tool_document(
                command.trace, progress.trace().to_dict(), "tool workflow trace"
            )
    return progress.summary()


def _read_workflow_suite(
    command: argparse.Namespace,
) -> tuple[ToolEpisode, ToolWorkflow, ToolWorkflowSuite]:
    return (
        ToolEpisode.from_dict(_read_tool_json(command.episode)),
        ToolWorkflow.from_dict(_read_tool_json(command.workflow)),
        ToolWorkflowSuite.from_dict(_read_tool_json(command.suite)),
    )


def _tool_workflow_suite_bind(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(
        command.bound_suite, command.episode, command.workflow, command.suite
    )
    bound = bind_tool_workflow_suite(*_read_workflow_suite(command))
    _write_tool_document(command.bound_suite, bound.to_dict(), "bound tool suite")
    return {
        "suite": bound.id,
        "suite_sha256": bound.fingerprint,
        "cases": len(bound.cases),
    }


def _tool_workflow_evaluation_capture(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(
        command.cache, command.episode, command.workflow, command.suite, command.report
    )
    episode, workflow, suite = _read_workflow_suite(command)
    cache = capture_tool_workflow_evaluation(
        episode, workflow, suite, _read_tool_json(command.report)
    )
    _write_tool_document(command.cache, cache.to_dict(), "workflow reply cache")
    return {
        "cache_sha256": cache.fingerprint,
        "suite_sha256": suite.fingerprint,
        "cases": len(suite.cases),
    }


def _tool_workflow_projected_cases(command: argparse.Namespace) -> dict[str, object]:
    exporting = command.command == "tool-workflow-project-cases"
    if exporting:
        _protect_inputs(
            command.cases,
            command.episode,
            command.workflow,
            command.suite,
            command.report,
            command.projection,
        )
    source = (
        *_read_workflow_suite(command),
        WorkflowCaseProjection.from_dict(_read_tool_json(command.projection)),
        _read_tool_json(command.report),
    )
    if exporting:
        projected = project_tool_workflow_cases(*source)
        write_traces(command.cases, projected.cases)
        return projected.summary()
    cases = (case for _, case in read_records(command.cases, Case.from_dict))
    checked = verify_projected_workflow_cases(*source, cases)
    return {"verified": len(checked.cases), **checked.summary()}


def _tool_workflow_evaluation(command: argparse.Namespace) -> dict[str, object]:
    episode, workflow, suite = _read_workflow_suite(command)
    if command.command == "tool-workflow-evaluate":
        _protect_inputs(
            command.report, command.episode, command.workflow, command.suite
        )
        report = evaluate_tool_workflow(episode, workflow, suite)
        _write_tool_document(command.report, report.to_dict(), "workflow evaluation")
        return report.summary()
    report = verify_tool_workflow_evaluation(
        episode, workflow, suite, _read_tool_json(command.report)
    )
    return {"verified": len(report.results), **report.summary()}


def _tool_workflow_diagnostics(command: argparse.Namespace) -> dict[str, object]:
    episode, workflow, suite = _read_workflow_suite(command)
    sources = (episode, workflow, suite, _read_tool_json(command.report))
    if command.command == "tool-workflow-diagnose":
        _protect_inputs(
            command.diagnostics,
            command.episode,
            command.workflow,
            command.suite,
            command.report,
        )
        result = diagnose_tool_workflow_evaluation(*sources)
        _write_tool_document(
            command.diagnostics, result.to_dict(), "workflow diagnostics"
        )
        return result.summary()
    result = verify_tool_workflow_diagnostics(
        *sources, _read_tool_json(command.diagnostics)
    )
    return {"verified": len(result.cases), **result.summary()}


def _tool_workflow_evaluation_stage(command: argparse.Namespace) -> dict[str, object]:
    episode, workflow, suite = _read_workflow_suite(command)
    sources = (command.episode, command.workflow, command.suite)
    if command.command == "tool-workflow-evaluate-stage":
        _protect_inputs(command.checkpoint, *sources)
        previous = (
            ToolWorkflowSuiteProgress.from_dict(_read_tool_json(command.checkpoint))
            if command.resume
            else None
        )
        for progress in iter_tool_workflow_suite(
            episode,
            workflow,
            suite,
            resume=previous,
            max_new_attempts=command.max_new_attempts,
        ):
            _write_tool_document(
                command.checkpoint, progress.to_dict(), "workflow suite checkpoint"
            )
    else:
        progress = ToolWorkflowSuiteProgress.from_dict(
            _read_tool_json(command.checkpoint)
        )
        if command.report is None:
            verify_tool_workflow_suite_progress(episode, workflow, suite, progress)
        else:
            _protect_inputs(command.report, *sources, command.checkpoint)
            report = complete_tool_workflow_suite(episode, workflow, suite, progress)
            _write_tool_document(
                command.report, report.to_dict(), "workflow evaluation"
            )
    return progress.summary()


def _tool_workflow_comparison(command: argparse.Namespace) -> dict[str, object]:
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    baseline = ToolWorkflow.from_dict(_read_tool_json(command.baseline))
    candidate = ToolWorkflow.from_dict(_read_tool_json(command.candidate))
    suite = ToolWorkflowSuite.from_dict(_read_tool_json(command.suite))
    if command.command == "tool-workflow-compare":
        _protect_inputs(
            command.report,
            command.episode,
            command.baseline,
            command.candidate,
            command.suite,
        )
        report = compare_tool_workflows(episode, baseline, candidate, suite)
        _write_tool_document(command.report, report.to_dict(), "workflow comparison")
        return report.summary()
    report = verify_tool_workflow_comparison(
        episode, baseline, candidate, suite, _read_tool_json(command.report)
    )
    return {"verified": len(report.baseline.results), **report.summary()}


def _read_workflow_selection(
    command: argparse.Namespace,
) -> tuple[
    ToolEpisode,
    ToolWorkflow,
    tuple[ToolWorkflow, ...],
    ToolWorkflowSuite,
    ToolWorkflowSuite,
    WorkflowSelectionLimits,
]:
    integer(len(command.candidate), "workflow candidate count", 1, MAX_CANDIDATES)
    limits = WorkflowSelectionLimits(
        command.model_turn_budget,
        command.tool_call_budget,
        plan_resources=command.plan_resources,
    )
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    baseline = ToolWorkflow.from_dict(_read_tool_json(command.baseline))
    candidates = tuple(
        ToolWorkflow.from_dict(_read_tool_json(path)) for path in command.candidate
    )
    training = ToolWorkflowSuite.from_dict(_read_tool_json(command.training))
    holdout = ToolWorkflowSuite.from_dict(_read_tool_json(command.holdout))
    return episode, baseline, candidates, training, holdout, limits


def _workflow_selection_sources(command: argparse.Namespace) -> tuple[Path, ...]:
    return (
        command.episode,
        command.baseline,
        command.training,
        command.holdout,
        *command.candidate,
    )


def _tool_workflow_selection(command: argparse.Namespace) -> dict[str, object]:
    episode, baseline, candidates, training, holdout, limits = _read_workflow_selection(
        command
    )
    sources = _workflow_selection_sources(command)
    if command.command == "tool-workflow-select":
        _protect_inputs(command.report, *sources)
        report = select_tool_workflow(
            episode, baseline, candidates, training, holdout, limits=limits
        )
        _write_tool_document(command.report, report.to_dict(), "workflow selection")
        return report.summary()
    if command.selected_out is not None:
        _protect_inputs(command.selected_out, *sources, command.report)
    report = verify_tool_workflow_selection(
        episode,
        baseline,
        candidates,
        training,
        holdout,
        _read_tool_json(command.report),
        limits=limits,
    )
    if command.selected_out is not None:
        winner = (baseline, *candidates)[report.selected_index]
        _write_tool_document(
            command.selected_out, winner.to_dict(), "selected workflow"
        )
    return {"verified": len(report.training), **report.summary()}


def _tool_workflow_optimization(command: argparse.Namespace) -> dict[str, object]:
    graph = DecisionGraph.from_dict(_read_tool_json(command.graph))
    episode, baseline, candidates, training, holdout, limits = _read_workflow_selection(
        command
    )
    arguments = (graph, episode, baseline, candidates, training, holdout)
    sources = (command.graph, *_workflow_selection_sources(command))
    if command.command == "tool-workflow-optimize":
        _protect_inputs(command.report, *sources)
        result = optimize_tool_workflows(*arguments, limits=limits)
        _write_tool_document(command.report, result.to_dict(), "workflow optimization")
        return result.summary()
    if command.selected_out is not None:
        _protect_inputs(command.selected_out, *sources, command.report)
    result = verify_tool_workflow_optimization(
        *arguments, _read_tool_json(command.report), limits=limits
    )
    if command.selected_out is not None:
        winner = (baseline, *candidates)[result.selection.selected_index]
        _write_tool_document(
            command.selected_out, winner.to_dict(), "selected workflow"
        )
    return {"verified": len(result.training), **result.summary()}


def _tool_workflow_selection_stage(command: argparse.Namespace) -> dict[str, object]:
    episode, baseline, candidates, training, holdout, limits = _read_workflow_selection(
        command
    )
    arguments = (episode, baseline, candidates, training, holdout)
    sources = _workflow_selection_sources(command)
    objective = None
    if (graph_path := getattr(command, "graph", None)) is not None:
        objective = DecisionGraph.from_dict(_read_tool_json(graph_path))
        sources = (graph_path, *sources)
    if command.command in {
        "tool-workflow-select-stage",
        "tool-workflow-optimize-stage",
    }:
        _protect_inputs(command.checkpoint, *sources)
        previous = (
            ToolWorkflowSelectionCheckpoint.from_dict(
                _read_tool_json(command.checkpoint)
            )
            if command.resume
            else None
        )
        for progress in iter_tool_workflow_selection(
            *arguments,
            limits=limits,
            resume=previous,
            max_new_trials=command.max_new_trials,
            objective=objective,
        ):
            _write_tool_document(
                command.checkpoint, progress.to_dict(), "workflow selection checkpoint"
            )
        return progress.summary()

    progress = ToolWorkflowSelectionCheckpoint.from_dict(
        _read_tool_json(command.checkpoint)
    )
    if command.report_out is None:
        next(
            iter_tool_workflow_selection(
                *arguments,
                limits=limits,
                resume=progress,
                max_new_trials=0,
                objective=objective,
            )
        )
    else:
        _protect_inputs(command.report_out, *sources, command.checkpoint)
        if objective is None:
            document = complete_tool_workflow_selection(
                *arguments, progress, limits=limits
            ).to_dict()
        else:
            document = complete_tool_workflow_optimization(
                objective, *arguments, progress, limits=limits
            ).to_dict()
        _write_tool_document(command.report_out, document, "workflow selection")
    return progress.summary()


def _tool_workflow_batch_optimization(command: argparse.Namespace) -> dict[str, object]:
    sources = (command.episode, command.baseline, command.training, command.holdout)
    arguments = (
        ToolEpisode.from_dict(_read_tool_json(command.episode)),
        ToolWorkflow.from_dict(_read_tool_json(command.baseline)),
        ToolWorkflowSuite.from_dict(_read_tool_json(command.training)),
        ToolWorkflowSuite.from_dict(_read_tool_json(command.holdout)),
    )
    limits = WorkflowSelectionLimits(
        command.model_turn_budget,
        command.tool_call_budget,
        plan_resources=command.plan_resources,
    )
    if command.command == "tool-workflow-batch-optimize":
        _protect_inputs(command.report, *sources)
        result = optimize_tool_workflow_batches(
            *arguments,
            max_candidates=command.max_candidates,
            max_group_size=command.max_group_size,
            limits=limits,
        )
        _write_tool_document(
            command.report, result.to_dict(), "workflow batch optimization"
        )
        return result.summary()
    if command.selected_out is not None:
        _protect_inputs(command.selected_out, *sources, command.report)
    result = verify_tool_workflow_batch_optimization(
        *arguments,
        _read_tool_json(command.report),
        max_candidates=command.max_candidates,
        max_group_size=command.max_group_size,
        limits=limits,
    )
    if command.selected_out is not None:
        _write_tool_document(
            command.selected_out, result.workflow.to_dict(), "selected workflow"
        )
    return {"verified": 1 + len(result.training), **result.summary()}


def _bind_graph_tool(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(command.bound_episode, command.episode, command.graph)
    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    declaration = {
        "name": command.name,
        "operation": "graph",
        "description": command.description,
        "output": command.graph_output,
        "graph": _read_tool_json(command.graph),
    }
    updated = ToolEpisode.from_dict({
        **episode.to_dict(),
        "tools": [*(tool.to_dict() for tool in episode.tools), declaration],
    })
    graph = updated.tools[-1].graph
    assert graph is not None
    document = updated.to_dict()
    if len(encode(document)) + 1 > _MAX_TOOL_DOCUMENT_BYTES:
        raise FormatError("bound tool episode exceeds the document size limit")
    write_document(command.bound_episode, document)
    return {
        "episode_sha256": updated.fingerprint,
        "tool": command.name,
        "graph_output": graph.output,
        "graph_sha256": graph.graph.fingerprint,
        "binding_sha256": graph.fingerprint,
    }


def _graph_inspect(command: argparse.Namespace) -> dict[str, object]:
    graph = DecisionGraph.load(command.graph)
    return {
        "graph_sha256": graph.fingerprint,
        "inputs": dict(graph.input_kinds),
        "outputs": dict(graph.output_kinds),
    }


def _graph_fit(command: argparse.Namespace) -> dict[str, object]:
    inputs: tuple[Path, ...] = (command.graph, command.training, command.settings)
    if command.holdout is not None:
        inputs = (*inputs, command.holdout)
    graph = _read_tool_json(command.graph)
    settings = _read_tool_json(command.settings)
    training = (case for _, case in read_records(command.training, Case.from_dict))
    holdout = (
        (case for _, case in read_records(command.holdout, Case.from_dict))
        if command.holdout is not None
        else None
    )
    if command.command == "fit-literals":
        _protect_inputs(command.report, *inputs)
        result = fit_literals(graph, training, settings, holdout=holdout)
        write_document(command.report, result.to_dict())
        return result.summary()
    if command.graph_out is not None:
        _protect_inputs(command.graph_out, *inputs, command.report)
    result = verify_literal_fit(
        graph, training, settings, _read_tool_json(command.report), holdout=holdout
    )
    if command.graph_out is not None:
        write_document(command.graph_out, result.graph)
    return {"verified": len(result.updates) + 1, **result.summary()}


def _graph_fit_stage(command: argparse.Namespace) -> dict[str, object]:
    sources: tuple[Path, ...] = (command.graph, command.training, command.settings)
    graph = _read_tool_json(command.graph)
    settings = _read_tool_json(command.settings)
    training = (case for _, case in read_records(command.training, Case.from_dict))
    if command.command == "fit-literals-stage":
        _protect_inputs(command.checkpoint, *sources)
        resume = (
            LiteralFitCheckpoint.from_dict(_read_tool_json(command.checkpoint))
            if command.resume
            else None
        )
        for progress in iter_literal_fit(
            graph,
            training,
            settings,
            resume=resume,
            max_new_updates=command.max_new_updates,
        ):
            write_document(command.checkpoint, progress.to_dict())
        return progress.summary()
    progress = LiteralFitCheckpoint.from_dict(_read_tool_json(command.checkpoint))
    if command.report_out is None and command.holdout is None:
        verified = next(
            iter_literal_fit(
                graph, training, settings, resume=progress, max_new_updates=0
            )
        )
        return verified.summary()
    holdout = None
    if command.holdout is not None:
        holdout = (case for _, case in read_records(command.holdout, Case.from_dict))
        sources = (*sources, command.holdout)
    if command.report_out is not None:
        _protect_inputs(command.report_out, *sources, command.checkpoint)
    report = complete_literal_fit(graph, training, settings, progress, holdout=holdout)
    if command.report_out is not None:
        write_document(command.report_out, report.to_dict())
    return report.summary()


def _graph_fit_search(command: argparse.Namespace) -> dict[str, object]:
    sources: tuple[Path, ...] = (
        command.graph,
        command.training,
        command.settings,
        command.sweep,
    )
    if command.holdout is not None:
        sources = (*sources, command.holdout)
    graph = _read_tool_json(command.graph)
    settings = _read_tool_json(command.settings)
    sweep = _read_tool_json(command.sweep)
    training = (case for _, case in read_records(command.training, Case.from_dict))
    holdout = (
        (case for _, case in read_records(command.holdout, Case.from_dict))
        if command.holdout is not None
        else None
    )
    if command.command == "fit-literals-search":
        _protect_inputs(command.report, *sources)
        result = search_literal_fits(graph, training, settings, sweep, holdout=holdout)
        _write_tool_document(command.report, result.to_dict(), "literal fit search")
        return result.summary()
    if command.graph_out is not None:
        _protect_inputs(command.graph_out, *sources, command.report)
    result = verify_literal_fit_search(
        graph,
        training,
        settings,
        sweep,
        _read_tool_json(command.report),
        holdout=holdout,
    )
    if command.graph_out is not None:
        write_document(command.graph_out, result.selected.graph)
    return {"verified": len(result.trials), **result.summary()}


def _case_folds(command: argparse.Namespace) -> dict[str, object]:
    if command.command == "case-folds":
        _protect_inputs(command.report, command.cases, command.settings)
    elif command.command == "case-fold-export":
        _protect_inputs(command.output, command.cases, command.settings, command.report)

    cases = (case for _, case in read_records(command.cases, Case.from_dict))
    settings = _read_tool_json(command.settings)
    if command.command == "case-folds":
        result = partition_case_folds(cases, settings)
        _write_tool_document(command.report, result.to_dict(), "case fold report")
        return result.summary()
    result = verify_case_folds(cases, settings, _read_tool_json(command.report))
    if command.command == "case-fold-export":
        training, validation = result.split(command.fold)
        cohort = training if command.cohort == "training" else validation
        return {
            "fold": command.fold,
            "cohort": command.cohort,
            "written": write_traces(command.output, cohort),
        }
    return {"verified": len(result.folds), **result.summary()}


def _graph_fit_selection(command: argparse.Namespace) -> dict[str, object]:
    sources: tuple[Path, ...] = (
        command.graph,
        command.training,
        command.validation,
        command.settings,
    )
    holdout = None
    if command.holdout is not None:
        sources = (*sources, command.holdout)
        holdout = (case for _, case in read_records(command.holdout, Case.from_dict))
    fitting = (
        _read_tool_json(command.graph),
        (case for _, case in read_records(command.training, Case.from_dict)),
        (case for _, case in read_records(command.validation, Case.from_dict)),
        _read_tool_json(command.settings),
    )
    if command.command == "fit-literals-select":
        _protect_inputs(command.report, *sources)
        result = select_literal_fit(
            *fitting, holdout=holdout, patience=command.patience
        )
        _write_tool_document(command.report, result.to_dict(), "literal fit selection")
        return result.summary()
    if command.graph_out is not None:
        _protect_inputs(command.graph_out, *sources, command.report)
    result = verify_literal_fit_selection(
        *fitting,
        _read_tool_json(command.report),
        holdout=holdout,
        patience=command.patience,
    )
    if command.graph_out is not None:
        write_document(command.graph_out, result.graph)
    return {"verified": len(result.points), **result.summary()}


def _graph_gradient(command: argparse.Namespace) -> dict[str, object]:
    graph = DecisionGraph.load(command.graph)
    request = GradientRequest.from_dict(
        _read_bounded_json(command.request, label="gradient request")
    )
    if command.command == "gradient":
        _protect_inputs(command.report, command.graph, command.request)
        report = evaluate_gradient(graph, request)
        document = report.to_dict()
        if len(encode(document)) + 1 > _MAX_TOOL_DOCUMENT_BYTES:
            raise FormatError("gradient report exceeds the replay document size limit")
        write_document(command.report, document)
    else:
        raw = _read_bounded_json(command.report, label="gradient report")
        report = verify_gradient_report(graph, request, raw)
    return report.summary()


def _compile_modules(command: argparse.Namespace) -> dict[str, object]:
    _protect_inputs(command.graph, command.manifest)
    modules = ModuleGraph.load(command.manifest)
    write_document(command.graph, modules.to_graph_dict())
    return {
        "entry": modules.entry,
        "module_graph_sha256": modules.fingerprint,
        "graph_sha256": modules.graph.fingerprint,
        "parameters": dict(modules.parameters),
    }


def _graph_run(command: argparse.Namespace) -> dict[str, object]:
    graph = DecisionGraph.load(command.graph)
    _protect_inputs(command.trace, command.graph, command.cases)
    return {"written": write_traces(command.trace, _run(graph, command.cases))}


def _graph_traces(path: Path, graph: DecisionGraph | None) -> Iterator[Trace]:
    for line, trace in read_records(path, Trace.from_dict):
        if graph is not None:
            try:
                verify_trace(graph, trace)
            except ValueError as error:
                raise FormatError(f"{path}:{line}: {error}") from error
        yield trace


def _graph_replay(command: argparse.Namespace) -> dict[str, object]:
    traces = _graph_traces(command.trace, DecisionGraph.load(command.graph))
    return {"verified": sum(1 for _ in traces)}


def _graph_score(command: argparse.Namespace) -> Mapping[str, object]:
    graph = DecisionGraph.load(command.verify_graph) if command.verify_graph else None
    scores = score_traces(
        _graph_traces(command.trace, graph),
        abs_tol=command.abs_tol,
        rel_tol=command.rel_tol,
    ).to_dict()
    if graph is None:
        return scores
    return {**scores, "verified_graph_sha256": graph.fingerprint}


def _graph_compare_traces(command: argparse.Namespace) -> dict[str, object]:
    return compare_traces(
        command.baseline, command.candidate, details=command.details
    )


def _graph_summarize_traces(command: argparse.Namespace) -> dict[str, object]:
    return summarize_traces(command.trace)


def _graph_tune(command: argparse.Namespace) -> dict[str, object]:
    cases = (case for _, case in read_records(command.cases, Case.from_dict))
    holdout = (
        (case for _, case in read_records(command.holdout, Case.from_dict))
        if command.holdout is not None
        else None
    )
    return tune_literals(
        _read_json(command.graph),
        cases,
        _read_json(command.sweep),
        holdout=holdout,
    ).to_dict()


def _score_rollouts(command: argparse.Namespace) -> dict[str, object]:
    traces = (
        item
        for _, item in read_records(
            command.trace, EpisodeTrace.from_dict, id_label="episode"
        )
    )
    return score_episodes(traces).to_dict()


def main(argv: Sequence[str] | None = None) -> int:
    command = _parser().parse_args(argv)
    try:
        print(encode(command.handler(command)))
    except (OSError, ValueError) as error:
        print(f"decisiongraph: {error}", file=sys.stderr)
        return 1
    return 0
