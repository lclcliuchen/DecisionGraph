"""DecisionGraph, a local decision experiment runner."""

__version__ = "2.0.0"

from .adaptive import (
    AdaptivePolicyReport,
    AdaptivePolicySettings,
    solve_adaptive_policy,
    verify_adaptive_policy,
)
from .case_folds import (
    CaseFold,
    CaseFoldSettings,
    GroupedCaseFolds,
    partition_case_folds,
    verify_case_folds,
)
from .composition import ModuleGraph, ModuleOrigin
from .decision import DecisionGraph, Evaluation, EvaluationError, Step
from .doubly_robust import (
    DoublyRobustReport,
    DoublyRobustSettings,
    evaluate_doubly_robust,
    verify_doubly_robust,
)
from .experiment import (
    ReplayMismatch,
    ReplayMismatchError,
    Score,
    run_case,
    score_traces,
    verify_trace,
)
from .gradient_report import (
    GradientReport,
    GradientRequest,
    evaluate_gradient,
    verify_gradient_report,
)
from .gradients import (
    EvaluatedGradient,
    GraphAdjoints,
    ReverseGradient,
    directional_derivatives,
)
from .graph_summary import summarize_graph
from .literal_fit import (
    LiteralFitHoldout,
    LiteralFitPoint,
    LiteralFitReport,
    LiteralFitStop,
    fit_literals,
    verify_literal_fit,
)
from .literal_fit_checkpoint import (
    LiteralFitCheckpoint,
    complete_literal_fit,
    iter_literal_fit,
)
from .literal_fit_search import (
    LiteralFitSearch,
    LiteralFitSearchHoldout,
    LiteralFitTrial,
    search_literal_fits,
    verify_literal_fit_search,
)
from .literal_fit_validation import (
    LiteralFitSelection,
    LiteralValidationPoint,
    select_literal_fit,
    verify_literal_fit_selection,
)
from .off_policy import (
    OffPolicyReport,
    OffPolicySettings,
    evaluate_off_policy,
    verify_off_policy,
)
from .policy import CategoricalPolicy, PolicyEnvironment, PolicyObjective
from .policy_batch import (
    PolicyBatchManifest,
    PolicyBatchReport,
    run_policy_batch,
    verify_policy_batch,
)
from .policy_optimizer import PolicyOptimization, PolicyUpdate, optimize_policy
from .policy_pairing import (
    HoldoutReturnPair,
    PairedHoldoutReturns,
    pair_holdout_returns,
)
from .policy_records import PolicyEpisode, PolicyStep
from .policy_training import (
    PolicyTrainingManifest,
    PolicyTrainingReport,
    run_policy_training,
    verify_policy_training,
)
from .records import Case, Trace
from .trace_diff import compare_traces
from .trace_summary import summarize_traces
from .rollout import (
    Episode,
    EpisodeTrace,
    RolloutPlan,
    RolloutScore,
    run_episode,
    score_episodes,
    verify_episode,
)
from .trust_region import (
    PolicyFisher,
    TrustRegionReport,
    TrustRegionSettings,
    optimize_trust_region,
    policy_fisher,
    verify_trust_region,
)
from .tuning import HoldoutResult, SweepResult, Trial, tune_literals
from .values import FormatError, Kind, Value

__all__ = [
    "__version__",
    "AdaptivePolicyReport",
    "AdaptivePolicySettings",
    "Case",
    "CaseFold",
    "CaseFoldSettings",
    "CategoricalPolicy",
    "DecisionGraph",
    "DoublyRobustReport",
    "DoublyRobustSettings",
    "Episode",
    "EpisodeTrace",
    "EvaluatedGradient",
    "Evaluation",
    "EvaluationError",
    "FormatError",
    "GradientReport",
    "GradientRequest",
    "GraphAdjoints",
    "GroupedCaseFolds",
    "HoldoutResult",
    "HoldoutReturnPair",
    "Kind",
    "LiteralFitCheckpoint",
    "LiteralFitHoldout",
    "LiteralFitPoint",
    "LiteralFitReport",
    "LiteralFitSearch",
    "LiteralFitSearchHoldout",
    "LiteralFitSelection",
    "LiteralFitStop",
    "LiteralFitTrial",
    "LiteralValidationPoint",
    "ModuleGraph",
    "ModuleOrigin",
    "OffPolicyReport",
    "OffPolicySettings",
    "PairedHoldoutReturns",
    "PolicyBatchManifest",
    "PolicyBatchReport",
    "PolicyEnvironment",
    "PolicyEpisode",
    "PolicyFisher",
    "PolicyObjective",
    "PolicyOptimization",
    "PolicyStep",
    "PolicyTrainingManifest",
    "PolicyTrainingReport",
    "PolicyUpdate",
    "ReplayMismatch",
    "ReplayMismatchError",
    "ReverseGradient",
    "RolloutPlan",
    "RolloutScore",
    "Score",
    "Step",
    "SweepResult",
    "Trace",
    "Trial",
    "TrustRegionReport",
    "TrustRegionSettings",
    "Value",
    "compare_traces",
    "complete_literal_fit",
    "directional_derivatives",
    "evaluate_doubly_robust",
    "evaluate_gradient",
    "evaluate_off_policy",
    "fit_literals",
    "iter_literal_fit",
    "optimize_policy",
    "optimize_trust_region",
    "pair_holdout_returns",
    "partition_case_folds",
    "policy_fisher",
    "run_case",
    "run_episode",
    "run_policy_batch",
    "run_policy_training",
    "score_episodes",
    "score_traces",
    "search_literal_fits",
    "select_literal_fit",
    "solve_adaptive_policy",
    "summarize_graph",
    "summarize_traces",
    "tune_literals",
    "verify_adaptive_policy",
    "verify_case_folds",
    "verify_doubly_robust",
    "verify_episode",
    "verify_gradient_report",
    "verify_literal_fit",
    "verify_literal_fit_search",
    "verify_literal_fit_selection",
    "verify_off_policy",
    "verify_policy_batch",
    "verify_policy_training",
    "verify_trace",
    "verify_trust_region",
]
