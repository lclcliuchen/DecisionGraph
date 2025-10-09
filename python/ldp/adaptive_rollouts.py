"""Execute seeded trajectories from a verified state-adaptive policy."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path

from .adaptive import (
    _CONTEXT,
    AdaptivePolicyReport,
    AdaptivePolicySettings,
    verify_adaptive_policy,
)
from .experiment import ReplayMismatch
from .formats import document_hash, encode, fields
from .policy import PolicyEnvironment, _sample_trajectory, _verify_trajectory
from .policy_records import MAX_POLICY_SEED, PolicyEpisode, _digest
from .records import record_id, write_document, write_traces
from .values import FormatError, integer

_COMPARISON_REPORT_SCHEMA = "ldp.adaptive-policy-rollout-comparison-report.v2"


@dataclass(frozen=True, slots=True, init=False)
class AdaptiveRolloutPolicy:
    """A replayable policy bound to a recomputed, sealed finite-horizon plan."""

    environment: PolicyEnvironment
    plan: AdaptivePolicyReport

    def __init__(
        self,
        environment: PolicyEnvironment,
        settings: AdaptivePolicySettings,
        saved_report: object,
    ) -> None:
        plan = verify_adaptive_policy(environment, settings, saved_report)
        object.__setattr__(self, "environment", environment)
        object.__setattr__(self, "plan", plan)

    @property
    def fingerprint(self) -> str:
        return self.plan.fingerprint

    def sample(self, episode_id: str, *, seed: int) -> PolicyEpisode:
        """Sample the plan's selected actions and each weighted outcome."""
        return _sample_trajectory(
            self.environment,
            episode_id,
            seed,
            fingerprint=self.fingerprint,
            horizon=self.plan.horizon,
            probability_row=lambda state, step: {self.plan.action(state, step): 1.0},
        )

    def verify(self, trace: PolicyEpisode) -> None:
        """Replay one trajectory against this plan and its original environment."""
        _verify_trajectory(
            trace,
            self.fingerprint,
            self.environment.fingerprint,
            lambda: self.sample(trace.id, seed=trace.seed),
        )

    def explain(
        self, trace: PolicyEpisode, *, step: int | None = None
    ) -> dict[str, object]:
        """Explain the sealed decision and sampled outcome of a verified episode."""
        self.verify(trace)
        return _explain_verified(self, trace, step)


def _decimal_text(value: Decimal) -> str:
    return str(value.normalize()) if value else "0"


def _explain_step(
    policy: AdaptiveRolloutPolicy, trace: PolicyEpisode, ordinal: int
) -> dict[str, object]:
    observed = trace.steps[ordinal]
    decision = policy.plan.decision(observed.state, ordinal)
    selected = Decimal(decision.selected.comparison_value)
    if observed.next_state is None:
        continuation = Decimal(0)
        ending = "terminal"
    elif ordinal + 1 == policy.plan.horizon:
        continuation = Decimal(0)
        ending = "horizon"
    else:
        next_action = policy.plan.decision(observed.next_state, ordinal + 1).selected
        continuation = Decimal(next_action.comparison_value)
        ending = None
    discount = Decimal(policy.environment.discount)
    outcome_value = discount.fma(continuation, Decimal(observed.reward))
    return {
        "step": ordinal,
        "observed": observed.to_dict(),
        "ending": ending,
        "chosen_expected_return": _decimal_text(selected),
        "outcome_continuation_return": _decimal_text(continuation),
        "outcome_expected_return": _decimal_text(outcome_value),
        "outcome_deviation": _decimal_text(outcome_value - selected),
        "actions": [
            {
                **score.to_dict(),
                "value_gap_from_chosen": _decimal_text(
                    selected - Decimal(score.comparison_value)
                ),
            }
            for score in decision.actions
        ],
    }


def _explain_verified(
    policy: AdaptiveRolloutPolicy, trace: PolicyEpisode, step: int | None
) -> dict[str, object]:
    ordinals = (
        range(len(trace.steps))
        if step is None
        else (integer(step, "adaptive trace step", 0, len(trace.steps) - 1),)
    )
    with localcontext(_CONTEXT):
        steps = [_explain_step(policy, trace, ordinal) for ordinal in ordinals]
    return {
        "schema": "ldp.adaptive-policy-episode-explanation.v2",
        "policy_sha256": policy.fingerprint,
        "environment_sha256": policy.environment.fingerprint,
        "settings_sha256": policy.plan.settings_fingerprint,
        "episode_id": trace.id,
        "seed": trace.seed,
        "discounted_return": trace.discounted_return,
        "termination": "terminal" if trace.terminated else "horizon",
        "horizon": policy.plan.horizon,
        "steps": steps,
    }


def _checked_cohort(
    policy: AdaptiveRolloutPolicy, path: Path, expected: str | None
) -> tuple[tuple[PolicyEpisode, ...], dict[str, object]]:
    from .policy_trace_corpus import _read_file

    if expected is not None:
        _digest(expected, "expected source SHA-256")
    episodes, digest = _read_file(path, policy)
    if expected is not None and digest != expected:
        raise ReplayMismatch(
            f"{path}: policy trace source SHA-256 differs from expected digest"
        )
    return episodes, {
        "graph_sha256": policy.fingerprint,
        "settings_sha256": policy.plan.settings_fingerprint,
        "source_trace_sha256": digest,
    }


def _checked_explanation(
    policy: AdaptiveRolloutPolicy,
    path: Path,
    identity: str,
    step: int | None,
    expected: str | None,
) -> dict[str, object]:
    from .policy_trace_corpus import _visit_file

    matched: PolicyEpisode | None = None

    def select(episode: PolicyEpisode) -> None:
        nonlocal matched
        if episode.id == identity:
            matched = episode

    digest = _visit_file(path, policy, select, expected_source_sha256=expected)
    if matched is None:
        raise FormatError(f"adaptive traces have no episode {identity!r}")
    return {
        **_explain_verified(policy, matched, step),
        "source_trace_sha256": digest,
    }


def compare_adaptive_rollouts(
    baseline: AdaptiveRolloutPolicy,
    candidate: AdaptiveRolloutPolicy,
    baseline_trace: str | Path,
    candidate_trace: str | Path,
    *,
    expected_source_sha256: str | None = None,
    expected_candidate_source_sha256: str | None = None,
) -> dict[str, object]:
    """Pair verified logs from two plans on the same environment and horizon."""
    from .policy_trace_compare import _compare_verified

    if baseline.environment.fingerprint != candidate.environment.fingerprint:
        raise ReplayMismatch("adaptive plans have different environment fingerprints")
    if baseline.plan.horizon != candidate.plan.horizon:
        raise ReplayMismatch("adaptive plans have different effective horizons")
    first, first_source = _checked_cohort(
        baseline, Path(baseline_trace), expected_source_sha256
    )
    second, second_source = _checked_cohort(
        candidate, Path(candidate_trace), expected_candidate_source_sha256
    )
    result = _compare_verified(
        first,
        second,
        environment_sha256=baseline.environment.fingerprint,
        baseline_source=first_source,
        candidate_source=second_source,
    )
    return {
        **result,
        "schema": "ldp.adaptive-policy-trace-comparison.v2",
        "horizon": baseline.plan.horizon,
    }


def _commands() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ldp.adaptive_rollouts", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser(
        "sample", help="record seeded episodes from a sealed plan"
    )
    verify = commands.add_parser(
        "verify", help="verify recorded episodes and their plan"
    )
    explain = commands.add_parser(
        "explain", help="explain the decisions in a verified episode"
    )
    for command in (sample, verify, explain):
        for field in ("environment", "settings", "report", "trace"):
            command.add_argument(field, type=Path)
    sample.add_argument("--count", type=int, default=1)
    sample.add_argument("--seed", type=int, default=0)
    for command in (verify, explain):
        command.add_argument(
            "--expected-source-sha256",
            help="require this SHA-256 of the raw trace bytes",
        )
    explain.add_argument("--episode", required=True, help="recorded episode ID")
    explain.add_argument("--step", type=int, help="zero-based decision step")
    compare = commands.add_parser(
        "compare", help="compare two verified plans on shared seeds"
    )
    verify_comparison = commands.add_parser(
        "verify-comparison", help="recompute a sealed adaptive rollout comparison"
    )
    for command in (compare, verify_comparison):
        for field in (
            "environment",
            "baseline_settings",
            "baseline_report",
            "baseline_trace",
            "candidate_settings",
            "candidate_report",
            "candidate_trace",
        ):
            command.add_argument(field, type=Path)
    compare.add_argument("--report", type=Path, help="save a sealed comparison")
    verify_comparison.add_argument("--report", type=Path, required=True)
    compare.add_argument(
        "--expected-source-sha256",
        help="require this SHA-256 of the raw baseline trace bytes",
    )
    compare.add_argument(
        "--expected-candidate-source-sha256",
        help="require this SHA-256 of the raw candidate trace bytes",
    )
    return parser


def _load_policy(
    environment: Path, settings: Path, report: Path
) -> AdaptiveRolloutPolicy:
    from .cli import _read_bounded_json

    return AdaptiveRolloutPolicy(
        PolicyEnvironment.from_dict(
            _read_bounded_json(environment, label="policy environment")
        ),
        AdaptivePolicySettings.from_dict(
            _read_bounded_json(settings, label="adaptive policy settings")
        ),
        _read_bounded_json(report, label="adaptive policy report"),
    )


def _comparison_document(comparison: dict[str, object]) -> dict[str, object]:
    return {"schema": _COMPARISON_REPORT_SCHEMA, "comparison": comparison}


def _read_comparison_report(path: Path) -> dict[str, object]:
    from .cli import _read_bounded_json

    document = fields(
        _read_bounded_json(path, label="adaptive rollout comparison report"),
        "adaptive rollout comparison report",
        required={"schema", "comparison", "sha256"},
    )
    if document["schema"] != _COMPARISON_REPORT_SCHEMA:
        raise FormatError(
            f"adaptive rollout comparison schema must be {_COMPARISON_REPORT_SCHEMA!r}"
        )
    comparison = document["comparison"]
    if not isinstance(comparison, dict):
        raise FormatError("adaptive rollout comparison must be an object")
    if document["sha256"] != document_hash(_comparison_document(comparison)):
        raise ReplayMismatch("adaptive rollout comparison seal differs")
    return comparison


def _comparison_pin(comparison: dict[str, object], side: str) -> str:
    binding = comparison.get(side)
    if not isinstance(binding, dict):
        raise FormatError(
            f"adaptive rollout comparison requires a {side} trace binding"
        )
    return _digest(binding.get("source_trace_sha256"), f"{side} source SHA-256")


def _comparison_command(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _MAX_TOOL_DOCUMENT_BYTES, _protect_inputs

    expected = None
    if options.command == "verify-comparison":
        expected = _read_comparison_report(options.report)
        baseline_pin = _comparison_pin(expected, "baseline")
        candidate_pin = _comparison_pin(expected, "candidate")
    else:
        baseline_pin = options.expected_source_sha256
        candidate_pin = options.expected_candidate_source_sha256
        if options.report is not None:
            _protect_inputs(
                options.report,
                options.environment,
                options.baseline_settings,
                options.baseline_report,
                options.baseline_trace,
                options.candidate_settings,
                options.candidate_report,
                options.candidate_trace,
            )
    baseline = _load_policy(
        options.environment, options.baseline_settings, options.baseline_report
    )
    candidate = _load_policy(
        options.environment, options.candidate_settings, options.candidate_report
    )
    comparison = compare_adaptive_rollouts(
        baseline,
        candidate,
        options.baseline_trace,
        options.candidate_trace,
        expected_source_sha256=baseline_pin,
        expected_candidate_source_sha256=candidate_pin,
    )
    if expected is not None:
        if encode(expected) != encode(comparison):
            raise ReplayMismatch(
                "adaptive rollout comparison differs from verified inputs"
            )
    elif options.report is not None:
        document = _comparison_document(comparison)
        sealed = {**document, "sha256": document_hash(document)}
        if len(encode(sealed)) + 1 > _MAX_TOOL_DOCUMENT_BYTES:
            raise FormatError(
                f"adaptive rollout comparison exceeds {_MAX_TOOL_DOCUMENT_BYTES:,} bytes"
            )
        write_document(options.report, sealed)
    return comparison


def _run(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _MAX_SAMPLED_EPISODES, _policy_trace_records, _protect_inputs

    if options.command in {"compare", "verify-comparison"}:
        return _comparison_command(options)
    policy = _load_policy(options.environment, options.settings, options.report)
    if options.command == "sample":
        count = integer(options.count, "episode count", 1, _MAX_SAMPLED_EPISODES)
        seed = integer(
            options.seed, "first policy seed", 0, MAX_POLICY_SEED - count + 1
        )
        _protect_inputs(
            options.trace, options.environment, options.settings, options.report
        )
        episodes = (
            policy.sample(f"episode-{offset + 1}", seed=seed + offset)
            for offset in range(count)
        )
        return {"written": write_traces(options.trace, episodes)}
    if options.command == "explain":
        return _checked_explanation(
            policy,
            options.trace,
            record_id(options.episode),
            options.step,
            options.expected_source_sha256,
        )
    verified = 0
    for line, episode in _policy_trace_records(
        options.trace, expected_source_sha256=options.expected_source_sha256
    ):
        if verified == _MAX_SAMPLED_EPISODES:
            raise FormatError(
                f"{options.trace}: exceeds {_MAX_SAMPLED_EPISODES:,} episodes"
            )
        try:
            policy.verify(episode)
        except ValueError as error:
            raise FormatError(f"{options.trace}:{line}: {error}") from error
        verified += 1
    if not verified:
        raise FormatError(f"{options.trace}: policy trace has no episodes")
    return {"verified": verified}


def main(argv: Sequence[str] | None = None) -> int:
    options = _commands().parse_args(argv)
    try:
        print(encode(_run(options)))
    except (OSError, ValueError) as error:
        print(f"ldp adaptive rollouts: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
