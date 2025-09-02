"""Execute seeded trajectories from a verified state-adaptive policy."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .adaptive import (
    AdaptivePolicyReport,
    AdaptivePolicySettings,
    verify_adaptive_policy,
)
from .experiment import ReplayMismatch
from .formats import encode
from .policy import PolicyEnvironment, _sample_trajectory, _verify_trajectory
from .policy_records import MAX_POLICY_SEED, PolicyEpisode, _digest
from .records import write_traces
from .values import FormatError, integer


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
    for command in (sample, verify):
        for field in ("environment", "settings", "report", "trace"):
            command.add_argument(field, type=Path)
    sample.add_argument("--count", type=int, default=1)
    sample.add_argument("--seed", type=int, default=0)
    verify.add_argument(
        "--expected-source-sha256", help="require this SHA-256 of the raw trace bytes"
    )
    compare = commands.add_parser(
        "compare", help="compare two verified plans on shared seeds"
    )
    for field in (
        "environment",
        "baseline_settings",
        "baseline_report",
        "baseline_trace",
        "candidate_settings",
        "candidate_report",
        "candidate_trace",
    ):
        compare.add_argument(field, type=Path)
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


def _run(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _MAX_SAMPLED_EPISODES, _policy_trace_records, _protect_inputs

    if options.command == "compare":
        baseline = _load_policy(
            options.environment, options.baseline_settings, options.baseline_report
        )
        candidate = _load_policy(
            options.environment, options.candidate_settings, options.candidate_report
        )
        return compare_adaptive_rollouts(
            baseline,
            candidate,
            options.baseline_trace,
            options.candidate_trace,
            expected_source_sha256=options.expected_source_sha256,
            expected_candidate_source_sha256=options.expected_candidate_source_sha256,
        )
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
