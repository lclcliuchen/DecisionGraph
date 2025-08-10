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
from .formats import encode
from .policy import PolicyEnvironment, _sample_trajectory, _verify_trajectory
from .policy_records import MAX_POLICY_SEED, PolicyEpisode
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


def _run(options: argparse.Namespace) -> dict[str, int]:
    from .cli import _MAX_SAMPLED_EPISODES, _policy_trace_records, _protect_inputs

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
