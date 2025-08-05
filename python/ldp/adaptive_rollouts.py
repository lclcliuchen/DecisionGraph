"""Execute seeded trajectories from a verified state-adaptive policy."""

from __future__ import annotations

from dataclasses import dataclass

from .adaptive import (
    AdaptivePolicyReport,
    AdaptivePolicySettings,
    verify_adaptive_policy,
)
from .policy import PolicyEnvironment, _sample_trajectory, _verify_trajectory
from .policy_records import PolicyEpisode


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
