"""Measure where two sealed plans first select different actions."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .adaptive import _MAX_STATE_STEPS, _MAX_TRANSITION_TERMS
from .adaptive_rollouts import AdaptiveRolloutPolicy, _load_policy
from .experiment import ReplayMismatch
from .formats import document_hash, encode
from .policy import Transition
from .policy_return_distribution import _weighted_edges
from .records import write_document
from .values import FormatError, integer

_MAX_ROW_BYTES = 16 * 1024 * 1024
_MAX_MASS_BITS = 4_096
_ZERO = Fraction(0)


def _bounded(mass: Fraction) -> Fraction:
    if max(mass.numerator.bit_length(), mass.denominator.bit_length()) > _MAX_MASS_BITS:
        raise FormatError(
            f"adaptive divergence exceeds the {_MAX_MASS_BITS:,}-bit mass limit"
        )
    return mass


@dataclass(slots=True)
class _Divergence:
    state_limit: int
    transition_limit: int
    first_differences: list[dict[str, object]] = field(default_factory=list)
    mass: Fraction = _ZERO
    terminal: Fraction = _ZERO
    horizon_cutoff: Fraction = _ZERO
    state_steps: int = 0
    transition_terms: int = 0
    row_bytes: int = 0

    def record(
        self, state: str, step: int, actions: tuple[str, str], mass: Fraction
    ) -> None:
        row = {
            "state": state,
            "step": step,
            "baseline_action": actions[0],
            "candidate_action": actions[1],
            "probability": str(mass),
        }
        self.row_bytes += len(encode(row)) + 1
        if self.row_bytes > _MAX_ROW_BYTES:
            raise FormatError(
                f"adaptive divergence rows exceed {_MAX_ROW_BYTES:,} bytes"
            )
        self.mass = _bounded(self.mass + mass)
        self.first_differences.append(row)

    def propagate(
        self,
        actions: Mapping[str, tuple[Transition, ...]],
        action: str,
        mass: Fraction,
        following: dict[str, Fraction] | None,
    ) -> None:
        self.transition_terms += len(actions[action])
        if self.transition_terms > self.transition_limit:
            raise FormatError("adaptive divergence exceeds the transition term limit")
        for outcome, probability in _weighted_edges(actions, {action: 1.0}):
            branch = _bounded(mass * probability)
            destination = outcome.next_state
            if destination is None:
                self.terminal = _bounded(self.terminal + branch)
            elif following is None:
                self.horizon_cutoff = _bounded(self.horizon_cutoff + branch)
            else:
                if (
                    destination not in following
                    and self.state_steps + len(following) >= self.state_limit
                ):
                    raise FormatError(
                        "adaptive divergence exceeds the state step limit"
                    )
                following[destination] = _bounded(
                    following.get(destination, _ZERO) + branch
                )


def adaptive_action_divergence(
    baseline: AdaptiveRolloutPolicy,
    candidate: AdaptiveRolloutPolicy,
    *,
    max_state_steps: int = _MAX_STATE_STEPS,
    max_transition_terms: int = _MAX_TRANSITION_TERMS,
) -> dict[str, object]:
    """Propagate shared outcome mass only while the plans select equal actions."""
    state_limit = integer(
        max_state_steps, "adaptive divergence state step limit", 1, _MAX_STATE_STEPS
    )
    term_limit = integer(
        max_transition_terms,
        "adaptive divergence transition limit",
        1,
        _MAX_TRANSITION_TERMS,
    )
    environment = baseline.environment
    environment_fingerprint = environment.fingerprint
    if environment_fingerprint != candidate.environment.fingerprint:
        raise ReplayMismatch("adaptive plans have different environment fingerprints")
    horizon = baseline.plan.horizon
    if horizon != candidate.plan.horizon:
        raise ReplayMismatch("adaptive plans have different effective horizons")

    frontier = {environment.initial: Fraction(1)}
    modeled = _Divergence(state_limit, term_limit)
    for step in range(horizon):
        if not frontier:
            break
        modeled.state_steps += len(frontier)
        following: dict[str, Fraction] | None = {} if step + 1 < horizon else None
        for state, mass in sorted(frontier.items()):
            before = baseline.plan.action(state, step)
            after = candidate.plan.action(state, step)
            if before != after:
                modeled.record(state, step, (before, after), mass)
            else:
                modeled.propagate(
                    environment.states[state].actions, before, mass, following
                )
        if following is None:
            break
        frontier = following

    return {
        "schema": "decisiongraph.adaptive-action-divergence.v2",
        "environment_sha256": environment_fingerprint,
        "baseline_policy_sha256": baseline.fingerprint,
        "candidate_policy_sha256": candidate.fingerprint,
        "horizon": horizon,
        "state_steps": modeled.state_steps,
        "transition_terms": modeled.transition_terms,
        "divergence_probability": str(modeled.mass),
        "equal_action_terminal_probability": str(modeled.terminal),
        "equal_action_horizon_cutoff_probability": str(modeled.horizon_cutoff),
        "first_differences": modeled.first_differences,
    }


def _run(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _protect_inputs, _read_bounded_json

    environment = options.environment
    baseline = (options.baseline_settings, options.baseline_plan)
    candidate = (options.candidate_settings, options.candidate_plan)
    if options.report is not None:
        _protect_inputs(options.report, environment, *baseline, *candidate)
    divergence = adaptive_action_divergence(
        _load_policy(environment, *baseline),
        _load_policy(environment, *candidate),
        max_state_steps=options.max_state_steps,
        max_transition_terms=options.max_transition_terms,
    )
    if options.report is not None or options.verify_report is not None:
        sealed = {**divergence, "sha256": document_hash(divergence)}
        if options.report is not None:
            write_document(options.report, sealed)
        else:
            saved = _read_bounded_json(
                options.verify_report, label="adaptive divergence report"
            )
            if encode(saved) != encode(sealed):
                raise ReplayMismatch(
                    "adaptive divergence report differs from verified plans"
                )
    return divergence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m decisiongraph.adaptive_divergence", description=__doc__
    )
    for name in (
        "environment",
        "baseline_settings",
        "baseline_plan",
        "candidate_settings",
        "candidate_plan",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--max-state-steps", type=int, default=_MAX_STATE_STEPS)
    parser.add_argument(
        "--max-transition-terms", type=int, default=_MAX_TRANSITION_TERMS
    )
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument("--report", type=Path, help="save a sealed divergence report")
    reports.add_argument(
        "--verify-report", type=Path, help="recompute and check a saved report"
    )
    options = parser.parse_args(argv)
    try:
        print(encode(_run(options)))
    except (OSError, ValueError) as error:
        print(f"decisiongraph adaptive divergence: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
