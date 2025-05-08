"""Estimate and replay off-policy returns for local frozen neural checkpoints."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .doubly_robust import (
    DoublyRobustSettings,
    _evaluate_robust_distributions,
    _verify_robust_distributions,
)
from .formats import decode, encode
from .off_policy import (
    _MAX_TRACE_BYTES,
    OffPolicySettings,
    _evaluate_distributions,
    _verify_distributions,
)
from .policy import PolicyEnvironment
from .policy_records import PolicyEpisode
from .policy_support_witness import find_support_witness
from .policy_trace_source import open_trace_source
from .records import write_document
from .values import FormatError

if TYPE_CHECKING:
    from .doubly_robust import DoublyRobustReport
    from .off_policy import OffPolicyReport
    from .policy import PolicyDistribution


def _commands() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ldp.neural_off_policy", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    estimate = commands.add_parser("estimate", help="write a sealed importance audit")
    verify = commands.add_parser("verify", help="replay the saved importance audit")
    for command in (estimate, verify):
        for name in (
            "behavior",
            "target",
            "environment",
            "trace",
            "settings",
            "report",
        ):
            command.add_argument(name, type=Path)
        command.add_argument(
            "--behavior-domain",
            action="store_true",
            help="read the environment argument as a neural rollout domain",
        )
        command.add_argument(
            "--target-domain",
            type=Path,
            help="bind the target checkpoint to a separate domain in the same environment",
        )
        command.add_argument(
            "--working-model",
            type=Path,
            help="use a finite working model and doubly robust settings",
        )
        command.add_argument(
            "--support-witness",
            action="store_true",
            help="include a modeled path to the first unsupported target action",
        )
    return parser


def _episodes(path: Path) -> Iterator[PolicyEpisode]:
    remaining = _MAX_TRACE_BYTES
    line_number = 0
    limit_error = f"{path}: behavior traces exceed {_MAX_TRACE_BYTES:,} bytes"
    with open_trace_source(
        path, max_bytes=_MAX_TRACE_BYTES, limit_error=limit_error
    ) as source:
        while line := source.readline(remaining + 1):
            line_number += 1
            remaining -= len(line)
            if remaining < 0:
                raise FormatError(limit_error)
            try:
                yield PolicyEpisode.from_dict(decode(line))
            except FormatError as error:
                raise FormatError(f"{path}:{line_number}: {error}") from error


def _audit(
    options: argparse.Namespace,
    behavior: PolicyDistribution,
    target: PolicyDistribution,
) -> OffPolicyReport | DoublyRobustReport:
    from .cli import _protect_inputs, _read_bounded_json

    estimate = options.command == "estimate"
    if estimate:
        extras = tuple(
            path
            for path in (options.target_domain, options.working_model)
            if path is not None
        )
        _protect_inputs(
            options.report,
            options.behavior,
            options.target,
            options.environment,
            options.trace,
            options.settings,
            *extras,
        )
    settings = _read_bounded_json(options.settings, label="off-policy settings")
    episodes = _episodes(options.trace)
    saved = (
        None
        if estimate
        else _read_bounded_json(options.report, label="off-policy report")
    )
    report: OffPolicyReport | DoublyRobustReport
    if options.working_model is None:
        ordinary = OffPolicySettings.from_dict(settings)
        report = (
            _evaluate_distributions(behavior, target, episodes, ordinary)
            if estimate
            else _verify_distributions(behavior, target, episodes, ordinary, saved)
        )
    else:
        robust = DoublyRobustSettings.from_dict(settings)
        model = PolicyEnvironment.from_dict(
            _read_bounded_json(options.working_model, label="working model")
        )
        report = (
            _evaluate_robust_distributions(behavior, target, model, episodes, robust)
            if estimate
            else _verify_robust_distributions(
                behavior, target, model, episodes, robust, saved
            )
        )
    return report


def _witness(
    behavior: PolicyDistribution,
    target: PolicyDistribution,
    report: OffPolicyReport | DoublyRobustReport,
) -> dict[str, object] | None:
    if not report.support.missing_actions:
        return None
    witness = find_support_witness(
        behavior, target, max_terms=report.support.transition_terms
    )
    if witness is None:
        raise FormatError("support audit found no admissible path to its reported gaps")
    return witness


def _run(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _read_bounded_json

    try:
        from .neural import NeuralCheckpoint, NeuralRolloutDomain
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "neural policies require PyTorch. Install ldp[neural]."
        ) from error

    raw = _read_bounded_json(options.environment, label="behavior environment")
    behavior_domain = NeuralRolloutDomain.from_dict(
        raw if options.behavior_domain else {"environment": raw}
    )
    target_domain = behavior_domain
    if options.target_domain is not None:
        target_domain = NeuralRolloutDomain.from_dict(
            _read_bounded_json(options.target_domain, label="target rollout domain")
        )
    if behavior_domain.environment.fingerprint != target_domain.environment.fingerprint:
        raise FormatError(
            "off-policy behavior and target must use the same environment"
        )
    behavior = behavior_domain.bind(NeuralCheckpoint.load(options.behavior).actor())
    target = target_domain.bind(NeuralCheckpoint.load(options.target).actor())
    report = _audit(options, behavior, target)
    summary = {
        **report.summary(),
        "behavior_domain_sha256": behavior_domain.fingerprint,
        "target_domain_sha256": target_domain.fingerprint,
    }
    if options.support_witness:
        summary["support_witness"] = _witness(behavior, target, report)
    if options.command == "estimate":
        write_document(options.report, report.to_dict())
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    options = _commands().parse_args(argv)
    try:
        print(encode(_run(options)))
    except (OSError, ValueError) as error:
        print(f"ldp neural off-policy: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
