"""Estimate and replay off-policy returns for local frozen neural checkpoints."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from .formats import decode, encode
from .off_policy import (
    _MAX_TRACE_BYTES,
    OffPolicySettings,
    _evaluate_distributions,
    _verify_distributions,
)
from .policy_records import PolicyEpisode
from .records import write_document
from .values import FormatError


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
    return parser


def _episodes(path: Path) -> Iterator[PolicyEpisode]:
    remaining = _MAX_TRACE_BYTES
    line_number = 0
    with path.open("rb") as source:
        while line := source.readline(remaining + 1):
            line_number += 1
            remaining -= len(line)
            if remaining < 0:
                raise FormatError(
                    f"{path}: behavior traces exceed {_MAX_TRACE_BYTES:,} bytes"
                )
            try:
                yield PolicyEpisode.from_dict(decode(line))
            except FormatError as error:
                raise FormatError(f"{path}:{line_number}: {error}") from error


def _run(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _protect_inputs, _read_bounded_json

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
    settings = OffPolicySettings.from_dict(
        _read_bounded_json(options.settings, label="off-policy settings")
    )
    behavior = behavior_domain.bind(NeuralCheckpoint.load(options.behavior).actor())
    target = target_domain.bind(NeuralCheckpoint.load(options.target).actor())
    episodes = _episodes(options.trace)
    if options.command == "estimate":
        _protect_inputs(
            options.report,
            options.behavior,
            options.target,
            options.environment,
            options.trace,
            options.settings,
            *((options.target_domain,) if options.target_domain is not None else ()),
        )
        report = _evaluate_distributions(behavior, target, episodes, settings)
        write_document(options.report, report.to_dict())
    else:
        saved = _read_bounded_json(options.report, label="off-policy report")
        report = _verify_distributions(behavior, target, episodes, settings, saved)
    return {
        **report.summary(),
        "behavior_domain_sha256": behavior_domain.fingerprint,
        "target_domain_sha256": target_domain.fingerprint,
    }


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
