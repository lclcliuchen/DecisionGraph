"""Inspect verified policy batch rollouts and export reproducible subsets."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields as dataclass_fields
from pathlib import Path
from statistics import mean

from .experiment import ReplayMismatch
from .formats import document_hash, encode, fields
from .policy_batch import (
    PolicyBatchManifest,
    PolicyBatchObservation,
    PolicyBatchReport,
    verify_policy_batch,
)
from .policy_corpus_compare import compare_policy_cohorts
from .policy_records import MAX_POLICY_SEED, PolicyEpisode
from .records import write_document, write_traces
from .values import FormatError, identifier, integer, number

_AUDIT_SCHEMA = "ldp.policy-corpus-audit.v2"
_SELECTION_SCHEMA = "ldp.policy-corpus-selection.v2"
_SPLITS = ("training", "holdout")
_TERMINATIONS = ("terminal", "horizon")


def _termination(episode: PolicyEpisode) -> str:
    return "terminal" if episode.terminated else "horizon"


@dataclass(frozen=True, slots=True)
class PolicyCorpusFilter:
    """A deterministic conjunction of episode and decision predicates."""

    split: str | None = None
    policy: str | None = None
    environment: str | None = None
    min_seed: int | None = None
    max_seed: int | None = None
    termination: str | None = None
    min_return: float | None = None
    max_return: float | None = None
    state: str | None = None
    action: str | None = None
    max_action_probability: float | None = None

    def __post_init__(self) -> None:
        if self.split is not None and self.split not in _SPLITS:
            raise FormatError("corpus split must be training or holdout")
        if self.termination is not None and self.termination not in _TERMINATIONS:
            raise FormatError("corpus termination must be terminal or horizon")
        for name in ("policy", "environment", "state", "action"):
            if (value := getattr(self, name)) is not None:
                identifier(value, f"corpus {name}")
        for name in ("min_seed", "max_seed"):
            if (value := getattr(self, name)) is not None:
                integer(value, f"corpus {name}", 0, MAX_POLICY_SEED)
        for name in ("min_return", "max_return", "max_action_probability"):
            if (value := getattr(self, name)) is not None:
                object.__setattr__(self, name, number(value, f"corpus {name}"))
        if self.min_seed is not None and self.max_seed is not None:
            if self.min_seed > self.max_seed:
                raise FormatError("corpus minimum seed exceeds maximum seed")
        if self.min_return is not None and self.max_return is not None:
            if self.min_return > self.max_return:
                raise FormatError("corpus minimum return exceeds maximum return")
        if (
            self.max_action_probability is not None
            and not 0 <= self.max_action_probability <= 1
        ):
            raise FormatError("corpus action probability must be in [0, 1]")

    @classmethod
    def from_dict(cls, raw: object) -> PolicyCorpusFilter:
        names = {item.name for item in dataclass_fields(cls)}
        return cls(**fields(raw, "policy corpus filter", required=names))

    def matches(self, item: PolicyBatchObservation) -> bool:
        job, trace = item.job, item.trace
        if (
            (self.split is not None and job.split != self.split)
            or (self.policy is not None and job.policy != self.policy)
            or (self.environment is not None and job.environment != self.environment)
            or (self.min_seed is not None and trace.seed < self.min_seed)
            or (self.max_seed is not None and trace.seed > self.max_seed)
            or (
                self.termination is not None and _termination(trace) != self.termination
            )
            or (
                self.min_return is not None
                and trace.discounted_return < self.min_return
            )
            or (
                self.max_return is not None
                and trace.discounted_return > self.max_return
            )
        ):
            return False
        return any(
            (self.state is None or step.state == self.state)
            and (self.action is None or step.action == self.action)
            and (
                self.max_action_probability is None
                or step.probability <= self.max_action_probability
            )
            for step in trace.steps
        )


def _group_stats(observations: Sequence[PolicyBatchObservation]) -> dict[str, object]:
    episodes = [item.trace for item in observations]
    returns = sorted(episode.discounted_return for episode in episodes)
    middle = len(returns) // 2
    central = (
        returns[middle] if len(returns) % 2 else mean(returns[middle - 1 : middle + 1])
    )
    actions = Counter(step.action for episode in episodes for step in episode.steps)
    terminal = sum(episode.terminated for episode in episodes)
    return {
        "episodes": len(episodes),
        "steps": actions.total(),
        "termination_counts": {
            "terminal": terminal,
            "horizon": len(episodes) - terminal,
        },
        "negative_returns": sum(value < 0 for value in returns),
        "discounted_return": {
            "min": returns[0],
            "median": central,
            "max": returns[-1],
            "mean": mean(returns),
        },
        "action_counts": dict(actions),
        "minimum_action_probability": min(
            step.probability for episode in episodes for step in episode.steps
        ),
    }


@dataclass(frozen=True, slots=True)
class PolicyCorpus:
    """A replayed policy batch report, with its original document identity."""

    report: PolicyBatchReport
    report_sha256: str

    @classmethod
    def from_documents(cls, manifest: object, report: object) -> PolicyCorpus:
        verified = verify_policy_batch(PolicyBatchManifest.from_dict(manifest), report)
        return cls(verified, document_hash(report))

    def _bindings(self) -> dict[str, object]:
        return {
            "manifest_sha256": self.report.manifest.fingerprint,
            "report_sha256": self.report_sha256,
        }

    def _matching(
        self, selection: PolicyCorpusFilter
    ) -> tuple[PolicyBatchObservation, ...]:
        manifest = self.report.manifest
        if selection.policy is not None and selection.policy not in manifest.policies:
            raise FormatError(f"unknown corpus policy {selection.policy!r}")
        environments = {
            name: environment
            for split, group in (
                ("training", manifest.training),
                ("holdout", manifest.holdout),
            )
            if selection.split is None or selection.split == split
            for name, environment in group.items()
        }
        if selection.environment is not None:
            if selection.environment not in environments:
                raise FormatError(
                    f"unknown corpus environment {selection.environment!r} in selected split"
                )
            environments = {selection.environment: environments[selection.environment]}
        if selection.state is not None and not any(
            selection.state in environment.states
            for environment in environments.values()
        ):
            raise FormatError(
                f"unknown corpus state {selection.state!r} in selected environments"
            )
        if selection.action is not None and not any(
            selection.action in environment.actions
            for environment in environments.values()
        ):
            raise FormatError(
                f"unknown corpus action {selection.action!r} in selected environments"
            )
        return tuple(
            item for item in self.report.observations if selection.matches(item)
        )

    def audit(self, selection: PolicyCorpusFilter) -> dict[str, object]:
        """Summarize recorded returns and decisions by split, policy and environment."""
        matches = self._matching(selection)
        groups: dict[tuple[str, str, str], list[PolicyBatchObservation]] = defaultdict(
            list
        )
        for item in matches:
            job = item.job
            groups[job.split, job.policy, job.environment].append(item)
        return {
            "schema": _AUDIT_SCHEMA,
            **self._bindings(),
            "complete": self.report.complete,
            "winner": self.report.winner,
            "committed_episodes": len(self.report.observations),
            "filter": asdict(selection),
            "selected_episodes": len(matches),
            "groups": [
                {
                    "split": split,
                    "policy": policy,
                    "environment": environment,
                    **_group_stats(items),
                }
                for (split, policy, environment), items in sorted(groups.items())
            ],
        }

    def _receipt(
        self, selection: PolicyCorpusFilter, matches: tuple[PolicyBatchObservation, ...]
    ) -> dict[str, object]:
        return {
            "schema": _SELECTION_SCHEMA,
            **self._bindings(),
            "filter": asdict(selection),
            "observations": [
                {
                    "ordinal": item.job.ordinal,
                    "id": item.trace.id,
                    "trace_sha256": document_hash(item.trace.to_dict()),
                }
                for item in matches
            ],
        }

    def select(self, selection: PolicyCorpusFilter) -> dict[str, object]:
        """Bind a deterministic observation selection to this verified report."""
        return self._receipt(selection, self._matching(selection))

    def verify_selection(self, raw: object) -> tuple[PolicyBatchObservation, ...]:
        """Recreate the declared filter and check every selected observation identity."""
        bindings = self._bindings()
        document = fields(
            raw,
            "policy corpus selection",
            required={"schema", "filter", "observations", *bindings},
        )
        if document["schema"] != _SELECTION_SCHEMA or any(
            document[name] != value for name, value in bindings.items()
        ):
            raise ReplayMismatch(
                "policy corpus selection has a different source report"
            )
        selection = PolicyCorpusFilter.from_dict(document["filter"])
        matches = self._matching(selection)
        try:
            recorded = encode(document)
        except (TypeError, ValueError, RecursionError) as error:
            raise ReplayMismatch(
                "policy corpus selection is not a finite JSON document"
            ) from error
        if recorded != encode(self._receipt(selection, matches)):
            raise ReplayMismatch(
                "policy corpus selection differs from verified observations"
            )
        return matches

    def export(self, receipt: object, destination: Path) -> int:
        """Write ordinary policy trace JSONL for one selected graph and environment."""
        episodes = tuple(item.trace for item in self.verify_selection(receipt))
        if not episodes:
            raise FormatError("policy corpus selection contains no episodes")
        if (
            len(
                {
                    (item.graph_fingerprint, item.environment_fingerprint)
                    for item in episodes
                }
            )
            != 1
        ):
            raise FormatError("policy trace export requires one graph and environment")
        return write_traces(destination, episodes)


def _commands() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ldp.policy_corpus", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="audit a verified policy batch")
    select = commands.add_parser(
        "select", help="write a source-bound selection receipt"
    )
    export = commands.add_parser(
        "export", help="write replayable episodes from a selection"
    )
    compare = commands.add_parser(
        "compare", help="compare two named policy cohorts on matched seeds"
    )
    for command in (inspect, select, export, compare):
        command.add_argument("manifest", type=Path)
        command.add_argument("report", type=Path)
    for command in (inspect, select):
        command.add_argument("--split", choices=_SPLITS)
        command.add_argument("--policy")
        command.add_argument("--environment")
        command.add_argument("--min-seed", type=int)
        command.add_argument("--max-seed", type=int)
        command.add_argument("--termination", choices=_TERMINATIONS)
        command.add_argument("--min-return", type=float)
        command.add_argument("--max-return", type=float)
        command.add_argument("--state")
        command.add_argument("--action")
        command.add_argument("--max-action-probability", type=float)
    select.add_argument("output", type=Path)
    export.add_argument("selection", type=Path)
    export.add_argument("output", type=Path)
    compare.add_argument("--split", choices=_SPLITS, required=True)
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--environment")
    return parser


def _run(command: argparse.Namespace) -> dict[str, object]:
    from .cli import _protect_inputs, _read_bounded_json

    corpus = PolicyCorpus.from_documents(
        _read_bounded_json(command.manifest, label="policy batch manifest"),
        _read_bounded_json(command.report, label="policy batch report"),
    )
    if command.command == "compare":
        return compare_policy_cohorts(
            corpus,
            split=command.split,
            baseline=command.baseline,
            candidate=command.candidate,
            environment=command.environment,
        )
    if command.command == "export":
        _protect_inputs(
            command.output, command.manifest, command.report, command.selection
        )
        receipt = _read_bounded_json(command.selection, label="policy corpus selection")
        return {
            "written": corpus.export(receipt, command.output),
            "selection_sha256": document_hash(receipt),
        }

    selection = PolicyCorpusFilter(
        **{
            item.name: getattr(command, item.name)
            for item in dataclass_fields(PolicyCorpusFilter)
        }
    )
    if command.command == "inspect":
        return corpus.audit(selection)
    _protect_inputs(command.output, command.manifest, command.report)
    receipt = corpus.select(selection)
    write_document(command.output, receipt)
    return {"selection_sha256": document_hash(receipt)}


def main(argv: Sequence[str] | None = None) -> int:
    command = _commands().parse_args(argv)
    try:
        print(encode(_run(command)))
    except (OSError, ValueError) as error:
        print(f"ldp policy corpus: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
