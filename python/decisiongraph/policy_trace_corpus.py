"""Replay and filter standalone scalar or neural policy JSONL traces offline."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Protocol

from .decision import DecisionGraph
from .experiment import ReplayMismatch
from .formats import decode, encode
from .policy import CategoricalPolicy, PolicyDistribution, PolicyEnvironment
from .policy_corpus import (
    PolicyCorpusFilter,
    _EpisodeStats,
    _filter_arguments,
    _trace_filter_arguments,
)
from .policy_records import PolicyEpisode, _digest
from .policy_trace_compare import _PairedTraces, compare_policy_traces  # noqa: F401
from .policy_trace_coverage import _coverage, _coverage_report, _RecordedCoverage
from .policy_trace_diagnostics import _explain_policy_episode
from .policy_trace_source import open_trace_source
from .records import record_id, write_traces
from .values import FormatError

_MAX_TRACE_BYTES = 32 * 1024 * 1024
_MAX_TRACE_EPISODES = 4096


class _TraceVerifier(Protocol):
    def verify(self, trace: PolicyEpisode) -> None: ...


def _trace_records(
    source: BinaryIO, policy: _TraceVerifier, update_digest: Callable[[bytes], None]
) -> Iterator[PolicyEpisode]:
    identities: set[str] = set()
    remaining = _MAX_TRACE_BYTES
    ordinal = 0
    while line := source.readline(remaining + 1):
        remaining -= len(line)
        if remaining < 0:
            raise FormatError(f"policy trace corpus exceeds {_MAX_TRACE_BYTES:,} bytes")
        ordinal += 1
        if ordinal > _MAX_TRACE_EPISODES:
            raise FormatError(
                f"policy trace corpus exceeds {_MAX_TRACE_EPISODES:,} episodes"
            )
        try:
            episode = PolicyEpisode.from_dict(decode(line))
        except FormatError as error:
            raise FormatError(f"policy trace line {ordinal}: {error}") from error
        if episode.id in identities:
            raise FormatError(
                f"policy trace line {ordinal} has duplicate episode ID {episode.id!r}"
            )
        try:
            policy.verify(episode)
        except ReplayMismatch as error:
            raise ReplayMismatch(f"policy trace line {ordinal}: {error}") from error
        identities.add(episode.id)
        update_digest(line)
        yield episode
    if not ordinal:
        raise FormatError("policy trace corpus contains no episodes")


def _read_episodes(
    source: BinaryIO, policy: _TraceVerifier
) -> tuple[tuple[PolicyEpisode, ...], str]:
    digest = sha256()
    episodes = tuple(_trace_records(source, policy, digest.update))
    return episodes, digest.hexdigest()


@contextmanager
def _verified_file(
    path: Path,
    policy: _TraceVerifier,
    *,
    expected_source_sha256: str | None = None,
) -> Iterator[tuple[Iterator[PolicyEpisode], Callable[[], str]]]:
    if expected_source_sha256 is not None:
        _digest(expected_source_sha256, "expected source SHA-256")
    digest = sha256()
    with open_trace_source(
        path,
        max_bytes=_MAX_TRACE_BYTES,
        limit_error=f"policy trace corpus exceeds {_MAX_TRACE_BYTES:,} bytes",
    ) as source:
        yield _trace_records(source, policy, digest.update), digest.hexdigest
    if (
        expected_source_sha256 is not None
        and digest.hexdigest() != expected_source_sha256
    ):
        raise ReplayMismatch(
            f"{path}: policy trace source SHA-256 differs from expected digest"
        )


def _visit_file(
    path: Path,
    policy: _TraceVerifier,
    visit: Callable[[PolicyEpisode], object],
    *,
    expected_source_sha256: str | None = None,
) -> str:
    with _verified_file(
        path, policy, expected_source_sha256=expected_source_sha256
    ) as (records, digest):
        for episode in records:
            visit(episode)
    return digest()


def _lookup_episode(
    path: Path,
    policy: _TraceVerifier,
    identity: str,
    *,
    expected_source_sha256: str | None = None,
) -> tuple[PolicyEpisode | None, str]:
    matched: PolicyEpisode | None = None

    def select(episode: PolicyEpisode) -> None:
        nonlocal matched
        if episode.id == identity:
            matched = episode

    digest = _visit_file(
        path, policy, select, expected_source_sha256=expected_source_sha256
    )
    return matched, digest


def _read_file(
    path: Path, policy: _TraceVerifier
) -> tuple[tuple[PolicyEpisode, ...], str]:
    episodes: list[PolicyEpisode] = []
    digest = _visit_file(path, policy, episodes.append)
    return tuple(episodes), digest


def _source_fingerprints(digest: str, domain_sha256: str | None) -> dict[str, str]:
    binding = {"source_trace_sha256": digest}
    if domain_sha256 is not None:
        binding["domain_sha256"] = domain_sha256
    return binding


def _validate_selection(
    selection: PolicyCorpusFilter,
    unique_seeds: bool,
    *,
    states: Collection[str],
    actions: Collection[str],
) -> None:
    if any(
        value is not None
        for value in (selection.split, selection.policy, selection.environment)
    ):
        raise FormatError(
            "split, policy and environment filters require a policy batch report"
        )
    if not isinstance(unique_seeds, bool):
        raise FormatError("unique_seeds must be a boolean")
    if selection.state is not None and selection.state not in states:
        raise FormatError(f"unknown policy trace state {selection.state!r}")
    if selection.action is not None and selection.action not in actions:
        raise FormatError(f"unknown policy trace action {selection.action!r}")


class _CorpusAudit:
    def __init__(self, selection: PolicyCorpusFilter, unique_seeds: bool) -> None:
        self.selection = selection
        self.unique_seeds = unique_seeds
        self.seeds: Counter[int] = Counter()
        self.selected_seeds: set[int] = set()
        self.selected_digest = sha256()
        self.stats = _EpisodeStats()

    def add_selected(self, episode: PolicyEpisode) -> None:
        if self.unique_seeds:
            self.selected_seeds.add(episode.seed)
        self.stats.visit(episode)
        self.selected_digest.update((encode(episode.to_dict()) + "\n").encode("ascii"))

    def visit(self, episode: PolicyEpisode) -> bool:
        self.seeds[episode.seed] += 1
        if episode.seed in self.selected_seeds or not self.selection.matches_trace(
            episode
        ):
            return False
        self.add_selected(episode)
        return True

    def report(
        self, graph_sha256: str, environment_sha256: str, source: dict[str, str]
    ) -> dict[str, object]:
        return {
            "schema": "decisiongraph.policy-trace-corpus-audit.v2",
            "graph_sha256": graph_sha256,
            "environment_sha256": environment_sha256,
            **source,
            "verified_episodes": self.seeds.total(),
            "distinct_seeds": len(self.seeds),
            "repeated_seeds": [
                {"seed": seed, "episodes": count}
                for seed, count in sorted(self.seeds.items())
                if count > 1
            ],
            "filter": asdict(self.selection),
            "unique_seeds": self.unique_seeds,
            "selected_episodes": len(self.stats.returns),
            "selected_trace_sha256": self.selected_digest.hexdigest(),
            "metrics": self.stats.report() if self.stats.returns else None,
        }


@dataclass(frozen=True, slots=True)
class PolicyTraceCorpus:
    """Policy traces verified against one policy and one finite environment."""

    graph_sha256: str
    environment_sha256: str
    source_trace_sha256: str
    states: frozenset[str]
    actions: frozenset[str]
    episodes: tuple[PolicyEpisode, ...]
    _policy: PolicyDistribution = field(repr=False, compare=False)
    _masks: tuple[tuple[str, tuple[str, ...]], ...] = field(default=(), repr=False)
    _domain_sha256: str | None = field(default=None, repr=False)

    @classmethod
    def from_payload(
        cls,
        graph: DecisionGraph,
        environment: PolicyEnvironment,
        payload: bytes,
        *,
        expected_source_sha256: str | None = None,
    ) -> PolicyTraceCorpus:
        return cls._from_distribution(
            CategoricalPolicy(graph, environment)._distribution,
            payload,
            expected_source_sha256=expected_source_sha256,
        )

    @classmethod
    def from_file(
        cls,
        graph: DecisionGraph,
        environment: PolicyEnvironment,
        path: str | Path,
        *,
        expected_source_sha256: str | None = None,
    ) -> PolicyTraceCorpus:
        """Stream and verify a local trace file against its declared policy."""
        return cls._from_distribution(
            CategoricalPolicy(graph, environment)._distribution,
            Path(path),
            expected_source_sha256=expected_source_sha256,
        )

    @classmethod
    def _from_distribution(
        cls,
        policy: PolicyDistribution,
        source: bytes | Path,
        *,
        masks: tuple[tuple[str, tuple[str, ...]], ...] = (),
        domain_sha256: str | None = None,
        expected_source_sha256: str | None = None,
    ) -> PolicyTraceCorpus:
        if expected_source_sha256 is not None:
            _digest(expected_source_sha256, "expected source SHA-256")
        if isinstance(source, Path):
            episodes, digest = _read_file(source, policy)
        else:
            if len(source) > _MAX_TRACE_BYTES:
                raise FormatError(
                    f"policy trace corpus exceeds {_MAX_TRACE_BYTES:,} bytes"
                )
            episodes, digest = _read_episodes(BytesIO(source), policy)
        if expected_source_sha256 is not None and digest != expected_source_sha256:
            path = f"{source}: " if isinstance(source, Path) else ""
            raise ReplayMismatch(
                f"{path}policy trace source SHA-256 differs from expected digest"
            )
        return cls(
            policy.fingerprint,
            policy.environment.fingerprint,
            digest,
            frozenset(policy.environment.states),
            frozenset(policy.environment.actions),
            episodes,
            policy,
            masks,
            domain_sha256,
        )

    def _source_binding(self) -> dict[str, str]:
        return _source_fingerprints(self.source_trace_sha256, self._domain_sha256)

    def _select(
        self, selection: PolicyCorpusFilter, unique_seeds: bool
    ) -> tuple[PolicyEpisode, ...]:
        _validate_selection(
            selection, unique_seeds, states=self.states, actions=self.actions
        )
        matches = tuple(
            episode for episode in self.episodes if selection.matches_trace(episode)
        )
        if not unique_seeds:
            return matches
        by_seed: dict[int, PolicyEpisode] = {}
        for episode in matches:
            by_seed.setdefault(episode.seed, episode)
        return tuple(by_seed.values())

    def _describe(
        self,
        selection: PolicyCorpusFilter,
        unique_seeds: bool,
        matches: tuple[PolicyEpisode, ...],
    ) -> dict[str, object]:
        audit = _CorpusAudit(selection, unique_seeds)
        audit.seeds.update(episode.seed for episode in self.episodes)
        for episode in matches:
            audit.add_selected(episode)
        return audit.report(
            self.graph_sha256, self.environment_sha256, self._source_binding()
        )

    def audit(
        self, selection: PolicyCorpusFilter, *, unique_seeds: bool = False
    ) -> dict[str, object]:
        """Summarize verified traces and the selected episode distribution."""
        return self._describe(
            selection, unique_seeds, self._select(selection, unique_seeds)
        )

    def export(
        self,
        selection: PolicyCorpusFilter,
        destination: Path,
        *,
        unique_seeds: bool = False,
    ) -> dict[str, object]:
        """Atomically write the selected traces in their original order."""
        matches = self._select(selection, unique_seeds)
        if not matches:
            raise FormatError("policy trace corpus selection contains no episodes")
        audit = self._describe(selection, unique_seeds, matches)
        return {**audit, "written": write_traces(destination, matches)}

    def explain(self, episode_id: str, *, step: int | None = None) -> dict[str, object]:
        """Explain a verified episode from this source using its original policy."""
        name = record_id(episode_id)
        episode = next((item for item in self.episodes if item.id == name), None)
        if episode is None:
            raise FormatError(f"policy trace corpus has no episode {name!r}")
        return {
            **_explain_policy_episode(
                self._policy, episode, step=step, masks=dict(self._masks)
            ),
            **self._source_binding(),
        }

    def coverage(
        self, *, state: str | None = None, include_repeated_seeds: bool = False
    ) -> dict[str, object]:
        """Compare observed visits with expected counts under the frozen policy."""
        if not isinstance(include_repeated_seeds, bool):
            raise FormatError("include_repeated_seeds must be a boolean")
        return {
            **_coverage(
                self._policy,
                self.episodes,
                masks=dict(self._masks),
                state=state,
                include_repeated_seeds=include_repeated_seeds,
            ),
            "graph_sha256": self.graph_sha256,
            "environment_sha256": self.environment_sha256,
            **self._source_binding(),
        }


def _commands() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m decisiongraph.policy_trace_corpus", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="audit replayed episodes and starting seeds"
    )
    select = commands.add_parser(
        "select", help="export replayed episodes matching a filter"
    )
    explain = commands.add_parser(
        "explain", help="explain expected action values for a verified episode"
    )
    coverage = commands.add_parser(
        "coverage", help="compare observed visits with finite-horizon expectations"
    )
    compare = commands.add_parser(
        "compare", help="compare independently verified traces on shared seeds"
    )
    for command in (inspect, select, explain, coverage, compare):
        command.add_argument(
            "policy_path",
            metavar="baseline-policy" if command is compare else "policy",
            type=Path,
            help="policy graph or neural checkpoint",
        )
        command.add_argument("environment_path", metavar="environment", type=Path)
        command.add_argument(
            "trace",
            metavar="baseline-trace" if command is compare else "trace",
            type=Path,
        )
        command.add_argument(
            "--expected-source-sha256",
            help="require this SHA-256 of the raw trace bytes (baseline trace for compare)",
        )
        policy = command.add_mutually_exclusive_group()
        policy.add_argument(
            "--neural",
            action="store_true",
            help="read the policy as a neural checkpoint",
        )
        policy.add_argument(
            "--neural-domain",
            action="store_true",
            help="read a neural checkpoint and an on-policy rollout domain with masks",
        )
    for command in (inspect, select):
        command.add_argument(
            "--unique-seeds",
            action="store_true",
            help="select the first episode for each starting seed",
        )
        _trace_filter_arguments(command)
    select.add_argument("output", type=Path)
    explain.add_argument("--episode", required=True)
    explain.add_argument("--step", type=int)
    coverage.add_argument("--state", help="show one state's action and outcome rows")
    coverage.add_argument(
        "--include-repeated-seeds",
        action="store_true",
        help="count every verified trace",
    )
    compare.add_argument("candidate_policy", metavar="candidate-policy", type=Path)
    compare.add_argument("candidate_trace", metavar="candidate-trace", type=Path)
    compare.add_argument(
        "--expected-candidate-source-sha256",
        help="require this SHA-256 of the raw candidate trace bytes",
    )
    return parser


@dataclass(frozen=True, slots=True)
class _PolicyBinding:
    policy: PolicyDistribution
    masks: tuple[tuple[str, tuple[str, ...]], ...] = ()
    domain_sha256: str | None = None


def _neural_policy(
    checkpoint: Path,
    environment: object,
    *,
    use_domain: bool,
) -> _PolicyBinding:
    try:
        from .neural import NeuralCheckpoint, NeuralRolloutDomain
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "neural policies require PyTorch. Install decisiongraph[neural]."
        ) from error
    actor = NeuralCheckpoint.load(checkpoint).actor()
    if use_domain:
        domain = NeuralRolloutDomain.from_dict(environment)
        return _PolicyBinding(domain.bind(actor), domain.masks, domain.fingerprint)
    return _PolicyBinding(actor.bind(PolicyEnvironment.from_dict(environment)))


def _load_policy(
    policy_path: Path,
    environment: object,
    *,
    neural: bool,
    use_domain: bool,
) -> _PolicyBinding:
    from .cli import _read_bounded_json

    if neural or use_domain:
        return _neural_policy(policy_path, environment, use_domain=use_domain)
    graph = DecisionGraph.from_dict(
        _read_bounded_json(policy_path, label="policy graph")
    )
    scalar = CategoricalPolicy(graph, PolicyEnvironment.from_dict(environment))
    return _PolicyBinding(scalar._distribution)


def _explain_file(
    options: argparse.Namespace, environment: object
) -> dict[str, object]:
    binding = _load_policy(
        options.policy_path,
        environment,
        neural=options.neural,
        use_domain=options.neural_domain,
    )
    episode, digest = _lookup_episode(
        options.trace,
        binding.policy,
        options.episode,
        expected_source_sha256=options.expected_source_sha256,
    )
    identity = record_id(options.episode)
    if episode is None:
        raise FormatError(f"policy trace corpus has no episode {identity!r}")
    return {
        **_explain_policy_episode(
            binding.policy, episode, step=options.step, masks=dict(binding.masks)
        ),
        **_source_fingerprints(digest, binding.domain_sha256),
    }


def _coverage_file(
    options: argparse.Namespace, environment: object
) -> dict[str, object]:
    binding = _load_policy(
        options.policy_path,
        environment,
        neural=options.neural,
        use_domain=options.neural_domain,
    )
    recorded = _RecordedCoverage(options.state, options.include_repeated_seeds)
    digest = _visit_file(
        options.trace,
        binding.policy,
        recorded.visit,
        expected_source_sha256=options.expected_source_sha256,
    )
    return {
        **_coverage_report(binding.policy, recorded, masks=dict(binding.masks)),
        "graph_sha256": binding.policy.fingerprint,
        "environment_sha256": binding.policy.environment.fingerprint,
        **_source_fingerprints(digest, binding.domain_sha256),
    }


def _compare_files(
    options: argparse.Namespace, environment: object
) -> dict[str, object]:
    baseline = _load_policy(
        options.policy_path,
        environment,
        neural=options.neural,
        use_domain=options.neural_domain,
    )
    candidate = _load_policy(
        options.candidate_policy,
        environment,
        neural=options.neural,
        use_domain=options.neural_domain,
    )
    pairing = _PairedTraces()
    baseline_digest = _visit_file(
        options.trace,
        baseline.policy,
        pairing.add_baseline,
        expected_source_sha256=options.expected_source_sha256,
    )
    candidate_digest = _visit_file(
        options.candidate_trace,
        candidate.policy,
        pairing.add_candidate,
        expected_source_sha256=options.expected_candidate_source_sha256,
    )
    return pairing.report(
        environment_sha256=baseline.policy.environment.fingerprint,
        baseline_source={
            "graph_sha256": baseline.policy.fingerprint,
            **_source_fingerprints(baseline_digest, baseline.domain_sha256),
        },
        candidate_source={
            "graph_sha256": candidate.policy.fingerprint,
            **_source_fingerprints(candidate_digest, candidate.domain_sha256),
        },
    )


def _audit_binding(
    options: argparse.Namespace, environment: object
) -> tuple[_PolicyBinding, _CorpusAudit]:
    binding = _load_policy(
        options.policy_path,
        environment,
        neural=options.neural,
        use_domain=options.neural_domain,
    )
    selection = _filter_arguments(options)
    declared = binding.policy.environment
    _validate_selection(
        selection,
        options.unique_seeds,
        states=declared.states,
        actions=declared.actions,
    )
    return binding, _CorpusAudit(selection, options.unique_seeds)


def _audit_report(
    binding: _PolicyBinding, audit: _CorpusAudit, digest: str
) -> dict[str, object]:
    return audit.report(
        binding.policy.fingerprint,
        binding.policy.environment.fingerprint,
        _source_fingerprints(digest, binding.domain_sha256),
    )


def _inspect_file(
    options: argparse.Namespace, environment: object
) -> dict[str, object]:
    binding, audit = _audit_binding(options, environment)
    digest = _visit_file(
        options.trace,
        binding.policy,
        audit.visit,
        expected_source_sha256=options.expected_source_sha256,
    )
    return _audit_report(binding, audit, digest)


def _select_file(options: argparse.Namespace, environment: object) -> dict[str, object]:
    from .cli import _protect_inputs

    _protect_inputs(
        options.output, options.policy_path, options.environment_path, options.trace
    )
    binding, audit = _audit_binding(options, environment)
    report: dict[str, object] = {}

    def selected() -> Generator[PolicyEpisode, None, None]:
        with _verified_file(
            options.trace,
            binding.policy,
            expected_source_sha256=options.expected_source_sha256,
        ) as (records, digest):
            for episode in records:
                if audit.visit(episode):
                    yield episode
        if not audit.stats.returns:
            raise FormatError("policy trace corpus selection contains no episodes")
        report.update(_audit_report(binding, audit, digest()))

    with closing(selected()) as records:
        written = write_traces(options.output, records)
    return {**report, "written": written}


def _run(options: argparse.Namespace) -> dict[str, object]:
    from .cli import _read_bounded_json

    label = "neural rollout domain" if options.neural_domain else "policy environment"
    environment = _read_bounded_json(options.environment_path, label=label)
    if options.command == "explain":
        return _explain_file(options, environment)
    if options.command == "coverage":
        return _coverage_file(options, environment)
    if options.command == "compare":
        return _compare_files(options, environment)
    if options.command == "inspect":
        return _inspect_file(options, environment)
    return _select_file(options, environment)


def main(argv: Sequence[str] | None = None) -> int:
    options = _commands().parse_args(argv)
    try:
        print(encode(_run(options)))
    except (OSError, ValueError) as error:
        print(f"decisiongraph policy trace corpus: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
