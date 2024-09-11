"""Command-line operations over local graph and evidence files."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Protocol

from .decision import DecisionGraph
from .experiment import run_case, score_traces, verify_trace
from .formats import decode, encode
from .policy import CategoricalPolicy, PolicyEnvironment
from .policy_optimizer import optimize_policy
from .policy_records import MAX_POLICY_SEED, PolicyEpisode
from .records import Case, Trace, read_records, write_traces
from .rollout import (
    Episode,
    EpisodeTrace,
    RolloutPlan,
    run_episode,
    score_episodes,
    verify_episode,
)
from .tuning import tune_literals
from .values import FormatError, integer

_MAX_SAMPLED_EPISODES = 4096
_MAX_TOOL_DOCUMENT_BYTES = 32 * 1024 * 1024


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ldp", description="Evaluate local decision graphs"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="show graph fingerprints and scalar types"
    )
    inspect.add_argument("graph", type=Path)
    run = commands.add_parser("run", help="generate an atomic trace from JSONL cases")
    run.add_argument("graph", type=Path)
    run.add_argument("cases", type=Path)
    run.add_argument("trace", type=Path)
    replay = commands.add_parser(
        "replay", help="verify individual decisions against the graph"
    )
    replay.add_argument("graph", type=Path)
    replay.add_argument("trace", type=Path)
    score = commands.add_parser(
        "score", help="compare recorded outputs with expected values"
    )
    score.add_argument("trace", type=Path)
    score.add_argument("--abs-tol", type=float, default=0.0)
    score.add_argument("--rel-tol", type=float, default=0.0)
    tune = commands.add_parser(
        "tune", help="compare typed literal settings on local cases"
    )
    tune.add_argument("graph", type=Path)
    tune.add_argument("cases", type=Path)
    tune.add_argument("sweep", type=Path)
    tune.add_argument(
        "--holdout", type=Path, help="score the selected graph on separate JSONL cases"
    )
    rollout = commands.add_parser(
        "rollout", help="evaluate local episodes with carried state"
    )
    rollout.add_argument("graph", type=Path)
    rollout.add_argument("plan", type=Path)
    rollout.add_argument("episodes", type=Path)
    rollout.add_argument("trace", type=Path)
    replay_rollouts = commands.add_parser(
        "replay-rollouts", help="verify saved episode traces"
    )
    replay_rollouts.add_argument("graph", type=Path)
    replay_rollouts.add_argument("plan", type=Path)
    replay_rollouts.add_argument("trace", type=Path)
    score_rollouts = commands.add_parser(
        "score-rollouts", help="score visited episode steps"
    )
    score_rollouts.add_argument("trace", type=Path)
    policy_evaluate = commands.add_parser(
        "policy-evaluate", help="calculate expected policy return"
    )
    policy_optimize = commands.add_parser(
        "policy-optimize", help="fit numeric policy parameters"
    )
    policy_sample = commands.add_parser(
        "policy-sample", help="record seeded policy episodes"
    )
    replay_policy = commands.add_parser(
        "replay-policy", help="verify seeded policy episodes"
    )
    for policy in (policy_evaluate, policy_optimize, policy_sample, replay_policy):
        policy.add_argument("graph", type=Path)
        policy.add_argument("environment", type=Path)
    policy_evaluate.add_argument(
        "--parameter", action="append", default=[], help="literal ID to differentiate"
    )
    policy_optimize.add_argument("settings", type=Path)
    policy_sample.add_argument("trace", type=Path)
    policy_sample.add_argument("--count", type=int, default=1)
    policy_sample.add_argument("--seed", type=int, default=0)
    replay_policy.add_argument("trace", type=Path)
    neural_train = commands.add_parser(
        "neural-train", help="train an optional PyTorch policy"
    )
    neural_train.add_argument("settings", type=Path)
    neural_train.add_argument("checkpoint", type=Path)
    neural_train.add_argument("environments", nargs="+", type=Path)
    neural_train.add_argument("--steps", type=int, required=True)
    neural_train.add_argument("--resume", type=Path)
    neural_train.add_argument(
        "--checkpoint-every", type=int, help="save after this many updates"
    )
    neural_evaluate = commands.add_parser(
        "neural-evaluate", help="score a frozen neural checkpoint"
    )
    neural_evaluate.add_argument("checkpoint", type=Path)
    neural_evaluate.add_argument("environments", nargs="+", type=Path)
    neural_sample = commands.add_parser(
        "neural-sample", help="record seeded neural policy episodes"
    )
    replay_neural = commands.add_parser(
        "replay-neural", help="verify neural policy episodes"
    )
    for actor in (neural_sample, replay_neural):
        actor.add_argument("checkpoint", type=Path)
        actor.add_argument("environment", type=Path)
        actor.add_argument("trace", type=Path)
    neural_sample.add_argument("--count", type=int, default=1)
    neural_sample.add_argument("--seed", type=int, default=0)
    tool_run = commands.add_parser(
        "tool-run", help="run a bounded text and tool episode"
    )
    tool_run.add_argument("episode", type=Path)
    tool_run.add_argument("trace", type=Path)
    model = tool_run.add_mutually_exclusive_group(required=True)
    model.add_argument("--fixture", type=Path, help="use local model replies from JSON")
    model.add_argument(
        "--base-url", help="use an explicit Chat Completions server base URL"
    )
    tool_run.add_argument(
        "--api-key-env", help="read a bearer token from the named variable"
    )
    tool_run.add_argument(
        "--timeout", type=float, help="HTTP socket timeout in seconds"
    )
    tool_run.add_argument(
        "--memory", type=Path, help="retrieve examples from a memory store"
    )
    tool_replay = commands.add_parser(
        "replay-tools", help="verify a recorded tool episode"
    )
    tool_replay.add_argument("episode", type=Path)
    tool_replay.add_argument("trace", type=Path)
    tool_replay.add_argument(
        "--memory", type=Path, help="also verify the original memory snapshot"
    )
    learn = commands.add_parser(
        "memory-learn", help="store feedback for a verified tool episode"
    )
    learn.add_argument("memory", type=Path)
    learn.add_argument("episode", type=Path)
    learn.add_argument("trace", type=Path)
    learn.add_argument("feedback", type=Path)
    search = commands.add_parser(
        "memory-search", help="inspect the examples selected for a tool episode"
    )
    search.add_argument("memory", type=Path)
    search.add_argument("episode", type=Path)
    for retrieval in (tool_run, search):
        retrieval.add_argument(
            "--memory-top-k", type=int, help="maximum number of examples"
        )
        retrieval.add_argument(
            "--memory-bytes", type=int, help="maximum UTF-8 bytes of example context"
        )
    return parser


def _run(graph: DecisionGraph, cases: Path) -> Iterator[Trace]:
    for line, case in read_records(cases, Case.from_dict):
        try:
            yield run_case(graph, case)
        except ValueError as error:
            raise FormatError(f"{cases}:{line}: case {case.id!r}: {error}") from error


def _protect_inputs(output: Path, *inputs: Path) -> None:
    for source in inputs:
        if output.resolve() == source.resolve() or (
            output.exists() and source.exists() and output.samefile(source)
        ):
            raise FormatError(f"output would overwrite input {source}")


def _read_json(path: Path) -> object:
    try:
        return decode(path.read_bytes())
    except FormatError as error:
        raise FormatError(f"{path}: {error}") from error


def _run_episodes(
    graph: DecisionGraph, plan: RolloutPlan, path: Path
) -> Iterator[EpisodeTrace]:
    for line, episode in read_records(path, Episode.from_dict, id_label="episode"):
        try:
            yield run_episode(graph, plan, episode)
        except ValueError as error:
            raise FormatError(
                f"{path}:{line}: episode {episode.id!r}: {error}"
            ) from error


def _rollout(command: argparse.Namespace) -> dict[str, object]:
    graph = DecisionGraph.load(command.graph)
    plan = RolloutPlan.from_dict(graph, _read_json(command.plan))
    if command.command == "rollout":
        _protect_inputs(command.trace, command.graph, command.plan, command.episodes)
        traces = _run_episodes(graph, plan, command.episodes)
        return {"written": write_traces(command.trace, traces)}
    verified = 0
    for line, trace in read_records(
        command.trace, EpisodeTrace.from_dict, id_label="episode"
    ):
        try:
            verify_episode(graph, plan, trace)
        except ValueError as error:
            raise FormatError(
                f"{command.trace}:{line}: episode {trace.id!r}: {error}"
            ) from error
        verified += 1
    return {"verified": verified}


def _policy(command: argparse.Namespace) -> dict[str, object]:
    graph = _read_json(command.graph)
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    if command.command == "policy-optimize":
        return optimize_policy(
            graph, environment, _read_json(command.settings)
        ).to_dict()
    policy = CategoricalPolicy(DecisionGraph.from_dict(graph), environment)
    if command.command == "policy-evaluate":
        return {
            "schema": "ldp.policy-objective.v2",
            "graph_sha256": policy.graph.fingerprint,
            "environment_sha256": environment.fingerprint,
            "probabilities": {
                state: dict(values) for state, values in policy.probabilities.items()
            },
            **policy.objective(command.parameter).to_dict(),
        }
    return _policy_records(command, policy, (command.graph, command.environment))


class _TrajectoryPolicy(Protocol):
    def sample(self, episode_id: str, *, seed: int) -> PolicyEpisode: ...
    def verify(self, trace: PolicyEpisode) -> None: ...


def _policy_records(
    command: argparse.Namespace,
    policy: _TrajectoryPolicy,
    inputs: tuple[Path, ...],
) -> dict[str, object]:
    if command.command in {"policy-sample", "neural-sample"}:
        _protect_inputs(command.trace, *inputs)
        count = integer(command.count, "episode count", 1, _MAX_SAMPLED_EPISODES)
        seed = integer(
            command.seed, "first policy seed", 0, MAX_POLICY_SEED - count + 1
        )
        traces = (
            policy.sample(f"episode-{index + 1}", seed=seed + index)
            for index in range(count)
        )
        return {"written": write_traces(command.trace, traces)}
    verified = 0
    for line, trace in read_records(
        command.trace, PolicyEpisode.from_dict, id_label="episode"
    ):
        try:
            policy.verify(trace)
        except ValueError as error:
            raise FormatError(f"{command.trace}:{line}: {error}") from error
        verified += 1
    if not verified:
        raise FormatError(f"{command.trace}: policy trace has no episodes")
    return {"verified": verified}


def _neural(command: argparse.Namespace) -> dict[str, object]:
    try:
        from .neural import NeuralCheckpoint, PolicyTrainer, TrainerSpec, evaluate_actor
        from .neural.checkpoint import MAX_CHECKPOINT_STEPS
        from .neural.training import MAX_TRAIN_CALL_STEPS
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise FormatError(
            "neural policies require PyTorch. Install ldp[neural]."
        ) from error

    if command.command == "neural-train":
        _protect_inputs(command.checkpoint, command.settings, *command.environments)
        spec = TrainerSpec.from_dict(_read_json(command.settings))
        original = (
            NeuralCheckpoint.load(command.resume)
            if command.resume is not None
            else None
        )
        start = original.completed_steps if original is not None else 0
        maximum = min(MAX_TRAIN_CALL_STEPS, MAX_CHECKPOINT_STEPS - start)
        steps = integer(command.steps, "training steps", 1, maximum)
        every = (
            integer(
                command.checkpoint_every, "checkpoint interval", 1, MAX_TRAIN_CALL_STEPS
            )
            if command.checkpoint_every is not None
            else steps
        )
        trainer = PolicyTrainer(
            spec, _environments(command.environments), checkpoint=original
        )
        baseline = trainer.evaluate()
        final = baseline
        remaining = steps
        while remaining:
            count = min(every, remaining)
            trainer.fit(count)
            final = trainer.evaluate()
            trainer.checkpoint().save(command.checkpoint)
            remaining -= count
        return {
            "schema": "ldp.neural-training-report.v2",
            "completed_steps": trainer.completed_steps,
            "updates": steps,
            "baseline": baseline.to_dict(),
            "final": final.to_dict(),
        }
    saved = NeuralCheckpoint.load(command.checkpoint)
    actor = saved.actor()
    if command.command == "neural-evaluate":
        return evaluate_actor(actor, _environments(command.environments)).to_dict()
    environment = PolicyEnvironment.from_dict(_read_json(command.environment))
    return _policy_records(
        command, actor.bind(environment), (command.checkpoint, command.environment)
    )


def _environments(paths: Sequence[Path]) -> list[PolicyEnvironment]:
    environments = []
    for path in paths:
        try:
            environments.append(PolicyEnvironment.from_dict(_read_json(path)))
        except FormatError as error:
            raise FormatError(f"invalid environment {path}: {error}") from error
    return environments


def _read_tool_json(path: Path) -> object:
    with path.open("rb") as handle:
        payload = handle.read(_MAX_TOOL_DOCUMENT_BYTES + 1)
    if len(payload) > _MAX_TOOL_DOCUMENT_BYTES:
        raise FormatError(
            f"{path}: tool document exceeds {_MAX_TOOL_DOCUMENT_BYTES:,} bytes"
        )
    try:
        return decode(payload)
    except FormatError as error:
        raise FormatError(f"{path}: {error}") from error


def _tool_episode(command: argparse.Namespace) -> dict[str, object]:
    from .tooling import (
        ChatCompletionsTransport,
        FixtureTransport,
        MemoryFeedback,
        MemoryStore,
        ModelTransport,
        RetrievalLimits,
        ToolEpisode,
        ToolTranscript,
        run_tool_episode,
        verify_tool_episode,
    )

    episode = ToolEpisode.from_dict(_read_tool_json(command.episode))
    store = MemoryStore(command.memory) if command.memory is not None else None
    if command.command == "memory-learn":
        assert store is not None
        _protect_inputs(
            command.memory, command.episode, command.trace, command.feedback
        )
        transcript = ToolTranscript.from_dict(_read_tool_json(command.trace))
        feedback = MemoryFeedback.from_dict(_read_tool_json(command.feedback))
        entry, added = store.learn(episode, transcript, feedback)
        return {
            "added": added,
            "demonstration_sha256": entry.demonstration.id,
            "mean_reward": float(entry.quality),
            "ratings": len(entry.ratings),
        }
    if command.command == "replay-tools":
        transcript = ToolTranscript.from_dict(_read_tool_json(command.trace))
        verify_tool_episode(episode, transcript)
        if store is not None:
            if transcript.memory is None:
                raise FormatError("recorded tool episode has no memory selection")
            store.verify_selection(episode, transcript.memory)
        return {"verified": 1, **transcript.summary()}

    selection = None
    if store is not None:
        defaults = RetrievalLimits()
        selection = store.select(
            episode,
            RetrievalLimits(
                defaults.top_k
                if command.memory_top_k is None
                else command.memory_top_k,
                defaults.max_bytes
                if command.memory_bytes is None
                else command.memory_bytes,
            ),
        )
    elif command.memory_top_k is not None or command.memory_bytes is not None:
        raise FormatError("memory retrieval limits require --memory")
    if command.command == "memory-search":
        assert selection is not None
        return selection.to_dict()

    _protect_inputs(
        command.trace,
        command.episode,
        *(path for path in (command.memory, command.fixture) if path is not None),
    )
    transport: ModelTransport
    if command.fixture is not None:
        if command.api_key_env is not None or command.timeout is not None:
            raise FormatError("HTTP token and timeout options require --base-url")
        transport = FixtureTransport.from_dict(_read_tool_json(command.fixture))
    else:
        key = None
        if command.api_key_env is not None:
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", command.api_key_env) is None:
                raise FormatError(
                    "API key variable must be an environment variable name"
                )
            key = os.environ.get(command.api_key_env)
            if not key:
                raise FormatError("the named API key variable is unset or empty")
        timeout = 20.0 if command.timeout is None else command.timeout
        transport = ChatCompletionsTransport(
            command.base_url, api_key=key, timeout=timeout
        )
    transcript = run_tool_episode(episode, transport, memory=selection)
    write_traces(command.trace, (transcript,))
    return transcript.summary()


def main(argv: Sequence[str] | None = None) -> int:
    command = _parser().parse_args(argv)
    response: Mapping[str, object]
    try:
        if command.command == "score":
            traces = (
                trace for _, trace in read_records(command.trace, Trace.from_dict)
            )
            report = score_traces(
                traces, abs_tol=command.abs_tol, rel_tol=command.rel_tol
            )
            response = report.to_dict()
        elif command.command == "tune":
            cases = (case for _, case in read_records(command.cases, Case.from_dict))
            holdout = (
                (case for _, case in read_records(command.holdout, Case.from_dict))
                if command.holdout is not None
                else None
            )
            response = tune_literals(
                _read_json(command.graph),
                cases,
                _read_json(command.sweep),
                holdout=holdout,
            ).to_dict()
        elif command.command in {"rollout", "replay-rollouts"}:
            response = _rollout(command)
        elif command.command in {
            "policy-evaluate",
            "policy-optimize",
            "policy-sample",
            "replay-policy",
        }:
            response = _policy(command)
        elif command.command in {
            "neural-train",
            "neural-evaluate",
            "neural-sample",
            "replay-neural",
        }:
            response = _neural(command)
        elif command.command in {
            "tool-run",
            "replay-tools",
            "memory-learn",
            "memory-search",
        }:
            response = _tool_episode(command)
        elif command.command == "score-rollouts":
            episode_traces = (
                item
                for _, item in read_records(
                    command.trace, EpisodeTrace.from_dict, id_label="episode"
                )
            )
            response = score_episodes(episode_traces).to_dict()
        else:
            graph = DecisionGraph.load(command.graph)
            if command.command == "inspect":
                response = {
                    "graph_sha256": graph.fingerprint,
                    "inputs": dict(graph.input_kinds),
                    "outputs": dict(graph.output_kinds),
                }
            elif command.command == "run":
                _protect_inputs(command.trace, command.graph, command.cases)
                response = {
                    "written": write_traces(command.trace, _run(graph, command.cases))
                }
            else:
                verified = 0
                for line, trace in read_records(command.trace, Trace.from_dict):
                    try:
                        verify_trace(graph, trace)
                    except ValueError as error:
                        raise FormatError(f"{command.trace}:{line}: {error}") from error
                    verified += 1
                response = {"verified": verified}
        print(encode(response))
        return 0
    except (OSError, ValueError) as error:
        print(f"ldp: {error}", file=sys.stderr)
        return 1
