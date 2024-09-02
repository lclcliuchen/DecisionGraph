"""Command-line operations over local graph and evidence files."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from .decision import DecisionGraph
from .experiment import run_case, score_traces, verify_trace
from .formats import encode
from .records import Case, Trace, read_records, write_traces
from .values import FormatError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ldp", description="Evaluate local decision graphs")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="show graph fingerprints and scalar types")
    inspect.add_argument("graph", type=Path)
    run = commands.add_parser("run", help="generate an atomic trace from JSONL cases")
    run.add_argument("graph", type=Path)
    run.add_argument("cases", type=Path)
    run.add_argument("trace", type=Path)
    replay = commands.add_parser("replay", help="verify individual decisions against the graph")
    replay.add_argument("graph", type=Path)
    replay.add_argument("trace", type=Path)
    score = commands.add_parser("score", help="compare recorded outputs with expected values")
    score.add_argument("trace", type=Path)
    score.add_argument("--abs-tol", type=float, default=0.0)
    score.add_argument("--rel-tol", type=float, default=0.0)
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
            raise FormatError(f"trace output would overwrite input {source}")


def main(argv: Sequence[str] | None = None) -> int:
    command = _parser().parse_args(argv)
    try:
        if command.command == "score":
            traces = (trace for _, trace in read_records(command.trace, Trace.from_dict))
            report = score_traces(traces, abs_tol=command.abs_tol, rel_tol=command.rel_tol)
            response = report.to_dict()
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
                response = {"written": write_traces(command.trace, _run(graph, command.cases))}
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
