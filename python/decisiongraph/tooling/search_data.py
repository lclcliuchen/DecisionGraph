"""Declarative inputs for bounded offline tool search."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from decisiongraph.formats import decode, encode, fields
from decisiongraph.values import FormatError, integer, number

from .episode import _MAX_TOOLS, MAX_MODEL_TURNS
from .memory import document_hash
from .protocol import (
    MAX_EPISODE_TOOL_CALLS,
    AssistantReply,
    ModelErrorCode,
    function_name,
)
from .transport import FixtureTransport

_SETTINGS_SCHEMA = "decisiongraph.tool-search.v2"
_BOUNDED_SETTINGS_SCHEMA = "decisiongraph.tool-search.v3"
_FIXTURES_SCHEMA = "decisiongraph.tool-search-fixtures.v2"
_MAX_BEAM = 16
_MAX_CANDIDATES = 256
_MAX_FIXTURE_BYTES = 512 * 1024


@dataclass(frozen=True, slots=True)
class ToolSearchSettings:
    beam_width: int
    max_expansions: int
    max_tool_calls: int
    reward_tools: tuple[str, ...]
    strategy: str = "beam"

    @classmethod
    def from_dict(cls, raw: object) -> ToolSearchSettings:
        document = fields(
            raw,
            "tool search settings",
            required={"schema", "max_expansions", "max_tool_calls"},
            optional={"beam_width", "strategy", "reward_tools"},
        )
        if document["schema"] == _SETTINGS_SCHEMA:
            if "beam_width" not in document or "strategy" in document:
                raise FormatError("beam search settings require beam_width")
            beam_width = integer(document["beam_width"], "beam_width", 1, _MAX_BEAM)
            strategy = "beam"
        elif document["schema"] == _BOUNDED_SETTINGS_SCHEMA:
            if (
                document.get("strategy") != "branch_and_bound"
                or "beam_width" in document
            ):
                raise FormatError(
                    "tool search v3 requires branch_and_bound strategy without beam_width"
                )
            beam_width = 1
            strategy = "branch_and_bound"
        else:
            raise FormatError("unknown tool search settings schema")
        names = document.get("reward_tools", [])
        if not isinstance(names, list) or len(names) > _MAX_TOOLS:
            raise FormatError(
                f"reward_tools must be an array of at most {_MAX_TOOLS} tool names"
            )
        tools = tuple(sorted(function_name(name, "reward tool name") for name in names))
        if len(set(tools)) != len(tools):
            raise FormatError("reward tools must be unique")
        return cls(
            beam_width,
            integer(document["max_expansions"], "max_expansions", 1, _MAX_CANDIDATES),
            integer(
                document["max_tool_calls"],
                "max_tool_calls",
                0,
                4 * MAX_EPISODE_TOOL_CALLS,
            ),
            tools,
            strategy,
        )

    def to_dict(self) -> dict[str, object]:
        common = {
            "max_expansions": self.max_expansions,
            "max_tool_calls": self.max_tool_calls,
            "reward_tools": list(self.reward_tools),
        }
        if self.strategy == "branch_and_bound":
            return {
                "schema": _BOUNDED_SETTINGS_SCHEMA,
                "strategy": self.strategy,
                **common,
            }
        return {"schema": _SETTINGS_SCHEMA, "beam_width": self.beam_width, **common}

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class SearchCandidate:
    id: str
    score: float
    fixture: bytes

    @classmethod
    def from_dict(cls, raw: object) -> SearchCandidate:
        document = fields(raw, "search candidate", required={"id", "score", "step"})
        tape = {"schema": "decisiongraph.tool-fixture.v2", "steps": [document["step"]]}
        FixtureTransport.from_dict(tape)
        score = number(document["score"], "search candidate score")
        return cls(
            function_name(document["id"], "search candidate ID"),
            score,
            encode(tape).encode("ascii"),
        )

    def transport(self) -> FixtureTransport:
        return FixtureTransport.from_dict(decode(self.fixture))

    def recorded(self) -> tuple[AssistantReply | None, ModelErrorCode | None]:
        step = decode(self.fixture)["steps"][0]
        if "reply" in step:
            return AssistantReply.from_dict(step["reply"]), None
        return None, ModelErrorCode(step["error"])

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "score": self.score,
            "step": decode(self.fixture)["steps"][0],
        }


def _parse_node(raw: object) -> tuple[tuple[str, ...], tuple[SearchCandidate, ...]]:
    document = fields(raw, "tool search fixture node", required={"path", "candidates"})
    path = document["path"]
    if not isinstance(path, list) or len(path) >= MAX_MODEL_TURNS:
        raise FormatError(
            f"tool search fixture path must be shorter than {MAX_MODEL_TURNS}"
        )
    address = tuple(function_name(item, "fixture path candidate ID") for item in path)
    candidates = document["candidates"]
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= _MAX_CANDIDATES:
        raise FormatError(
            f"tool search fixture node needs 1 to {_MAX_CANDIDATES} candidates"
        )
    parsed = tuple(
        sorted(
            (SearchCandidate.from_dict(item) for item in candidates),
            key=lambda item: item.id,
        )
    )
    if len({item.id for item in parsed}) != len(parsed):
        raise FormatError("tool search candidate IDs must be unique within each node")
    return address, parsed


@dataclass(frozen=True, slots=True)
class ToolSearchFixtures:
    """Immutable prefix tree with fresh, one-step fixture transports on demand."""

    nodes: Mapping[tuple[str, ...], tuple[SearchCandidate, ...]]

    @classmethod
    def from_dict(cls, raw: object) -> ToolSearchFixtures:
        document = fields(raw, "tool search fixtures", required={"schema", "nodes"})
        if document["schema"] != _FIXTURES_SCHEMA:
            raise FormatError(
                f"tool search fixtures schema must be {_FIXTURES_SCHEMA!r}"
            )
        nodes = document["nodes"]
        if not isinstance(nodes, list) or not 1 <= len(nodes) <= _MAX_CANDIDATES:
            raise FormatError(f"tool search fixtures need 1 to {_MAX_CANDIDATES} nodes")
        try:
            size = len(encode(document))
        except (TypeError, ValueError, RecursionError) as error:
            raise FormatError("tool search fixtures must be finite JSON") from error
        if size > _MAX_FIXTURE_BYTES:
            raise FormatError(
                f"tool search fixtures exceed {_MAX_FIXTURE_BYTES:,} bytes"
            )
        parsed = dict(_parse_node(node) for node in nodes)
        if len(parsed) != len(nodes) or () not in parsed:
            raise FormatError("tool search fixtures need a root and unique paths")
        if sum(map(len, parsed.values())) > _MAX_CANDIDATES:
            raise FormatError(
                f"tool search fixtures exceed {_MAX_CANDIDATES} candidates"
            )
        for path in parsed:
            if path and not any(
                item.id == path[-1] for item in parsed.get(path[:-1], ())
            ):
                raise FormatError(
                    f"tool search fixture path {path!r} has no matching parent candidate"
                )
        return cls(MappingProxyType(dict(sorted(parsed.items()))))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _FIXTURES_SCHEMA,
            "nodes": [
                {
                    "path": list(path),
                    "candidates": [item.to_dict() for item in candidates],
                }
                for path, candidates in self.nodes.items()
            ],
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())
