"""Prepare case-local lookup data using the episode's tool contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

from decisiongraph.formats import encode
from decisiongraph.values import FormatError, kind_of

from .episode import _MAX_TOOLS, ToolEpisode
from .tools import Operation, ToolSpec

_MAX_LOOKUP_OVERRIDE_BYTES = 256 * 1024


def _parse_lookup_overrides(raw: object) -> Mapping[str, ToolSpec]:
    if not isinstance(raw, dict) or not 1 <= len(raw) <= _MAX_TOOLS:
        raise FormatError("workflow lookup_entries must be a nonempty bounded object")
    tables = {}
    size = 1
    for name, entries in raw.items():
        tool = ToolSpec.from_dict({
            "name": name,
            "operation": Operation.LOOKUP,
            "entries": entries,
        })
        size += len(encode(tool.name)) + len(encode(dict(tool.entries))) + 2
        if size > _MAX_LOOKUP_OVERRIDE_BYTES:
            raise FormatError(
                f"workflow lookup entries exceed {_MAX_LOOKUP_OVERRIDE_BYTES:,} bytes"
            )
        tables[tool.name] = tool
    return MappingProxyType(tables)


def _apply_lookup_overrides(
    episode: ToolEpisode, overrides: Mapping[str, ToolSpec]
) -> ToolEpisode:
    registry = {tool.name: tool for tool in episode.tools}
    for name, override in overrides.items():
        declared = registry.get(name)
        if declared is None or declared.operation is not Operation.LOOKUP:
            raise FormatError(
                f"workflow lookup override {name!r} requires a declared lookup tool"
            )
        if override.name != name or override.operation is not Operation.LOOKUP:
            raise FormatError(
                f"workflow lookup override {name!r} has a mismatched declaration"
            )
        kinds = {kind_of(value) for value in declared.entries.values()}
        if any(kind_of(value) not in kinds for value in override.entries.values()):
            raise FormatError(
                f"workflow lookup override {name!r} introduces an undeclared result type"
            )
    return replace(
        episode, tools=tuple(overrides.get(tool.name, tool) for tool in episode.tools)
    )
