"""Deterministic case folds that keep whole input groups together."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
from types import MappingProxyType

from .experiment import ReplayMismatchError
from .formats import document_hash, encode, fields
from .literal_fit import _MAX_CASES
from .records import Case
from .tuning import _case_set_sha256
from .values import FormatError, identifier, integer

_SETTINGS = "decisiongraph.case-fold-settings.v2"
_SCHEMA = "decisiongraph.case-fold-report.v2"
_MAX_GROUP_FIELDS = 16
_MAX_FOLDS = 16
_MAX_SEED = (1 << 63) - 1


@dataclass(frozen=True, slots=True)
class CaseFoldSettings:
    """Choose grouping fields, the fold count, and a stable tie-breaking seed."""

    group_by: tuple[str, ...]
    folds: int
    seed: int = 0

    @classmethod
    def from_dict(cls, raw: object) -> CaseFoldSettings:
        value = fields(
            raw,
            "case fold settings",
            required={"schema", "group_by", "folds"},
            optional={"seed"},
        )
        if value["schema"] != _SETTINGS:
            raise FormatError(f"case fold settings schema must be {_SETTINGS!r}")
        raw_group_by = value["group_by"]
        if (
            not isinstance(raw_group_by, list)
            or not 1 <= len(raw_group_by) <= _MAX_GROUP_FIELDS
        ):
            raise FormatError(
                f"case folds require 1 to {_MAX_GROUP_FIELDS} grouping fields"
            )
        group_by = tuple(
            identifier(name, "case fold grouping field") for name in raw_group_by
        )
        if len(set(group_by)) != len(group_by):
            raise FormatError("case fold grouping fields must be unique")
        return cls(
            group_by,
            integer(value["folds"], "case fold count", 2, _MAX_FOLDS),
            integer(value.get("seed", 0), "case fold seed", 0, _MAX_SEED),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SETTINGS,
            "group_by": list(self.group_by),
            "folds": self.folds,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True)
class CaseFold:
    """The cases and label coverage allocated to one held-out fold."""

    group_fingerprints: tuple[str, ...]
    cases: tuple[Case, ...]
    label_counts: Mapping[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "group_sha256s": list(self.group_fingerprints),
            "case_ids": [case.id for case in self.cases],
            "cases_sha256": _case_set_sha256(self.cases),
            "label_counts": dict(self.label_counts),
        }


@dataclass(frozen=True, slots=True)
class GroupedCaseFolds:
    """A group partition bound to its source data, order, and settings."""

    settings: CaseFoldSettings
    source: tuple[Case, ...]
    folds: tuple[CaseFold, ...]

    def split(self, index: int) -> tuple[tuple[Case, ...], tuple[Case, ...]]:
        """Return training cases and validation cases in their source order."""
        index = integer(index, "validation fold index", 0, len(self.folds) - 1)
        validation = self.folds[index].cases
        excluded = {case.id for case in validation}
        return tuple(
            case for case in self.source if case.id not in excluded
        ), validation

    def summary(self) -> dict[str, object]:
        return {
            "cases": len(self.source),
            "fold_cases": [len(fold.cases) for fold in self.folds],
            "fold_groups": [len(fold.group_fingerprints) for fold in self.folds],
            "fold_label_counts": [dict(fold.label_counts) for fold in self.folds],
            "source_sha256": _case_set_sha256(self.source),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "settings": self.settings.to_dict(),
            "source_sha256": _case_set_sha256(self.source),
            "folds": [fold.to_dict() for fold in self.folds],
        }


def _group(case: Case, group_by: tuple[str, ...]) -> str:
    values = []
    for field in group_by:
        if field not in case.inputs:
            raise FormatError(f"case {case.id!r} lacks grouping input {field!r}")
        value = case.inputs[field]
        # Numeric zeros form one group, while JSON keeps booleans and strings typed.
        values.append(0.0 if type(value) is float and value == 0 else value)
    return document_hash({"fields": list(group_by), "values": values})


def _allocate(groups: Mapping[str, int], config: CaseFoldSettings) -> dict[str, int]:
    if len(groups) < config.folds:
        raise FormatError("case fold count exceeds the number of distinct input groups")
    ordered = sorted(
        groups,
        key=lambda group: (
            -groups[group],
            document_hash({"seed": config.seed, "group_sha256": group}),
            group,
        ),
    )
    counts = [0] * config.folds
    assignment = {}
    for group in ordered:
        index = min(range(config.folds), key=counts.__getitem__)
        assignment[group] = index
        counts[index] += groups[group]
    return assignment


def partition_case_folds(cases: Iterable[Case], settings: object) -> GroupedCaseFolds:
    """Balance whole input groups over deterministic validation folds."""
    config = CaseFoldSettings.from_dict(settings)
    rows = tuple(
        Case.from_dict(case.to_dict()) for case in islice(cases, _MAX_CASES + 1)
    )
    if len(rows) > _MAX_CASES:
        raise FormatError(f"case folds exceed {_MAX_CASES} cases")
    if len({case.id for case in rows}) != len(rows):
        raise FormatError("case folds contain duplicate case IDs")
    memberships = [_group(case, config.group_by) for case in rows]
    assignment = _allocate(Counter(memberships), config)
    fold_rows: list[list[Case]] = [[] for _ in range(config.folds)]
    fold_groups: list[set[str]] = [set() for _ in range(config.folds)]
    for case, group in zip(rows, memberships, strict=True):
        index = assignment[group]
        fold_rows[index].append(case)
        fold_groups[index].add(group)
    outputs = sorted({name for case in rows for name in case.expected})
    folds = []
    for cohort, groups in zip(fold_rows, fold_groups, strict=True):
        observed = Counter(name for case in cohort for name in case.expected)
        counts = MappingProxyType({name: observed[name] for name in outputs})
        folds.append(CaseFold(tuple(sorted(groups)), tuple(cohort), counts))
    return GroupedCaseFolds(config, rows, tuple(folds))


def verify_case_folds(
    cases: Iterable[Case], settings: object, raw: object
) -> GroupedCaseFolds:
    """Rebuild the partition and verify its ordered cases and group membership."""
    document = fields(
        raw,
        "case fold report",
        required={"schema", "settings", "source_sha256", "folds"},
    )
    if document["schema"] != _SCHEMA:
        raise FormatError(f"case fold report schema must be {_SCHEMA!r}")
    folds = partition_case_folds(cases, settings)
    if document["source_sha256"] != _case_set_sha256(folds.source):
        raise ReplayMismatchError("case fold source differs")
    try:
        raw_bytes = encode(document)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReplayMismatchError("case fold report is not finite JSON") from error
    if raw_bytes != encode(folds.to_dict()):
        raise ReplayMismatchError(
            "case fold report differs from deterministic partition"
        )
    return folds
