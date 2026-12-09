"""Bind additive reward intervals to named policy transition outcomes."""

from __future__ import annotations

from argparse import ArgumentTypeError
from dataclasses import dataclass
from fractions import Fraction
from typing import TypeAlias

from .formats import document_hash, encode, fields
from .policy import PolicyEnvironment
from .policy_records import MAX_POLICY_OUTCOMES
from .policy_return_distribution import _MAX_RATIONAL_BITS, _rational_argument
from .values import FormatError, identifier, integer

_SCHEMA = "decisiongraph.reward-change-intervals.v2"
_MAX_REWARD_FIELDS = 16_384
_MAX_INTERVAL_ROW_BYTES = 16 * 1024 * 1024
RewardField: TypeAlias = tuple[str, str, int]


def _parse_endpoint(raw: object) -> Fraction:
    if not isinstance(raw, str):
        raise FormatError("reward interval endpoints must be fraction strings")
    try:
        return _rational_argument(raw)
    except ArgumentTypeError as error:
        raise FormatError(
            "reward interval endpoint must be a bounded fraction string"
        ) from error


@dataclass(frozen=True, slots=True)
class RewardChangeInterval:
    """An additive range shared by every visit to one transition outcome."""

    state: str
    action: str
    outcome: int
    lower: Fraction
    upper: Fraction

    def __post_init__(self) -> None:
        identifier(self.state, "reward interval state")
        identifier(self.action, "reward interval action")
        integer(self.outcome, "reward interval outcome", 0, MAX_POLICY_OUTCOMES - 1)
        for endpoint in (self.lower, self.upper):
            if not isinstance(endpoint, Fraction):
                raise FormatError("reward interval endpoints must be fractions")
            if (
                max(endpoint.numerator.bit_length(), endpoint.denominator.bit_length())
                > _MAX_RATIONAL_BITS
            ):
                raise FormatError(
                    f"reward interval exceeds the {_MAX_RATIONAL_BITS:,}-bit rational limit"
                )
        if self.lower > self.upper:
            raise FormatError(
                "reward interval lower bound must be at most its upper bound"
            )

    @property
    def field(self) -> RewardField:
        return (self.state, self.action, self.outcome)

    @classmethod
    def from_dict(cls, raw: object) -> RewardChangeInterval:
        row = fields(
            raw,
            "reward interval",
            required={"state", "action", "outcome", "lower", "upper"},
        )
        return cls(
            row["state"],
            row["action"],
            row["outcome"],
            _parse_endpoint(row["lower"]),
            _parse_endpoint(row["upper"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state,
            "action": self.action,
            "outcome": self.outcome,
            "lower": str(self.lower),
            "upper": str(self.upper),
        }


@dataclass(frozen=True, slots=True)
class RewardChangeIntervals:
    """Canonical per-outcome overrides for a uniform reward radius."""

    intervals: tuple[RewardChangeInterval, ...]

    def __post_init__(self) -> None:
        if len(self.intervals) > _MAX_REWARD_FIELDS:
            raise FormatError(f"reward intervals exceed {_MAX_REWARD_FIELDS:,} fields")
        seen = set()
        row_bytes = 0
        for item in self.intervals:
            if not isinstance(item, RewardChangeInterval):
                raise FormatError(
                    "reward intervals must contain RewardChangeInterval objects"
                )
            if item.field in seen:
                raise FormatError(f"duplicate reward interval field {item.field!r}")
            seen.add(item.field)
            if row_bytes + len(item.state) + len(item.action) > _MAX_INTERVAL_ROW_BYTES:
                raise FormatError(
                    f"reward interval rows exceed {_MAX_INTERVAL_ROW_BYTES:,} bytes"
                )
            row_bytes += len(encode(item.to_dict())) + 1
            if row_bytes > _MAX_INTERVAL_ROW_BYTES:
                raise FormatError(
                    f"reward interval rows exceed {_MAX_INTERVAL_ROW_BYTES:,} bytes"
                )
        object.__setattr__(
            self,
            "intervals",
            tuple(sorted(self.intervals, key=lambda item: item.field)),
        )

    @classmethod
    def from_dict(cls, raw: object) -> RewardChangeIntervals:
        document = fields(raw, "reward intervals", required={"schema", "intervals"})
        if document["schema"] != _SCHEMA:
            raise FormatError(f"reward intervals schema must be {_SCHEMA!r}")
        entries = document["intervals"]
        if not isinstance(entries, list) or len(entries) > _MAX_REWARD_FIELDS:
            raise FormatError(
                f"reward intervals must be an array of at most {_MAX_REWARD_FIELDS:,} fields"
            )
        return cls(tuple(RewardChangeInterval.from_dict(entry) for entry in entries))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "intervals": [item.to_dict() for item in self.intervals],
        }

    @property
    def fingerprint(self) -> str:
        return document_hash(self.to_dict())

    def resolve(
        self, environment: PolicyEnvironment
    ) -> dict[RewardField, tuple[Fraction, Fraction]]:
        """Check every declared field before evaluating a plan on this environment."""
        resolved = {}
        for item in self.intervals:
            state = environment.states.get(item.state)
            branches = None if state is None else state.actions.get(item.action)
            if branches is None or item.outcome >= len(branches):
                raise FormatError(f"unknown reward interval field {item.field!r}")
            resolved[item.field] = (item.lower, item.upper)
        return resolved
