"""Client profiles, scheduled cash flows and mid-horizon profile changes."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from src.domain import DataError

CASHFLOW_KINDS = ("contribution", "withdrawal", "full_redemption")
MUTABLE_FIELDS = (
    "risk_score",
    "max_asset_risk",
    "max_asset_weight",
    "class_caps",
    "restricted",
    "liquidity_reserve",
    "max_drawdown",
)


@dataclass(frozen=True)
class ClientProfile:
    client_id: str
    risk_score: int  # 1 conservative .. 5 aggressive
    horizon_years: float
    initial_cash: float
    liquidity_reserve: float  # minimum cash fraction of NAV after any buy
    max_asset_weight: float  # per-asset concentration cap
    class_caps: Mapping[str, float]  # per-asset-class cap; unlisted classes are capped at 0
    restricted: frozenset[str]  # assets the client excludes
    max_asset_risk: int  # highest asset risk rating that is suitable
    max_drawdown: float  # drawdown tolerance used by the RiskAgent

    def __post_init__(self) -> None:
        object.__setattr__(self, "class_caps", MappingProxyType(dict(self.class_caps)))
        object.__setattr__(self, "restricted", frozenset(self.restricted))
        validate_profile(self)

    def class_cap(self, asset_class: str) -> float:
        return float(self.class_caps.get(asset_class, 0.0))

    def with_updates(self, updates: Mapping[str, Any]) -> ClientProfile:
        bad = set(updates) - set(MUTABLE_FIELDS)
        if bad:
            raise DataError(f"{self.client_id}: profile change has unknown fields {sorted(bad)}")
        kw = dict(updates)
        if "restricted" in kw:
            kw["restricted"] = frozenset(kw["restricted"])
        return dataclasses.replace(self, **kw)


def _in(v: float, lo: float, hi: float) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v) and lo <= v <= hi


def validate_profile(p: ClientProfile) -> None:
    where = f"client {p.client_id}"
    if not isinstance(p.risk_score, int) or not 1 <= p.risk_score <= 5:
        raise DataError(f"{where}: risk_score must be an integer 1..5")
    if not isinstance(p.max_asset_risk, int) or not 1 <= p.max_asset_risk <= 5:
        raise DataError(f"{where}: max_asset_risk must be an integer 1..5")
    if not _in(p.initial_cash, 0.0, 1e15):
        raise DataError(f"{where}: initial_cash must be >= 0")
    if not _in(p.liquidity_reserve, 0.0, 0.99):
        raise DataError(f"{where}: liquidity_reserve must be in [0, 0.99]")
    if not _in(p.max_asset_weight, 0.0, 1.0):
        raise DataError(f"{where}: max_asset_weight must be in [0, 1]")
    if not _in(p.max_drawdown, 0.0, 1.0):
        raise DataError(f"{where}: max_drawdown must be in [0, 1]")
    for cls, cap in p.class_caps.items():
        if not _in(cap, 0.0, 1.0):
            raise DataError(f"{where}: class cap {cls}={cap} must be in [0, 1]")


@dataclass(frozen=True)
class CashFlow:
    day: int
    kind: str
    amount: float | None = None  # contribution / fixed withdrawal (INR)
    pct: float | None = None  # withdrawal as a fraction of NAV on that day

    def __post_init__(self) -> None:
        if self.kind not in CASHFLOW_KINDS:
            raise DataError(f"cash flow kind {self.kind!r} not in {CASHFLOW_KINDS}")
        if self.day < 0:
            raise DataError("cash flow day must be >= 0")
        if self.kind == "contribution" and not (
            self.amount is not None and _in(self.amount, 0, 1e15)
        ):
            raise DataError("contribution needs amount >= 0")
        if self.kind == "withdrawal":
            if (self.amount is None) == (self.pct is None):
                raise DataError("withdrawal needs exactly one of amount / pct")
            if self.amount is not None and not _in(self.amount, 0, 1e15):
                raise DataError("withdrawal amount must be >= 0")
            if self.pct is not None and not _in(self.pct, 0.0, 1.0):
                raise DataError("withdrawal pct must be in [0, 1]")


@dataclass(frozen=True)
class ProfileChange:
    day: int
    updates: Mapping[str, Any]


@dataclass(frozen=True)
class ClientSpec:
    """Everything known about a client: base profile plus scheduled events."""

    profile: ClientProfile
    cashflows: tuple[CashFlow, ...] = ()
    changes: tuple[ProfileChange, ...] = ()
    _timeline: tuple[tuple[int, ClientProfile], ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        timeline = [(-1, self.profile)]
        cur = self.profile
        for ch in sorted(self.changes, key=lambda c: c.day):
            cur = cur.with_updates(ch.updates)
            timeline.append((ch.day, cur))
        object.__setattr__(self, "_timeline", tuple(timeline))

    @property
    def client_id(self) -> str:
        return self.profile.client_id

    def profile_at(self, day: int) -> ClientProfile:
        """Profile in force on `day` (a change dated d applies from day d onward)."""
        cur = self._timeline[0][1]
        for d, prof in self._timeline:
            if d <= day:
                cur = prof
            else:
                break
        return cur

    def cashflows_on(self, day: int) -> list[CashFlow]:
        return [c for c in self.cashflows if c.day == day]
