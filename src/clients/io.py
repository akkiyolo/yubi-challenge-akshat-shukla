"""Client book YAML I/O.

Schema (data/sample/clients.yaml):
  clients:
    - client_id: C001
      risk_score: 3              # 1..5
      horizon_years: 7
      initial_cash: 2500000.0
      liquidity_reserve: 0.05    # min cash / NAV after any buy
      max_asset_weight: 0.30
      class_caps: {equity: 0.6, govt_bond: 1.0, corp_bond: 0.5, commodity: 0.15, cash: 1.0}
      restricted: [EQ_SMALL]
      max_asset_risk: 3          # highest suitable asset risk rating
      max_drawdown: 0.15
      cashflows:
        - {day: 21, kind: contribution, amount: 25000.0}
        - {day: 300, kind: withdrawal, pct: 0.2}
        - {day: 450, kind: full_redemption}
      profile_changes:
        - {day: 250, updates: {risk_score: 2, max_asset_risk: 2}}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.clients.profile import CashFlow, ClientProfile, ClientSpec, ProfileChange
from src.domain import DataError

PROFILE_KEYS = (
    "client_id",
    "risk_score",
    "horizon_years",
    "initial_cash",
    "liquidity_reserve",
    "max_asset_weight",
    "class_caps",
    "restricted",
    "max_asset_risk",
    "max_drawdown",
)


def spec_from_dict(raw: dict[str, Any]) -> ClientSpec:
    allowed = set(PROFILE_KEYS) | {"cashflows", "profile_changes"}
    unknown = set(raw) - allowed
    missing = set(PROFILE_KEYS) - set(raw)
    who = raw.get("client_id", "?")
    if unknown:
        raise DataError(f"client {who}: unknown keys {sorted(unknown)}")
    if missing:
        raise DataError(f"client {who}: missing keys {sorted(missing)}")
    prof_kw = {k: raw[k] for k in PROFILE_KEYS}
    prof_kw["restricted"] = frozenset(prof_kw["restricted"] or [])
    prof_kw["initial_cash"] = float(prof_kw["initial_cash"])
    profile = ClientProfile(**prof_kw)
    flows = tuple(CashFlow(**cf) for cf in raw.get("cashflows") or [])
    changes = tuple(
        ProfileChange(day=int(c["day"]), updates=dict(c["updates"]))
        for c in raw.get("profile_changes") or []
    )
    return ClientSpec(profile=profile, cashflows=flows, changes=changes)


def spec_to_dict(spec: ClientSpec) -> dict[str, Any]:
    p = spec.profile
    out: dict[str, Any] = {
        "client_id": p.client_id,
        "risk_score": p.risk_score,
        "horizon_years": p.horizon_years,
        "initial_cash": p.initial_cash,
        "liquidity_reserve": p.liquidity_reserve,
        "max_asset_weight": p.max_asset_weight,
        "class_caps": dict(p.class_caps),
        "restricted": sorted(p.restricted),
        "max_asset_risk": p.max_asset_risk,
        "max_drawdown": p.max_drawdown,
    }
    out["cashflows"] = [
        {
            k: v
            for k, v in (("day", c.day), ("kind", c.kind), ("amount", c.amount), ("pct", c.pct))
            if v is not None
        }
        for c in spec.cashflows
    ]
    out["profile_changes"] = [{"day": c.day, "updates": dict(c.updates)} for c in spec.changes]
    return out


def load_clients(path: str | Path) -> list[ClientSpec]:
    p = Path(path)
    if not p.is_file():
        raise DataError(f"client file not found: {p}")
    with p.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or not isinstance(raw.get("clients"), list):
        raise DataError(f"{p}: expected a top-level 'clients' list")
    specs = [spec_from_dict(c) for c in raw["clients"]]
    ids = [s.client_id for s in specs]
    if len(set(ids)) != len(ids):
        raise DataError(f"{p}: duplicate client ids")
    return specs


def save_clients(specs: list[ClientSpec], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(
            {"clients": [spec_to_dict(s) for s in specs]}, fh, sort_keys=False, width=120
        )
