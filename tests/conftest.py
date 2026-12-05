"""Shared fixtures and builders for tests."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from src.clients.profile import ClientProfile
from src.compliance.gate import PortfolioState
from src.config import AppConfig, Rules, load_config
from src.domain import AssetMeta
from src.market.costs import CostModel
from src.market.view import MarketSnapshot

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "data" / "sample" / "config.yaml"

ASSETS = (
    AssetMeta("EQ", "equity", 4),
    AssetMeta("EQ2", "equity", 3),
    AssetMeta("BOND", "govt_bond", 1),
    AssetMeta("GOLD", "commodity", 3),
    AssetMeta("CASHF", "cash", 1),
)


@pytest.fixture(scope="session")
def cfg() -> AppConfig:
    return load_config(CONFIG_PATH)


def small_cfg(cfg: AppConfig, days: int = 120, warmup: int = 80) -> AppConfig:
    """Config shrunk for fast simulations (shorter warmup / estimation window)."""
    sim = dataclasses.replace(cfg.simulation, days=days, warmup_days=warmup)
    strat = dataclasses.replace(
        cfg.strategy, research_window=60, min_history=40, reoptimize_every=10
    )
    return dataclasses.replace(cfg, simulation=sim, strategy=strat)


def rules(**kw: float) -> Rules:
    base = dict(max_daily_turnover=0.5, anti_churn_days=5, min_trade_value=100.0, resize_slack=1e-7)
    base.update(kw)
    return Rules(**base)  # type: ignore[arg-type]


COSTS = CostModel.from_bps(5, 5)
ZERO_COSTS = CostModel(0.0, 0.0)


def profile(**kw: object) -> ClientProfile:
    base: dict[str, object] = dict(
        client_id="C1",
        risk_score=3,
        horizon_years=5.0,
        initial_cash=1_000_000.0,
        liquidity_reserve=0.05,
        max_asset_weight=0.30,
        class_caps={"equity": 0.6, "govt_bond": 1.0, "commodity": 0.15, "cash": 1.0},
        restricted=frozenset(),
        max_asset_risk=3,
        max_drawdown=0.15,
    )
    base.update(kw)
    return ClientProfile(**base)  # type: ignore[arg-type]


def snapshot(
    prices: tuple[float, ...] = (100.0, 50.0, 10.0, 20.0, 1.0),
    tradable: tuple[bool, ...] | None = None,
    day: int = 10,
    assets: tuple[AssetMeta, ...] = ASSETS,
) -> MarketSnapshot:
    return MarketSnapshot(
        day=day,
        assets=assets,
        prices=prices,
        tradable=tradable if tradable is not None else tuple(True for _ in assets),
        index=MappingProxyType({a.asset_id: i for i, a in enumerate(assets)}),
    )


def state(
    cash: float = 1_000_000.0,
    holdings: tuple[float, ...] | None = None,
    pending: float = 0.0,
    redeem_all: bool = False,
    last_sell: dict[str, int] | None = None,
    day: int = 10,
    n: int = len(ASSETS),
) -> PortfolioState:
    return PortfolioState(
        account_id="C1",
        day=day,
        cash=cash,
        holdings=holdings if holdings is not None else tuple(0.0 for _ in range(n)),
        pending_withdrawal=pending,
        redeem_all=redeem_all,
        last_sell_day=MappingProxyType(dict(last_sell or {})),
    )


def post_trade(
    st: PortfolioState, snap: MarketSnapshot, approved: object, costs: CostModel
) -> tuple[float, np.ndarray]:
    """Apply an approved batch with the executor's arithmetic, return (cash, holdings)."""
    from src.domain import Side

    cash = st.cash
    h = np.array(st.holdings, dtype=float)
    for o in approved:  # type: ignore[attr-defined]
        i = snap.index[o.asset_id]
        unit = costs.cash_per_unit(o.side, snap.prices[i])
        if o.side is Side.BUY:
            h[i] += o.quantity
            cash -= o.quantity * unit
        else:
            h[i] -= o.quantity
            cash += o.quantity * unit
    return cash, h


def run_small(
    cfg: AppConfig, scenario: str = "base", seed: int = 7, accounts: int = 12, days: int = 120
):  # type: ignore[no-untyped-def]
    """A short full simulation (fast enough for unit-test suites)."""
    from src.simulation.runner import RunSpec, run

    return run(small_cfg(cfg, days=days), RunSpec(seed=seed, scenario=scenario, accounts=accounts))
