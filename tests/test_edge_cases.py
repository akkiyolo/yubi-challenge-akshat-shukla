"""Edge cases from the brief, each run through the full engine (gate + invariants live)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.clients.profile import CashFlow, ClientProfile, ClientSpec, ProfileChange
from src.config import AppConfig
from src.domain import AssetMeta
from src.market.data import MarketData
from src.market.synthetic import business_dates, generate_market
from src.simulation.engine import RunResult, Simulation
from tests.conftest import small_cfg

DAYS = 100


def client(cid: str = "C1", **kw: object) -> ClientProfile:
    base: dict[str, object] = dict(
        client_id=cid,
        risk_score=4,
        horizon_years=5.0,
        initial_cash=1_000_000.0,
        liquidity_reserve=0.05,
        max_asset_weight=0.35,
        class_caps={
            "equity": 0.75,
            "govt_bond": 1.0,
            "corp_bond": 0.5,
            "commodity": 0.15,
            "cash": 1.0,
        },
        restricted=frozenset(),
        max_asset_risk=4,
        max_drawdown=0.25,
    )
    base.update(kw)
    return ClientProfile(**base)  # type: ignore[arg-type]


def synth(cfg: AppConfig, scenario: str = "base", seed: int = 3) -> MarketData:
    c = small_cfg(cfg, days=DAYS)
    return generate_market(
        c.market, c.simulation, c.scenario(scenario), np.random.default_rng(seed)
    )


def simulate(
    cfg: AppConfig, market: MarketData, specs: list[ClientSpec], scenario: str = "base"
) -> RunResult:
    c = small_cfg(cfg, days=market.sim_days)
    return Simulation(
        c, market, specs, scenario, c.scenario(scenario), 1, np.random.default_rng(1)
    ).run()


def assert_clean(res: RunResult) -> None:
    assert res.invariants.executed_breaches == 0
    assert res.invariants.max_conservation_error < 1e-8
    assert res.invariants.min_cash >= -1e-6


def test_zero_cash_client(cfg: AppConfig) -> None:
    res = simulate(
        cfg, synth(cfg), [ClientSpec(client("C1", initial_cash=0.0)), ClientSpec(client("C2"))]
    )
    assert_clean(res)
    assert res.nav[:, 0].max() == 0.0


def test_client_withdraws_100_percent(cfg: AppConfig) -> None:
    spec = ClientSpec(client(), cashflows=(CashFlow(day=40, kind="withdrawal", pct=1.0),))
    res = simulate(cfg, synth(cfg), [spec])
    assert_clean(res)
    assert res.nav[-1, 0] < 0.02 * res.nav[39, 0]
    assert -res.flows[:, 0].min() > 0.9 * res.nav[39, 0]


def test_full_redemption_closes_account(cfg: AppConfig) -> None:
    spec = ClientSpec(client(), cashflows=(CashFlow(day=50, kind="full_redemption"),))
    res = simulate(cfg, synth(cfg), [spec])
    assert_clean(res)
    st = res.ledger.state("C1")
    assert st.redeem_all and st.cash == 0.0 and np.all(st.holdings == 0.0)
    assert res.nav[-1, 0] == 0.0


def test_asset_suspended_while_held(cfg: AppConfig) -> None:
    m = synth(cfg, "stress")  # stress suspends one risky asset mid-horizon
    res = simulate(
        cfg, m, [ClientSpec(client(f"C{i}", max_asset_risk=5)) for i in range(4)], "stress"
    )
    assert_clean(res)
    k = int(np.flatnonzero((~m.tradable).any(axis=0))[0])
    sid = m.assets[k].asset_id
    halted_days = {d for d in range(m.sim_days) if not m.tradable[m.row(d), k]}
    fills = [
        e for e in res.ledger if e.type == "fill" and e.asset_id == sid and e.day in halted_days
    ]
    assert fills == []
    gate_blocks = [
        e for e in res.ledger if e.type == "gate" and e.asset_id == sid and e.day in halted_days
    ]
    assert all(e.status == "REJECTED" for e in gate_blocks)


def test_single_asset_universe(cfg: AppConfig) -> None:
    n = 80 + DAYS
    rng = np.random.default_rng(0)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (n, 1)), axis=0))
    m = MarketData(
        business_dates(n),
        (AssetMeta("ONLY", "equity", 3),),
        prices,
        np.ones((n, 1), bool),
        np.zeros(n, np.int8),
        80,
    )
    res = simulate(cfg, m, [ClientSpec(client())])
    assert_clean(res)
    h = res.ledger.state("C1").holdings[0] * prices[-1, 0]
    assert 0 < h <= 0.35 * res.nav[-1, 0] + 1e-6  # capped by the per-asset limit


def test_extreme_minus_50_percent_day(cfg: AppConfig) -> None:
    m = synth(cfg)
    p = m.prices.copy()
    crash = m.row(60)
    eq = [i for i, a in enumerate(m.assets) if a.asset_class == "equity"]
    p[crash:, eq] *= 0.5
    m2 = dataclasses.replace(m, prices=p, tradable=m.tradable.copy(), regime=m.regime.copy())
    res = simulate(
        cfg, m2, [ClientSpec(client(f"C{i}", risk_score=5, max_asset_risk=5)) for i in range(3)]
    )
    assert_clean(res)
    assert (res.nav[60] < res.nav[59]).all()


def test_profile_downgrade_mid_horizon(cfg: AppConfig) -> None:
    down = {
        "risk_score": 1,
        "max_asset_risk": 1,
        "max_drawdown": 0.05,
        "class_caps": {"govt_bond": 1.0, "cash": 1.0},
        "max_asset_weight": 0.5,
    }
    spec = ClientSpec(
        client(risk_score=5, max_asset_risk=5), changes=(ProfileChange(day=50, updates=down),)
    )
    m = synth(cfg)
    res = simulate(cfg, m, [spec])
    assert_clean(res)
    bad = [
        i
        for i, a in enumerate(m.assets)
        if a.risk_rating > 1 or a.asset_class not in ("govt_bond", "cash")
    ]
    assert np.all(res.ledger.state("C1").holdings[bad] == 0.0)  # everything unsuitable was sold
    late_buys = [e for e in res.ledger if e.type == "fill" and e.day >= 50 and e.side == "BUY"]
    assert all(m.assets[m.asset_ids.index(e.asset_id)].risk_rating <= 1 for e in late_buys)


def test_simultaneous_withdrawals(cfg: AppConfig) -> None:
    specs = [
        ClientSpec(client(f"C{i}"), cashflows=(CashFlow(day=45, kind="withdrawal", pct=0.5),))
        for i in range(6)
    ]
    res = simulate(cfg, synth(cfg), specs)
    assert_clean(res)
    for k in range(6):
        paid = -res.flows[45:, k].sum()
        assert paid == pytest.approx(0.5 * res.nav[44, k], rel=0.05)


def test_contribution_after_redemption_is_ignored(cfg: AppConfig) -> None:
    spec = ClientSpec(
        client(),
        cashflows=(
            CashFlow(day=30, kind="full_redemption"),
            CashFlow(day=60, kind="contribution", amount=5000.0),
        ),
    )
    res = simulate(cfg, synth(cfg), [spec])
    assert_clean(res)
    assert res.flows[60, 0] == 0.0
