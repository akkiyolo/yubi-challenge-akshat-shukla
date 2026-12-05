"""Agent maths: Ledoit-Wolf, risk parity, MVO, cap water-filling, risk hysteresis."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest

from src.agents.messages import AccountView, ResearchEstimate, RiskSignal, frozen_array
from src.agents.optim import (
    apply_caps,
    ledoit_wolf_corr,
    mean_variance,
    project_capped_simplex,
    risk_parity,
)
from src.agents.portfolio import PortfolioAgent
from src.agents.rebalance import RebalanceAgent
from src.agents.risk import RiskAgent
from src.config import AppConfig
from src.domain import Side
from tests.conftest import ASSETS, COSTS, profile, rules

RNG = np.random.default_rng(0)


def random_cov(n: int) -> np.ndarray:
    a = RNG.normal(size=(n, n))
    return a @ a.T / n + np.eye(n) * 0.01


def test_ledoit_wolf_properties() -> None:
    r = RNG.normal(size=(60, 6)) * np.array([0.001, 0.01, 0.02, 0.005, 0.03, 0.0002])
    std, corr, delta = ledoit_wolf_corr(r)
    assert 0.0 <= delta <= 1.0
    assert np.allclose(np.diag(corr), 1.0) and np.linalg.eigvalsh(corr).min() > 0
    assert np.allclose(std, r.std(axis=0))  # variances are preserved, only correlations shrink


def test_ledoit_wolf_shrinks_more_with_fewer_samples() -> None:
    big = RNG.normal(size=(2000, 8))
    assert ledoit_wolf_corr(big[:20])[2] > ledoit_wolf_corr(big)[2]


@pytest.mark.parametrize("n", [1, 2, 5, 9])
def test_risk_parity_equal_contributions(n: int) -> None:
    cov = random_cov(n)
    w = risk_parity(cov)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    rc = w * (cov @ w)
    assert np.allclose(rc, rc.mean(), rtol=1e-6)


def test_capped_simplex_projection() -> None:
    for _ in range(500):
        n = int(RNG.integers(1, 10))
        v, u = RNG.normal(size=n) * 3, RNG.uniform(0.05, 1, n)
        w = project_capped_simplex(v, u, 1.0)
        assert w.sum() == pytest.approx(min(1.0, u.sum()))
        assert (w >= 0).all() and (w <= u + 1e-15).all()


def test_mean_variance_respects_bounds_and_prefers_return() -> None:
    cov = np.diag([0.04, 0.04, 0.04])
    mu = np.array([0.05, 0.10, 0.20])
    w = mean_variance(mu, cov, 2.0, np.array([1.0, 1.0, 0.5]))
    assert w.sum() == pytest.approx(1.0) and w[2] == pytest.approx(0.5) and w[1] > w[0]


def test_apply_caps_enforces_asset_and_class_caps() -> None:
    w = np.array([0.5, 0.3, 0.1, 0.1])
    out = apply_caps(
        w, np.full(4, 0.35), ["eq", "eq", "bd", "cs"], {"eq": 0.6, "bd": 1.0, "cs": 1.0}
    )
    assert (out <= 0.35 + 1e-12).all()
    assert out[:2].sum() <= 0.6 + 1e-12
    assert out.sum() <= w.sum() + 1e-12


def test_risk_agent_hysteresis(cfg: AppConfig) -> None:
    agent = RiskAgent(cfg.strategy.derisk, 50)
    prof = profile(max_drawdown=0.10)

    def view(twr: float) -> AccountView:
        return AccountView(
            "C1",
            0,
            0.0,
            frozen_array([0.0]),
            frozen_array([1.0]),
            1.0,
            0.0,
            False,
            twr,
            MappingProxyType({}),
        )

    levels = [agent.assess(view(x), prof).level for x in (1.0, 0.96, 0.91, 0.94, 0.99)]
    # 4% dd < 5% -> normal; 9% >= 8% -> severe; 6% stays severe; 1% < 2.5% -> normal
    assert levels == ["normal", "normal", "severe", "severe", "normal"]


def _estimate(n: int) -> ResearchEstimate:
    cov = np.diag(np.linspace(0.0004, 0.06, n))
    return ResearchEstimate(
        0,
        frozen_array(np.linspace(0.06, 0.12, n)),
        frozen_array(cov),
        frozen_array(np.ones(n, bool), dtype=np.bool_),
        0.1,
    )


@pytest.mark.parametrize("risk", [1, 3, 5])
def test_portfolio_targets_respect_profile(cfg: AppConfig, risk: int) -> None:
    agent = PortfolioAgent(cfg.strategy, ASSETS, ["cash"])
    prof = profile(risk_score=risk, max_asset_risk=min(risk, 3), restricted=frozenset({"GOLD"}))
    acct = AccountView(
        "C1",
        0,
        1e6,
        frozen_array(np.zeros(5)),
        frozen_array(np.ones(5)),
        1e6,
        0.0,
        False,
        1.0,
        MappingProxyType({}),
    )
    t = agent.target(
        _estimate(5), prof, acct, RiskSignal("C1", 0, 0.0, "normal", 1.0), np.ones(5, bool)
    )
    w = np.asarray(t.weights)
    assert (w >= 0).all() and w.sum() <= 1 - prof.liquidity_reserve + 1e-12
    assert (w <= prof.max_asset_weight + 1e-12).all()
    for i, a in enumerate(ASSETS):
        if a.risk_rating > prof.max_asset_risk or a.asset_id in prof.restricted:
            assert w[i] == 0.0


def test_rebalance_nets_orders_and_respects_band(cfg: AppConfig) -> None:
    agent = RebalanceAgent(cfg.strategy, rules(), COSTS, ASSETS)
    prices = frozen_array([100.0, 50.0, 10.0, 20.0, 1.0])
    acct = AccountView(
        "C1",
        5,
        500_000.0,
        frozen_array([0, 0, 50_000, 0, 0]),
        prices,
        1_000_000.0,
        0.0,
        False,
        1.0,
        MappingProxyType({}),
    )
    from src.agents.messages import TargetAllocation

    on_target = TargetAllocation("C1", 5, frozen_array([0, 0, 0.5, 0, 0]), "x", "normal")
    assert not agent.needs_rebalance(
        acct, on_target, profile(max_asset_weight=0.6), np.ones(5, bool)
    )
    move = TargetAllocation("C1", 5, frozen_array([0, 0.2, 0.3, 0, 0.4]), "x", "normal")
    prop = agent.propose(acct, move, profile(), np.ones(5, bool))
    assets = [o.asset_id for o in prop.orders]
    assert len(assets) == len(set(assets))  # one netted order per asset
    assert prop.orders[0].side is Side.SELL  # sells first


def test_tilt_to_target_vol_hits_target_or_endpoint() -> None:
    from src.agents.optim import tilt_to_target_vol

    cov = np.diag([0.0004, 0.01, 0.0625])  # vols 2%, 10%, 25%
    w0 = risk_parity(cov)
    base_vol = float(np.sqrt(w0 @ cov @ w0))
    assert np.array_equal(tilt_to_target_vol(w0, cov, base_vol * 0.5), w0)  # already risky enough
    w = tilt_to_target_vol(w0, cov, 0.10)
    assert float(np.sqrt(w @ cov @ w)) == pytest.approx(0.10, rel=1e-9)
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all() and w[2] > w0[2]
    w_max = tilt_to_target_vol(w0, cov, 0.9)  # unreachable -> stops at the endpoint
    sig = np.sqrt(np.diag(cov))
    assert np.allclose(w_max, sig / sig.sum())
