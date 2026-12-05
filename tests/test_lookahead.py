"""No look-ahead: decisions at day t are unaffected by anything after t.

Strongest form: change every price after day K and re-run the WHOLE simulation. Every
account's NAV, every order and every gate decision up to day K must be identical.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from src.agents.research import ResearchAgent
from src.config import AppConfig
from src.market.data import MarketData
from src.market.synthetic import generate_market
from src.market.view import MarketView
from src.simulation.engine import Simulation
from src.simulation.runner import RunSpec, build_clients, seeds
from tests.conftest import small_cfg


def _perturb_after(m: MarketData, day: int, rng: np.random.Generator) -> MarketData:
    p = m.prices.copy()
    cut = m.row(day) + 1
    p[cut:] *= np.exp(rng.normal(0, 0.3, size=p[cut:].shape))  # wildly different future
    return dataclasses.replace(m, prices=p, tradable=m.tradable.copy(), regime=m.regime.copy())


def test_research_estimate_ignores_future(cfg: AppConfig) -> None:
    m = generate_market(
        cfg.market, cfg.simulation, cfg.scenario("base"), np.random.default_rng(0), days=100
    )
    m2 = _perturb_after(m, 40, np.random.default_rng(1))
    agent = ResearchAgent(cfg.strategy, 252)
    a, b = agent.estimate(MarketView(m, 40)), agent.estimate(MarketView(m2, 40))
    assert np.array_equal(a.mu, b.mu) and np.array_equal(a.cov, b.cov)
    c = agent.estimate(MarketView(m2, 41))
    assert not np.array_equal(a.cov, c.cov)  # sanity: the perturbation is visible after K


def test_full_simulation_prefix_identical_when_future_changes(cfg: AppConfig) -> None:
    small = small_cfg(cfg, days=90)
    rngs = seeds(11)
    m = generate_market(
        small.market, small.simulation, small.scenario("adversarial"), rngs["market"]
    )
    spec = RunSpec(seed=11, scenario="adversarial", accounts=8)
    clients = build_clients(small, spec, m, rngs["clients"])
    K = 50
    m2 = _perturb_after(m, K, np.random.default_rng(5))

    def go(md: MarketData):  # type: ignore[no-untyped-def]
        sc = small.scenario("adversarial")
        return Simulation(
            small, md, clients, "adversarial", sc, 11, np.random.default_rng(99)
        ).run()

    r1, r2 = go(m), go(m2)
    assert np.array_equal(r1.nav[: K + 1], r2.nav[: K + 1])
    ev1 = [e for e in r1.ledger if e.day <= K]
    ev2 = [e for e in r2.ledger if e.day <= K]
    assert repr(ev1) == repr(ev2)  # repr: NaN quantities from the rogue never compare equal
    assert not np.array_equal(r1.nav[K + 1 :], r2.nav[K + 1 :])
