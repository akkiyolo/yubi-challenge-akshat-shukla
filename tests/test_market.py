"""Market generator, loader validation and MarketView look-ahead protection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.config import AppConfig
from src.domain import DataError
from src.market.data import MarketData
from src.market.loader import load_prices, write_prices
from src.market.synthetic import correlation_from_loadings, generate_market, stress_correlation
from src.market.view import MarketSnapshot, MarketView


def market(cfg: AppConfig, scenario: str = "base", seed: int = 1, days: int = 200) -> MarketData:
    return generate_market(
        cfg.market, cfg.simulation, cfg.scenario(scenario), np.random.default_rng(seed), days=days
    )


def test_generator_shapes_and_validity(cfg: AppConfig) -> None:
    m = market(cfg)
    assert m.prices.shape == (cfg.simulation.warmup_days + 200, len(cfg.market.assets))
    assert np.isfinite(m.prices).all() and (m.prices > 0).all()
    assert m.sim_days == 200


def test_generator_deterministic_per_seed(cfg: AppConfig) -> None:
    a, b, c = market(cfg, seed=3), market(cfg, seed=3), market(cfg, seed=4)
    assert np.array_equal(a.prices, b.prices)
    assert not np.array_equal(a.prices, c.prices)


def test_correlations_are_valid(cfg: AppConfig) -> None:
    specs = cfg.market.asset_specs()
    calm = correlation_from_loadings(specs)
    risky = np.array([s.asset_class in cfg.market.risky_classes for s in specs])
    stress = stress_correlation(calm, risky, 0.6)
    for c in (calm, stress):
        assert np.allclose(np.diag(c), 1.0) and np.allclose(c, c.T)
        assert np.linalg.eigvalsh(c).min() > -1e-12
    i, j = np.flatnonzero(risky)[:2]
    assert stress[i, j] > calm[i, j]  # correlation spike


def test_stress_scenario_has_crash_regime_and_suspension(cfg: AppConfig) -> None:
    m = market(cfg, "stress", days=300)
    sim_regime = m.regime[m.warmup :]
    assert sim_regime.sum() >= cfg.scenario("stress").force_stress_days
    suspended = ~m.tradable
    assert suspended.any()
    k = int(np.flatnonzero(suspended.any(axis=0))[0])
    rows = np.flatnonzero(suspended[:, k])
    assert np.all(m.prices[rows, k] == m.prices[rows[0] - 1, k])  # price frozen while halted


def test_market_data_rejects_nan(cfg: AppConfig) -> None:
    m = market(cfg)
    bad = m.prices.copy()
    bad[300, 2] = np.nan
    with pytest.raises(DataError, match="invalid price"):
        MarketData(m.dates, m.assets, bad, m.tradable.copy(), m.regime.copy(), m.warmup)


def test_csv_roundtrip(cfg: AppConfig, tmp_path: Path) -> None:
    m = market(cfg, "stress", days=60)
    write_prices(m, tmp_path / "p.csv", tmp_path / "a.csv")
    back = load_prices(tmp_path / "p.csv", tmp_path / "a.csv", warmup=m.warmup)
    assert np.array_equal(back.prices, m.prices)
    assert np.array_equal(back.tradable, m.tradable)
    assert back.assets == m.assets


def _write(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "rows,match",
    [
        (["date,asset_id,price", "2024-01-01,A,10", "2024-01-01,B,nan"], "finite"),
        (["date,asset_id,price", "2024-01-01,A,10", "2024-01-01,B,"], "not a number"),
        (["date,asset_id,price", "2024-01-01,A,10", "2024-01-01,B,-3"], "finite and > 0"),
        (
            ["date,asset_id,price", "2024-01-01,A,10", "2024-01-02,A,11", "2024-01-01,B,5"],
            "missing price for B on 2024-01-02",
        ),
        (["date,asset_id,price", "2024-01-01,A,10", "2024-01-01,A,10"], "duplicate"),
        (["date,asset,price", "2024-01-01,A,10"], "header"),
        (["date,asset_id,price,tradable", "2024-01-01,A,10,2"], "tradable"),
    ],
)
def test_loader_fails_loudly(tmp_path: Path, rows: list[str], match: str) -> None:
    with pytest.raises(DataError, match=match):
        load_prices(_write(tmp_path / "p.csv", rows), None, warmup=0)


def test_loader_unknown_assets_fail_safe(tmp_path: Path) -> None:
    rows = ["date,asset_id,price"] + [f"2024-01-0{d},X,{10 + d}" for d in range(1, 5)]
    m = load_prices(_write(tmp_path / "p.csv", rows), None, warmup=1)
    assert m.assets[0].risk_rating == 5 and m.assets[0].asset_class == "unclassified"


def test_marketview_contains_no_future_rows(cfg: AppConfig) -> None:
    m = market(cfg)
    v = MarketView(m, 10)
    assert v.prices().shape[0] == m.warmup + 11
    assert np.array_equal(v.last_prices(), m.prices[m.warmup + 10])
    # the view owns a copy: no route back to the full array through numpy's .base
    assert v.prices().base is None or v.prices().base.shape[0] == m.warmup + 11
    assert not np.shares_memory(v.prices(), m.prices)
    with pytest.raises(ValueError):
        v.prices()[0, 0] = 1.0  # read-only


def test_marketview_rejects_out_of_range_day(cfg: AppConfig) -> None:
    m = market(cfg)
    with pytest.raises(IndexError):
        MarketView(m, m.sim_days)
    with pytest.raises(IndexError):
        MarketSnapshot.from_data(m, -1)
