"""Synthetic market generator.

Model (daily, log returns):
  r_t = drift(regime) + sigma(regime) * (C(regime) z_t) + jump_t * beta
  * correlation from factor loadings: corr = L L^T + diag(1 - |L_i|^2)
  * 2-state Markov regime (calm/stress): stress raises vol of risky assets, spikes their
    correlations (blend toward 1) and shifts their drift down
  * Poisson-style market jumps hit assets in proportion to their equity loading
  * scenario overlays: forced stress window with a crash day, and one suspension
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from src.config import AssetSpec, MarketConfig, ScenarioConfig, SimulationConfig
from src.domain import AssetMeta, DataError
from src.market.data import FloatArray, MarketData


def correlation_from_loadings(specs: list[AssetSpec]) -> FloatArray:
    factors = sorted({f for s in specs for f in s.loadings})
    load = np.array([[s.loadings.get(f, 0.0) for f in factors] for s in specs], dtype=np.float64)
    if load.size == 0:
        load = np.zeros((len(specs), 1))
    norms = (load**2).sum(axis=1)
    if (norms >= 1.0).any():
        bad = specs[int(np.argmax(norms))].asset_id
        raise DataError(f"factor loadings of {bad} have squared norm >= 1")
    corr = load @ load.T
    np.fill_diagonal(corr, 1.0)
    return corr


def stress_correlation(corr: FloatArray, risky: np.ndarray, blend: float) -> FloatArray:
    """Blend the risky block toward perfect correlation. Convex mix of PSD matrices -> PSD."""
    target = np.eye(len(corr))
    target[np.ix_(risky, risky)] = 1.0
    out = (1.0 - blend) * corr + blend * target
    keep = ~(risky[:, None] & risky[None, :])
    out[keep] = corr[keep]
    np.fill_diagonal(out, 1.0)
    return out


def business_dates(n: int, start: dt.date = dt.date(2023, 1, 2)) -> tuple[str, ...]:
    out: list[str] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += dt.timedelta(days=1)
    return tuple(out)


def generate_market(
    mcfg: MarketConfig,
    sim: SimulationConfig,
    scen: ScenarioConfig,
    rng: np.random.Generator,
    days: int | None = None,
) -> MarketData:
    specs = mcfg.asset_specs()
    n = len(specs)
    if n == 0:
        raise DataError("market.assets is empty")
    days = sim.days if days is None else days
    warm = sim.warmup_days
    total = warm + days
    ppy = sim.trading_days_per_year

    mu = np.array([s.mu for s in specs])
    sigma = np.array([s.sigma for s in specs])
    risky = np.array([s.asset_class in mcfg.risky_classes for s in specs])
    beta = np.array([max(0.0, s.loadings.get("equity", 0.0)) for s in specs])

    corr_calm = correlation_from_loadings(specs)
    corr_stress = stress_correlation(corr_calm, risky, mcfg.regime.stress_corr_blend)
    chol = (np.linalg.cholesky(corr_calm), np.linalg.cholesky(corr_stress))

    # --- regime path -------------------------------------------------------------------
    regime = np.zeros(total, dtype=np.int8)
    u = rng.random(total)
    for t in range(1, total):
        prev = regime[t - 1]
        if prev == 0:
            regime[t] = 1 if u[t] < mcfg.regime.p_calm_to_stress else 0
        else:
            regime[t] = 0 if u[t] < mcfg.regime.p_stress_to_calm else 1
    force_start = -1
    if scen.force_stress_from_frac is not None and scen.force_stress_days > 0:
        force_start = warm + int(scen.force_stress_from_frac * days)
        regime[force_start : force_start + scen.force_stress_days] = 1

    # --- diffusion ---------------------------------------------------------------------
    z = rng.standard_normal((total, n))
    shocks = np.where(regime[:, None] == 1, z @ chol[1].T, z @ chol[0].T)
    vol_mult = np.where((regime[:, None] == 1) & risky[None, :], mcfg.regime.stress_vol_mult, 1.0)
    daily_sigma = sigma[None, :] * vol_mult / np.sqrt(ppy)
    drift = np.tile((mu - 0.5 * sigma**2) / ppy, (total, 1))
    drift += np.where(
        (regime[:, None] == 1) & risky[None, :], mcfg.regime.stress_drift_annual / ppy, 0.0
    )
    rets = drift + daily_sigma * shocks

    # --- jumps -------------------------------------------------------------------------
    jump_days = rng.random(total) < mcfg.jumps.daily_prob
    jump_size = rng.normal(mcfg.jumps.mean, mcfg.jumps.std, total)
    rets += np.where(jump_days, jump_size, 0.0)[:, None] * beta[None, :]
    if force_start >= 0 and scen.crash_return != 0.0:
        rets[force_start] += np.log1p(scen.crash_return) * beta
    rets[0] = 0.0

    # --- suspension --------------------------------------------------------------------
    tradable = np.ones((total, n), dtype=bool)
    if scen.suspension is not None:
        sp = scen.suspension
        candidates = [
            i
            for i, s in enumerate(specs)
            if s.risk_rating >= sp.min_risk_rating and s.asset_class not in mcfg.cash_classes
        ]
        if candidates:
            k = int(rng.choice(candidates))
            s0 = warm + int(sp.start_frac * days)
            s1 = min(s0 + sp.length, total - 1)
            if s0 < s1:
                hidden = rets[s0:s1, k].sum()
                rets[s0:s1, k] = 0.0
                rets[s1, k] += hidden + np.log1p(sp.resume_gap)
                tradable[s0:s1, k] = False

    start = np.array([s.start_price for s in specs])
    prices = start[None, :] * np.exp(np.cumsum(rets, axis=0))
    assets = tuple(AssetMeta(s.asset_id, s.asset_class, s.risk_rating) for s in specs)
    return MarketData(
        dates=business_dates(total),
        assets=assets,
        prices=prices,
        tradable=tradable,
        regime=regime,
        warmup=warm,
    )
