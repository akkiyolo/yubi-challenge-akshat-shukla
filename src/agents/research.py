"""ResearchAgent: expected returns and covariance from trailing data only."""

from __future__ import annotations

import numpy as np

from src.agents.messages import ResearchEstimate, frozen_array
from src.agents.optim import ledoit_wolf_corr
from src.config import StrategyConfig
from src.market.view import MarketView


class ResearchAgent:
    name = "research"

    def __init__(self, cfg: StrategyConfig, periods_per_year: int) -> None:
        self._cfg = cfg
        self._ppy = periods_per_year

    def estimate(self, view: MarketView) -> ResearchEstimate:
        cfg = self._cfg
        rets = view.log_returns(cfg.research_window)
        # Days where an asset was suspended carry a zero "return" that is not a real
        # observation: count clean observations per asset to decide eligibility.
        trad = view.tradable_history()[-(rets.shape[0] + 1) :]
        clean = trad[1:] & trad[:-1]
        n_obs = clean.sum(axis=0)
        eligible = (n_obs >= cfg.min_history) & view.tradable_now()

        n = rets.shape[1]
        if rets.shape[0] < 2:
            return ResearchEstimate(
                view.day,
                frozen_array(np.zeros(n)),
                frozen_array(np.eye(n) * 0.04),
                frozen_array(np.zeros(n, dtype=bool), dtype=np.bool_),
                1.0,
            )
        std, corr, delta = ledoit_wolf_corr(rets)
        cov = np.outer(std, std) * corr * self._ppy
        mean = rets.mean(axis=0) * self._ppy + 0.5 * np.diag(cov)
        xs = float(mean[eligible].mean()) if eligible.any() else float(mean.mean())
        mu = cfg.mu_shrinkage * mean + (1.0 - cfg.mu_shrinkage) * xs
        return ResearchEstimate(
            day=view.day,
            mu=frozen_array(mu),
            cov=frozen_array(cov),
            eligible=frozen_array(eligible, dtype=np.bool_),
            shrinkage=float(delta),
        )
