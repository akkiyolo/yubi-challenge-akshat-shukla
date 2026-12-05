"""PortfolioAgent: per-client target weights.

1. Universe: assets that are tradable, have clean history, are not restricted, are
   suitable (rating <= client allowance) and whose class the client may hold.
2. Risky sleeve: risk parity for conservative clients (no return forecasts needed),
   long-only mean-variance for the rest (risk aversion set by risk score).
3. Volatility targeting to the client's target (by risk score x RiskAgent multiplier):
   * sleeve vol above target -> scale it down, the remainder goes to the cash-like asset
   * sleeve vol below target -> tilt it toward riskier assets along the straight line to
     w_i ~ sigma_i (the mirror image of inverse-vol), stopping where vol hits the target.
     Without this, risk parity is bond-heavy and every client looks conservative.
4. Caps: every asset/class cap x cap_buffer is enforced by water-filling, leaving room
   for price drift before a hard cap is touched.

The agent treats constraints as soft objectives. It is still untrusted: the gate re-checks
everything.
"""

from __future__ import annotations

import numpy as np

from src.agents.messages import (
    AccountView,
    FloatArray,
    ResearchEstimate,
    RiskSignal,
    TargetAllocation,
    frozen_array,
)
from src.agents.optim import apply_caps, mean_variance, risk_parity, tilt_to_target_vol
from src.clients.profile import ClientProfile
from src.config import StrategyConfig
from src.domain import AssetMeta


class PortfolioAgent:
    name = "portfolio"

    def __init__(
        self, cfg: StrategyConfig, assets: tuple[AssetMeta, ...], cash_classes: list[str]
    ) -> None:
        self._cfg = cfg
        self._assets = assets
        self._classes = [a.asset_class for a in assets]
        self._is_cash = np.array([a.asset_class in cash_classes for a in assets])
        self._cache: dict[tuple[object, ...], FloatArray] = {}
        self._cache_day = -1

    def cash_target(self, profile: ClientProfile) -> float:
        """Cash kept on hand: the reserve inflated by the cap buffer, plus a cost margin."""
        return min(1.0, profile.liquidity_reserve / self._cfg.cap_buffer + 0.005)

    def target(
        self,
        est: ResearchEstimate,
        profile: ClientProfile,
        acct: AccountView,
        signal: RiskSignal,
        tradable: np.ndarray,
    ) -> TargetAllocation:
        cfg = self._cfg
        n = len(self._assets)
        w_now = acct.weights()
        frozen = ~tradable & (acct.holdings > 0)
        weights = np.zeros(n)
        weights[frozen] = w_now[frozen]
        strategy = "liquidate" if acct.redeem_all else ""
        if not acct.redeem_all:
            allowed = np.array(
                [
                    est.eligible[i]
                    and tradable[i]
                    and a.asset_id not in profile.restricted
                    and a.risk_rating <= profile.max_asset_risk
                    and profile.class_cap(a.asset_class) > 0
                    and profile.max_asset_weight > 0
                    for i, a in enumerate(self._assets)
                ]
            )
            risky = np.flatnonzero(allowed & ~self._is_cash)
            safe = np.flatnonzero(allowed & self._is_cash)
            budget = max(0.0, 1.0 - self.cash_target(profile) - float(weights[frozen].sum()))
            asset_caps = np.full(n, profile.max_asset_weight * cfg.cap_buffer)
            class_caps = {c: profile.class_cap(c) * cfg.cap_buffer for c in set(self._classes)}
            raw = np.zeros(n)
            k = 0.0
            if len(risky):
                w_r, strategy = self._risky_sleeve(est, profile, risky, asset_caps, budget)
                sub = est.cov[np.ix_(risky, risky)]
                tgt = cfg.target_vol_by_risk[profile.risk_score - 1] * signal.multiplier
                w_r = tilt_to_target_vol(w_r, sub, tgt)
                vol = float(np.sqrt(max(w_r @ sub @ w_r, 1e-16)))
                k = min(1.0, tgt / vol)
                raw[risky] = k * w_r
            if len(safe):
                raw[safe] = (1.0 - k) / len(safe)
                strategy = strategy or "cash_fund"
            caps_free = asset_caps.copy()
            caps_free[frozen] = 0.0
            room = _minus_frozen(class_caps, self._classes, weights)
            capped = apply_caps(raw * budget, caps_free, self._classes, room)
            spill = budget * float(raw.sum()) - float(capped.sum())
            if len(safe) and spill > 1e-12:
                # weight trimmed by caps goes to the cash-like asset (within its own caps)
                # rather than sitting idle as uninvested cash
                capped[safe] += spill / len(safe)
                capped = apply_caps(capped, caps_free, self._classes, room)
            weights = weights + capped
        return TargetAllocation(
            acct.account_id, acct.day, frozen_array(weights), strategy or "cash", signal.level
        )

    def _risky_sleeve(
        self,
        est: ResearchEstimate,
        profile: ClientProfile,
        idx: np.ndarray,
        asset_caps: FloatArray,
        budget: float,
    ) -> tuple[FloatArray, str]:
        cfg = self._cfg
        if est.day != self._cache_day:
            self._cache.clear()
            self._cache_day = est.day
        use_rp = profile.risk_score <= cfg.risk_parity_max_score or cfg.mvo_blend <= 0.0
        lam = cfg.risk_aversion_by_risk[profile.risk_score - 1]
        # Sleeve weight w becomes k * budget * w <= budget * w in the final portfolio, so
        # bounding w by cap / budget keeps MVO inside the asset caps (k <= 1).
        # Rounded down to 1% so clients with similar budgets share one cached solve.
        upper = np.floor(np.minimum(1.0, asset_caps[idx] / max(budget, 1e-12)) * 100.0) / 100.0
        key = (tuple(idx.tolist()), use_rp, lam, tuple(upper.tolist()) if not use_rp else ())
        if key not in self._cache:
            sub = est.cov[np.ix_(idx, idx)]
            w = risk_parity(sub)
            if not use_rp:
                # MVO is blended with risk parity: pure MVO on noisy forecasts produces
                # corner solutions that swing every re-optimisation (see DECISIONS.md)
                a = cfg.mvo_blend
                w = a * mean_variance(est.mu[idx], sub, lam, upper) + (1.0 - a) * w
            self._cache[key] = w
        return self._cache[key], ("risk_parity" if use_rp else "mean_variance")


def _minus_frozen(
    class_caps: dict[str, float], classes: list[str], frozen_w: FloatArray
) -> dict[str, float]:
    """Class room left after weight that is stuck in suspended assets."""
    out = dict(class_caps)
    for c, w in zip(classes, frozen_w, strict=True):
        out[c] = max(0.0, out[c] - float(w))
    return out
