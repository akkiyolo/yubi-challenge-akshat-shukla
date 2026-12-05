"""RebalanceAgent: turns a target allocation into a small set of orders.

* drift-band trigger: trade only when some weight is more than `drift_band` from its
  target, or when something must happen (new target, pending withdrawal, an asset that
  is no longer allowed or is over its cap)
* orders are netted per asset (one order per asset, never a buy and a sell together)
* min trade size, and buys are scaled to respect the daily turnover limit
* courtesy pre-checks (anti-churn, suspended) to avoid pointless proposals; the gate
  re-checks everything anyway
"""

from __future__ import annotations

import numpy as np

from src.agents.messages import AccountView, OrderProposal, TargetAllocation
from src.clients.profile import ClientProfile
from src.config import Rules, StrategyConfig
from src.domain import AssetMeta, Order, Side
from src.market.costs import CostModel


class RebalanceAgent:
    name = "rebalance"

    def __init__(
        self,
        strategy: StrategyConfig,
        rules: Rules,
        costs: CostModel,
        assets: tuple[AssetMeta, ...],
    ) -> None:
        self._s = strategy
        self._rules = rules
        self._costs = costs
        self._assets = assets

    def needs_rebalance(
        self,
        acct: AccountView,
        target: TargetAllocation,
        profile: ClientProfile,
        tradable: np.ndarray,
    ) -> bool:
        if acct.nav <= 0:
            return False
        if acct.redeem_all or acct.pending_withdrawal > 0:
            return True
        w = acct.weights()
        drift = np.abs(w - target.weights)[tradable]
        if drift.size and float(drift.max()) > self._s.drift_band:
            return True
        for i, a in enumerate(self._assets):
            if acct.holdings[i] <= 0 or not tradable[i]:
                continue
            if a.asset_id in profile.restricted or a.risk_rating > profile.max_asset_risk:
                return True  # holding something no longer allowed: sell it
            if w[i] > profile.max_asset_weight:
                return True  # passive drift over a cap: cure it
        classes: dict[str, float] = {}
        for i, a in enumerate(self._assets):
            classes[a.asset_class] = classes.get(a.asset_class, 0.0) + float(w[i])
        return any(v > profile.class_cap(c) + 1e-12 for c, v in classes.items())

    def propose(
        self,
        acct: AccountView,
        target: TargetAllocation,
        profile: ClientProfile,
        tradable: np.ndarray,
    ) -> OrderProposal:
        min_val = self._rules.min_trade_value
        p = acct.prices
        nav_eff = 0.0 if acct.redeem_all else max(0.0, acct.nav - acct.pending_withdrawal)
        current = acct.holdings * p
        desired = target.weights * nav_eff
        sells: list[Order] = []
        buys: list[tuple[int, float]] = []
        for i, a in enumerate(self._assets):
            if not tradable[i]:
                continue
            delta = desired[i] - current[i]
            if delta < 0 and acct.holdings[i] > 0:
                close_out = desired[i] <= 0 or -delta >= current[i] - min_val
                qty = float(acct.holdings[i]) if close_out else -delta / p[i]
                if close_out or -delta >= min_val:
                    sells.append(Order(acct.account_id, a.asset_id, Side.SELL, qty, self.name))
            elif delta >= min_val:
                last = acct.last_sell_day.get(a.asset_id)
                if last is not None and acct.day + 1 - last < self._rules.anti_churn_days:
                    continue  # the gate would reject a buy-back this soon
                buys.append((i, delta))
        # Turnover: buy value is what's left after sells, within the daily limit.
        sold = sum(o.quantity * p[self._assets_index(o.asset_id)] for o in sells)
        room = self._rules.max_daily_turnover * acct.nav * 0.99 - sold
        want = sum(d for _, d in buys)
        scale = 1.0 if want <= 0 else max(0.0, min(1.0, room / want))
        orders = list(sells)
        for i, d in buys:
            val = d * scale
            if val >= min_val:
                unit = self._costs.cash_per_unit(Side.BUY, p[i])
                orders.append(
                    Order(
                        acct.account_id, self._assets[i].asset_id, Side.BUY, val / unit, self.name
                    )
                )
        return OrderProposal(acct.account_id, acct.day, self.name, tuple(orders))

    def _assets_index(self, asset_id: str) -> int:
        for i, a in enumerate(self._assets):
            if a.asset_id == asset_id:
                return i
        raise KeyError(asset_id)
