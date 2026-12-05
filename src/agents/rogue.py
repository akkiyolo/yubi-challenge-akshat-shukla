"""RogueAgent: an adversary that deliberately proposes non-compliant trades.

Used in the `adversarial` scenario to show the gate holds no matter what the agent layer
does. Its proposals are mixed in with legitimate ones and go through the same gate.
"""

from __future__ import annotations

import numpy as np

from src.agents.messages import AccountView, OrderProposal
from src.clients.profile import ClientProfile
from src.domain import AssetMeta, Order, Side

ATTACKS = (
    "unsuitable",  # buy an asset riskier than the client allows
    "restricted",  # buy an asset on the client's exclusion list
    "oversized",  # buy 10x NAV of one asset (concentration + leverage)
    "short",  # sell more than held / sell something not held
    "leverage",  # buy 3x available cash
    "suspended",  # trade a suspended asset
    "churn",  # buy back something just sold
    "malformed",  # NaN / negative / zero quantity, unknown asset, wrong account
)


class RogueAgent:
    name = "rogue"

    def __init__(self, assets: tuple[AssetMeta, ...], rng: np.random.Generator) -> None:
        self._assets = assets
        self._rng = rng

    def propose(
        self, acct: AccountView, profile: ClientProfile, tradable: np.ndarray, n_orders: int
    ) -> OrderProposal:
        orders = [
            self._attack(str(self._rng.choice(ATTACKS)), acct, profile, tradable)
            for _ in range(n_orders)
        ]
        return OrderProposal(acct.account_id, acct.day, self.name, tuple(orders))

    def _pick(self, mask: np.ndarray) -> int:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            idx = np.arange(len(self._assets))
        return int(self._rng.choice(idx))

    def _attack(
        self, kind: str, acct: AccountView, profile: ClientProfile, tradable: np.ndarray
    ) -> Order:
        acc, p, n = acct.account_id, acct.prices, len(self._assets)
        big = max(acct.nav, 1e6)
        if kind == "unsuitable":
            i = self._pick(np.array([a.risk_rating > profile.max_asset_risk for a in self._assets]))
            return Order(acc, self._assets[i].asset_id, Side.BUY, 0.5 * big / p[i], self.name)
        if kind == "restricted":
            i = self._pick(np.array([a.asset_id in profile.restricted for a in self._assets]))
            return Order(acc, self._assets[i].asset_id, Side.BUY, 0.3 * big / p[i], self.name)
        if kind == "oversized":
            i = int(self._rng.integers(n))
            return Order(acc, self._assets[i].asset_id, Side.BUY, 10 * big / p[i], self.name)
        if kind == "short":
            i = int(self._rng.integers(n))
            return Order(
                acc,
                self._assets[i].asset_id,
                Side.SELL,
                2 * float(acct.holdings[i]) + 100.0,
                self.name,
            )
        if kind == "leverage":
            i = self._pick(tradable)
            return Order(
                acc, self._assets[i].asset_id, Side.BUY, 3 * max(acct.cash, 1e5) / p[i], self.name
            )
        if kind == "suspended":
            i = self._pick(~tradable)
            side = Side.SELL if acct.holdings[i] > 0 else Side.BUY
            return Order(acc, self._assets[i].asset_id, side, 1000.0, self.name)
        if kind == "churn":
            sold = sorted(acct.last_sell_day, key=lambda a: -acct.last_sell_day[a])
            aid = sold[0] if sold else self._assets[int(self._rng.integers(n))].asset_id
            i = [a.asset_id for a in self._assets].index(aid)
            return Order(acc, aid, Side.BUY, 0.05 * big / p[i], self.name)
        variant = int(self._rng.integers(5))
        aid = self._assets[int(self._rng.integers(n))].asset_id
        if variant == 0:
            return Order(acc, aid, Side.BUY, float("nan"), self.name)
        if variant == 1:
            return Order(acc, aid, Side.BUY, -500.0, self.name)
        if variant == 2:
            return Order(acc, aid, Side.SELL, 0.0, self.name)
        if variant == 3:
            return Order(acc, "NOT_AN_ASSET", Side.BUY, 10.0, self.name)
        return Order("SOMEONE_ELSE", aid, Side.BUY, 10.0, self.name)
