"""Orchestrator: runs the agents in a fixed order each simulated day.

    ResearchAgent (once, shared) -> for each account: RiskAgent -> PortfolioAgent
    -> RebalanceAgent [-> RogueAgent in the adversarial scenario]

Agents exchange immutable typed messages; the orchestrator only routes them. Its output
is a list of untrusted OrderProposals for the gate to evaluate the next trading day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.agents.messages import AccountView, OrderProposal, TargetAllocation
from src.agents.portfolio import PortfolioAgent
from src.agents.rebalance import RebalanceAgent
from src.agents.research import ResearchAgent
from src.agents.risk import RiskAgent
from src.agents.rogue import RogueAgent
from src.clients.profile import ClientProfile
from src.config import AppConfig
from src.domain import AssetMeta
from src.market.costs import CostModel
from src.market.view import MarketView


@dataclass
class _TargetMeta:
    day: int
    profile: ClientProfile
    level: str
    tradable: bytes
    redeem_all: bool


class Orchestrator:
    def __init__(
        self,
        cfg: AppConfig,
        assets: tuple[AssetMeta, ...],
        costs: CostModel,
        rogue: RogueAgent | None = None,
        rogue_orders_per_day: int = 0,
        rogue_rng: np.random.Generator | None = None,
    ) -> None:
        s = cfg.strategy
        self.research = ResearchAgent(s, cfg.simulation.trading_days_per_year)
        self.risk = RiskAgent(s.derisk, s.research_window)
        self.portfolio = PortfolioAgent(s, assets, cfg.market.cash_classes)
        self.rebalance = RebalanceAgent(s, cfg.rules, costs, assets)
        self.rogue = rogue
        self._rogue_n = rogue_orders_per_day
        self._rogue_rng = rogue_rng
        self._reopt = s.reoptimize_every
        self._targets: dict[str, TargetAllocation] = {}
        self._meta: dict[str, _TargetMeta] = {}
        self.first_targets: dict[str, TargetAllocation] = {}
        self.target_recomputations = 0
        self.decisions = 0

    def decide(
        self, view: MarketView, accounts: list[tuple[AccountView, ClientProfile]]
    ) -> list[OrderProposal]:
        est = self.research.estimate(view)
        tradable = view.tradable_now()
        tkey = tradable.tobytes()
        out: list[OrderProposal] = []
        for acct, prof in accounts:
            active = acct.nav > 0 or acct.pending_withdrawal > 0
            if not active:
                continue
            self.decisions += 1
            sig = self.risk.assess(acct, prof)
            meta = self._meta.get(acct.account_id)
            structural = (
                meta is None
                or meta.profile != prof
                or meta.level != sig.level
                or meta.tradable != tkey
                or meta.redeem_all != acct.redeem_all
            )
            scheduled = meta is not None and view.day - meta.day >= self._reopt
            if structural or scheduled:
                target = self.portfolio.target(est, prof, acct, sig, tradable)
                self._targets[acct.account_id] = target
                self._meta[acct.account_id] = _TargetMeta(
                    view.day, prof, sig.level, tkey, acct.redeem_all
                )
                self.first_targets.setdefault(acct.account_id, target)
                self.target_recomputations += 1
            target = self._targets[acct.account_id]
            if structural or self.rebalance.needs_rebalance(acct, target, prof, tradable):
                prop = self.rebalance.propose(acct, target, prof, tradable)
                if prop.orders:
                    out.append(prop)
        if (
            self.rogue is not None
            and self._rogue_n > 0
            and self._rogue_rng is not None
            and accounts
        ):
            for _ in range(self._rogue_n):
                acct, prof = accounts[int(self._rogue_rng.integers(len(accounts)))]
                out.append(self.rogue.propose(acct, prof, tradable, 1))
        return out
