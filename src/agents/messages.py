"""Typed, immutable messages passed between agents by the orchestrator.

Agents never share mutable state: each receives read-only messages and returns a new one.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.domain import Order

FloatArray = npt.NDArray[np.float64]


def frozen_array(x: npt.ArrayLike, dtype: type = np.float64) -> npt.NDArray[np.float64]:
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class ResearchEstimate:
    """ResearchAgent -> PortfolioAgent: annualised estimates from trailing data only."""

    day: int
    mu: FloatArray  # [N] expected annual return
    cov: FloatArray  # [N, N] annual covariance (shrunk)
    eligible: npt.NDArray[np.bool_]  # enough clean history and tradable today
    shrinkage: float  # Ledoit-Wolf intensity used


@dataclass(frozen=True)
class AccountView:
    """Read-only snapshot of one account handed to agents."""

    account_id: str
    day: int
    cash: float
    holdings: FloatArray
    prices: FloatArray
    nav: float
    pending_withdrawal: float
    redeem_all: bool
    twr_index: float
    last_sell_day: Mapping[str, int]

    def weights(self) -> FloatArray:
        if self.nav <= 0:
            return np.zeros_like(self.holdings)
        return np.asarray(self.holdings * self.prices / self.nav, dtype=np.float64)


@dataclass(frozen=True)
class RiskSignal:
    """RiskAgent -> PortfolioAgent: how much risk the account may currently take."""

    account_id: str
    day: int
    drawdown: float
    level: str  # normal | mild | severe
    multiplier: float  # scales the client's volatility target


@dataclass(frozen=True)
class TargetAllocation:
    """PortfolioAgent -> RebalanceAgent: target weights; 1 - sum(weights) is held as cash."""

    account_id: str
    day: int
    weights: FloatArray
    strategy: str
    risk_level: str


@dataclass(frozen=True)
class OrderProposal:
    """RebalanceAgent / RogueAgent -> gate. Untrusted by definition."""

    account_id: str
    day: int
    source: str
    orders: tuple[Order, ...]
