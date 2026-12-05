"""Account state, derived purely from ledger events via `apply_event`."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from src.ledger.events import CashFlowEvent, Event, FillEvent


@dataclass
class AccountState:
    account_id: str
    n_assets: int
    cash: float = 0.0
    holdings: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    pending_withdrawal: float = 0.0
    redeem_all: bool = False
    last_sell_day: dict[str, int] = field(default_factory=dict)
    last_buy_day: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.holdings.shape != (self.n_assets,):
            self.holdings = np.zeros(self.n_assets, dtype=np.float64)

    def nav(self, prices: npt.NDArray[np.float64] | tuple[float, ...]) -> float:
        return float(self.cash + float(np.dot(self.holdings, np.asarray(prices, dtype=np.float64))))

    def same_as(self, other: AccountState) -> bool:
        """Exact (bit-for-bit) equality, used by the replay test."""
        return (
            self.account_id == other.account_id
            and self.cash == other.cash
            and bool(np.array_equal(self.holdings, other.holdings))
            and self.pending_withdrawal == other.pending_withdrawal
            and self.redeem_all == other.redeem_all
            and self.last_sell_day == other.last_sell_day
            and self.last_buy_day == other.last_buy_day
        )


def apply_event(state: AccountState, ev: Event, asset_index: dict[str, int]) -> None:
    """The single place where account state changes. Used live and during replay."""
    if isinstance(ev, CashFlowEvent):
        if ev.kind == "contribution":
            state.cash += ev.amount
        elif ev.kind == "withdrawal_requested":
            state.pending_withdrawal += ev.amount
        elif ev.kind == "redemption_requested":
            state.redeem_all = True
        elif ev.kind == "withdrawal_paid":
            state.cash -= ev.amount
            state.pending_withdrawal = max(0.0, state.pending_withdrawal - ev.amount)
    elif isinstance(ev, FillEvent):
        i = asset_index[ev.asset_id]
        if ev.side == "BUY":
            state.holdings[i] += ev.quantity
            state.last_buy_day[ev.asset_id] = ev.day
        else:
            state.holdings[i] -= ev.quantity
            state.last_sell_day[ev.asset_id] = ev.day
        state.cash += ev.cash_delta
    # Proposal and gate events are audit-only and never change state.
