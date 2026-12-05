"""Immutable ledger events.

State-changing events: CashFlowEvent and FillEvent. Audit-only events: ProposalEvent
and GateDecisionEvent. Every change to an account's cash, holdings or pending
withdrawals is a state-changing event, so replaying them rebuilds the account exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

CashFlowKind = Literal[
    "contribution",  # cash in
    "withdrawal_requested",  # pending liability up
    "redemption_requested",  # close the account: everything becomes pending
    "withdrawal_paid",  # cash out, pending liability down
]
DecisionStatus = Literal["APPROVED", "RESIZED", "REJECTED"]


@dataclass(frozen=True, slots=True)
class CashFlowEvent:
    day: int
    account_id: str
    kind: CashFlowKind
    amount: float
    type: Literal["cashflow"] = "cashflow"


@dataclass(frozen=True, slots=True)
class FillEvent:
    day: int
    account_id: str
    asset_id: str
    side: Literal["BUY", "SELL"]
    quantity: float  # > 0
    mark: float  # day's close (valuation price)
    fill_price: float  # after slippage
    fee: float
    cash_delta: float  # signed change in cash
    source: str
    type: Literal["fill"] = "fill"

    @property
    def cost(self) -> float:
        """NAV lost to slippage + fee, measured at the mark."""
        return self.quantity * abs(self.fill_price - self.mark) + self.fee


@dataclass(frozen=True, slots=True)
class ProposalEvent:
    day: int
    account_id: str
    source: str
    n_orders: int
    type: Literal["proposal"] = "proposal"


@dataclass(frozen=True, slots=True)
class GateDecisionEvent:
    day: int
    account_id: str
    asset_id: str
    side: str
    requested_qty: float
    approved_qty: float
    status: DecisionStatus
    reason: str
    source: str
    type: Literal["gate"] = "gate"


Event = CashFlowEvent | FillEvent | ProposalEvent | GateDecisionEvent
_TYPES: dict[str, type[Any]] = {
    "cashflow": CashFlowEvent,
    "fill": FillEvent,
    "proposal": ProposalEvent,
    "gate": GateDecisionEvent,
}


def event_to_dict(ev: Event) -> dict[str, Any]:
    return asdict(ev)


def event_from_dict(raw: dict[str, Any]) -> Event:
    cls = _TYPES[raw["type"]]
    ev: Event = cls(**raw)
    return ev
