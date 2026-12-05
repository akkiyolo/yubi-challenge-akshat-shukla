"""Executor: fills gate-approved orders at simulated prices and records them in the ledger.

`execute` accepts nothing but a genuine, untampered, unspent ApprovedOrderBatch for the
current day. That makes the gate the single path to a trade.
"""

from __future__ import annotations

from src.compliance.gate import ApprovedOrderBatch
from src.domain import Side
from src.ledger.events import FillEvent
from src.ledger.ledger import Ledger
from src.market.costs import CostModel
from src.market.view import MarketSnapshot


class ExecutionError(RuntimeError):
    pass


class Executor:
    def __init__(self, ledger: Ledger, costs: CostModel) -> None:
        self._ledger = ledger
        self._costs = costs
        self._spent: set[tuple[str, int, int]] = set()

    def execute(self, batch: ApprovedOrderBatch, snapshot: MarketSnapshot) -> list[FillEvent]:
        if type(batch) is not ApprovedOrderBatch:
            raise PermissionError(
                f"executor only accepts ApprovedOrderBatch, got {type(batch).__name__}"
            )
        if not batch.is_authentic():
            raise PermissionError("ApprovedOrderBatch seal is invalid (forged or tampered)")
        if batch.day != snapshot.day:
            raise PermissionError(
                f"stale batch for day {batch.day}, market is on day {snapshot.day}"
            )
        key = (batch.account_id, batch.day, id(batch))
        if key in self._spent:
            raise PermissionError("ApprovedOrderBatch has already been executed")
        self._spent.add(key)

        fills: list[FillEvent] = []
        for o in batch:
            if o.account_id != batch.account_id:
                raise PermissionError("order account does not match batch account")
            i = snapshot.index[o.asset_id]
            if not snapshot.tradable[i]:
                raise ExecutionError(f"{o.asset_id} is suspended on day {snapshot.day}")
            mark = snapshot.prices[i]
            px = self._costs.fill_price(o.side, mark)
            unit_cash = self._costs.cash_per_unit(o.side, mark)
            cash_delta = -o.quantity * unit_cash if o.side is Side.BUY else o.quantity * unit_cash
            ev = FillEvent(
                day=snapshot.day,
                account_id=o.account_id,
                asset_id=o.asset_id,
                side="BUY" if o.side is Side.BUY else "SELL",
                quantity=o.quantity,
                mark=mark,
                fill_price=px,
                fee=o.quantity * px * self._costs.fee_rate,
                cash_delta=cash_delta,
                source=o.source,
            )
            self._ledger.append(ev)
            fills.append(ev)
        return fills
