"""Transaction cost + slippage model.

Shared by the compliance gate (to evaluate an order at its exact fill cost) and the
executor (to fill it), so the gate's arithmetic and the realised fill can never diverge.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.domain import Side


@dataclass(frozen=True, slots=True)
class CostModel:
    fee_rate: float  # fraction of notional
    slippage_rate: float  # fill moves this fraction against us

    @classmethod
    def from_bps(cls, fee_bps: float, slippage_bps: float) -> CostModel:
        return cls(fee_bps / 1e4, slippage_bps / 1e4)

    def fill_price(self, side: Side, mark: float) -> float:
        if side is Side.BUY:
            return mark * (1.0 + self.slippage_rate)
        return mark * (1.0 - self.slippage_rate)

    def cash_per_unit(self, side: Side, mark: float) -> float:
        """Cash paid (BUY) or received (SELL) per unit, fees included. Always positive."""
        px = self.fill_price(side, mark)
        if side is Side.BUY:
            return px * (1.0 + self.fee_rate)
        return px * (1.0 - self.fee_rate)

    def cost_per_unit(self, side: Side, mark: float) -> float:
        """NAV lost per unit traded (slippage + fee), measured at the mark price."""
        if side is Side.BUY:
            return self.cash_per_unit(side, mark) - mark
        return mark - self.cash_per_unit(side, mark)

    def max_cost_fraction(self) -> float:
        """Upper bound on NAV lost per unit of cash spent on buys: 1 - 1/((1+s)(1+f))."""
        return 1.0 - 1.0 / ((1.0 + self.slippage_rate) * (1.0 + self.fee_rate))
