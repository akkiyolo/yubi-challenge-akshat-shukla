"""Compliance rules. Each is a small pure function, unit-tested on its own.

Two shapes:
  * check_*  -> Reason | None    a hard rule: the order is either fine or rejected
  * bound_*  -> float            the largest quantity that keeps the rule satisfied;
                                 the gate resizes the order down to the tightest bound

Policy asymmetry (deliberate, see docs/DECISIONS.md): SELLS only ever reduce risk, so
they are blocked only if they are malformed, would short, or the asset is suspended.
BUYS must pass every rule.

Bound derivations (BUY of q units of asset i at mark p):
  c = cash paid per unit (slippage + fee), d = c - p = NAV lost per unit
  E = NAV available after earmarking pending withdrawals P:  E = NAV - P
  K = cash available after earmarking:                      K = cash - P
  F = worst-case NAV after the WHOLE batch: E - kappa * max(K, 0), where kappa is the
      largest fraction of spent cash that costs can destroy. Later buys in the batch can
      only spend K, so NAV never falls below F, and caps checked against F stay valid
      whatever is bought after this order (see docs/AI_AUDIT_NOTES.md, entry 1).
  asset cap   : (h_i + q) p          <= cap  * F          ->  q <= (cap*F - h_i p) / p
  class cap   : (V_cls + q p)        <= ccap * F          ->  q <= (ccap*F - V_cls) / p
  reserve     : K - q c              >= r    * (E - q d)  ->  q <= (K - r*E) / (c - r*d)
  no leverage : K - q c              >= 0                 ->  q <= K / c
  turnover    : traded + q * fill    <= T * NAV_ref       ->  q <= (T*NAV_ref - traded) / fill
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from src.clients.profile import ClientProfile
from src.compliance.reasons import Reason
from src.config import Rules
from src.domain import AssetMeta, Order, Side
from src.market.costs import CostModel
from src.market.view import MarketSnapshot


@dataclass(frozen=True, slots=True)
class RuleContext:
    """Everything a rule may look at: the working (post-earlier-orders) state of one account."""

    day: int
    profile: ClientProfile
    rules: Rules
    snapshot: MarketSnapshot
    costs: CostModel
    cash: float
    holdings: tuple[float, ...]
    nav: float  # current NAV at marks (after earlier orders in this batch)
    nav_ref: float  # NAV before the batch: base for the turnover limit
    pending: float  # cash earmarked for withdrawals (== NAV while redeeming)
    redeem_all: bool
    traded_notional: float  # gross notional already traded in this batch
    last_sell_day: Mapping[str, int]
    sold_in_batch: frozenset[str]

    @property
    def nav_floor(self) -> float:
        """Lowest NAV (net of earmarked withdrawals) reachable by the rest of the batch."""
        free_cash = max(0.0, self.cash - self.pending)
        return self.nav - self.pending - self.costs.max_cost_fraction() * free_cash

    def class_value(self, asset_class: str) -> float:
        return sum(
            h * p
            for h, p, a in zip(
                self.holdings, self.snapshot.prices, self.snapshot.assets, strict=True
            )
            if a.asset_class == asset_class
        )


# --------------------------------------------------------------------------- structural


def check_well_formed(order: object, account_id: str, snapshot: MarketSnapshot) -> Reason | None:
    if not isinstance(order, Order):
        return Reason.INVALID_ORDER
    if order.account_id != account_id:
        return Reason.WRONG_ACCOUNT
    if not isinstance(order.side, Side):
        return Reason.INVALID_ORDER
    if not isinstance(order.asset_id, str) or order.asset_id not in snapshot.index:
        return Reason.UNKNOWN_ASSET
    q = order.quantity
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or q <= 0:
        return Reason.INVALID_QUANTITY
    return None


def check_tradable(i: int, ctx: RuleContext) -> Reason | None:
    return None if ctx.snapshot.tradable[i] else Reason.SUSPENDED


# --------------------------------------------------------------------------- BUY: hard rules


def check_not_redeeming(asset: AssetMeta, ctx: RuleContext) -> Reason | None:
    return Reason.ACCOUNT_REDEEMING if ctx.redeem_all else None


def check_restricted(asset: AssetMeta, ctx: RuleContext) -> Reason | None:
    return Reason.RESTRICTED if asset.asset_id in ctx.profile.restricted else None


def check_suitability(asset: AssetMeta, ctx: RuleContext) -> Reason | None:
    return Reason.UNSUITABLE if asset.risk_rating > ctx.profile.max_asset_risk else None


def check_anti_churn(asset: AssetMeta, ctx: RuleContext) -> Reason | None:
    if asset.asset_id in ctx.sold_in_batch:
        return Reason.ANTI_CHURN
    last = ctx.last_sell_day.get(asset.asset_id)
    if last is not None and ctx.day - last < ctx.rules.anti_churn_days:
        return Reason.ANTI_CHURN
    return None


# --------------------------------------------------------------------------- BUY: bounds


def _buy_unit(i: int, ctx: RuleContext) -> tuple[float, float, float]:
    p = ctx.snapshot.prices[i]
    c = ctx.costs.cash_per_unit(Side.BUY, p)
    return p, c, c - p


def bound_asset_cap(i: int, ctx: RuleContext) -> float:
    p = ctx.snapshot.prices[i]
    cap = ctx.profile.max_asset_weight
    return (cap * ctx.nav_floor - ctx.holdings[i] * p) / p


def bound_class_cap(i: int, ctx: RuleContext) -> float:
    p = ctx.snapshot.prices[i]
    cls = ctx.snapshot.assets[i].asset_class
    cap = ctx.profile.class_cap(cls)
    return (cap * ctx.nav_floor - ctx.class_value(cls)) / p


def bound_liquidity_reserve(i: int, ctx: RuleContext) -> float:
    _, c, d = _buy_unit(i, ctx)
    r = ctx.profile.liquidity_reserve
    return ((ctx.cash - ctx.pending) - r * (ctx.nav - ctx.pending)) / (c - r * d)


def bound_cash(i: int, ctx: RuleContext) -> float:
    _, c, _ = _buy_unit(i, ctx)
    return (ctx.cash - ctx.pending) / c


def bound_turnover(i: int, ctx: RuleContext) -> float:
    fill = ctx.costs.fill_price(Side.BUY, ctx.snapshot.prices[i])
    return (ctx.rules.max_daily_turnover * ctx.nav_ref - ctx.traded_notional) / fill


# --------------------------------------------------------------------------- SELL: bound


def bound_no_short(i: int, ctx: RuleContext) -> float:
    return ctx.holdings[i]


HardRule = Callable[[AssetMeta, RuleContext], Reason | None]
BoundRule = Callable[[int, RuleContext], float]

BUY_HARD_RULES: tuple[HardRule, ...] = (
    check_not_redeeming,
    check_restricted,
    check_suitability,
    check_anti_churn,
)
BUY_BOUND_RULES: tuple[tuple[BoundRule, Reason], ...] = (
    (bound_asset_cap, Reason.CONCENTRATION_ASSET),
    (bound_class_cap, Reason.CONCENTRATION_CLASS),
    (bound_liquidity_reserve, Reason.LIQUIDITY_RESERVE),
    (bound_cash, Reason.INSUFFICIENT_CASH),
    (bound_turnover, Reason.MAX_TURNOVER),
)
