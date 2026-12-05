"""The compliance gate: the only component that can authorise a trade.

    evaluate(orders, state, profile, snapshot, rules, costs) -> GateDecision

Pure and deterministic: same inputs, same decision; it mutates nothing. Proposals are
untrusted and may be arbitrary garbage. For each order the gate either approves it,
resizes it down to the largest compliant quantity, or rejects it, always with a reason.

Capability pattern: the executor accepts only an `ApprovedOrderBatch`, which can only be
minted here (it needs a module-private token) and carries an HMAC seal over its
contents, so a forged or tampered batch is refused at execution time.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, NoReturn

from src.clients.profile import ClientProfile
from src.compliance import rules as R
from src.compliance.reasons import Reason
from src.config import Rules
from src.domain import Order, Side
from src.ledger.state import AccountState
from src.market.costs import CostModel
from src.market.view import MarketSnapshot

_MINT_TOKEN = object()  # only code in this module holds it
_SEAL_KEY = secrets.token_bytes(32)  # per-process secret; never written to any output


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class PortfolioState:
    """Immutable snapshot of one account, as the gate sees it."""

    account_id: str
    day: int
    cash: float
    holdings: tuple[float, ...]
    pending_withdrawal: float
    redeem_all: bool
    last_sell_day: Mapping[str, int]

    @classmethod
    def of(cls, st: AccountState, day: int) -> PortfolioState:
        return cls(
            account_id=st.account_id,
            day=day,
            cash=float(st.cash),
            holdings=tuple(float(h) for h in st.holdings),
            pending_withdrawal=float(st.pending_withdrawal),
            redeem_all=st.redeem_all,
            last_sell_day=MappingProxyType(dict(st.last_sell_day)),
        )

    def nav(self, prices: Sequence[float]) -> float:
        return self.cash + sum(h * p for h, p in zip(self.holdings, prices, strict=True))


# --------------------------------------------------------------------------- outputs


@dataclass(frozen=True, slots=True)
class ApprovedOrder:
    account_id: str
    asset_id: str
    side: Side
    quantity: float
    source: str


class ApprovedOrderBatch:
    """Orders authorised by the gate. Cannot be constructed, subclassed or mutated elsewhere."""

    __slots__ = ("_account_id", "_day", "_orders", "_seal")
    _account_id: str
    _day: int
    _orders: tuple[ApprovedOrder, ...]
    _seal: bytes

    def __init__(
        self, token: object, account_id: str, day: int, orders: tuple[ApprovedOrder, ...]
    ) -> None:
        if token is not _MINT_TOKEN:
            raise PermissionError("ApprovedOrderBatch can only be created by the compliance gate")
        object.__setattr__(self, "_account_id", account_id)
        object.__setattr__(self, "_day", day)
        object.__setattr__(self, "_orders", tuple(orders))
        object.__setattr__(self, "_seal", _seal(account_id, day, self._orders))

    def __init_subclass__(cls, **kwargs: Any) -> NoReturn:
        raise TypeError("ApprovedOrderBatch cannot be subclassed")

    def __setattr__(self, name: str, value: object) -> NoReturn:
        raise AttributeError("ApprovedOrderBatch is immutable")

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError("ApprovedOrderBatch is immutable")

    def __reduce__(self) -> NoReturn:
        raise TypeError("ApprovedOrderBatch cannot be copied or pickled")

    @property
    def account_id(self) -> str:
        return self._account_id

    @property
    def day(self) -> int:
        return self._day

    @property
    def orders(self) -> tuple[ApprovedOrder, ...]:
        return self._orders

    def __iter__(self) -> Iterator[ApprovedOrder]:
        return iter(self._orders)

    def __len__(self) -> int:
        return len(self._orders)

    def is_authentic(self) -> bool:
        try:
            expected = _seal(self._account_id, self._day, self._orders)
            return hmac.compare_digest(expected, self._seal)
        except (AttributeError, TypeError):
            return False


def _seal(account_id: str, day: int, orders: tuple[ApprovedOrder, ...]) -> bytes:
    body = repr(
        (
            account_id,
            day,
            [(o.account_id, o.asset_id, str(o.side), repr(o.quantity)) for o in orders],
        )
    )
    return hmac.new(_SEAL_KEY, body.encode(), hashlib.sha256).digest()


@dataclass(frozen=True, slots=True)
class Decision:
    """The gate's verdict on one proposed order (logged to the ledger)."""

    order: Order | Any
    status: str  # APPROVED | RESIZED | REJECTED
    approved_qty: float
    reason: Reason


@dataclass(frozen=True)
class GateDecision:
    approved: ApprovedOrderBatch
    decisions: tuple[Decision, ...]
    checks: int  # number of individual rule evaluations performed

    @property
    def rejected_with_reasons(self) -> tuple[Decision, ...]:
        return tuple(d for d in self.decisions if d.status == "REJECTED")

    @property
    def adjusted_with_reasons(self) -> tuple[Decision, ...]:
        return tuple(d for d in self.decisions if d.status == "RESIZED")


# --------------------------------------------------------------------------- the gate


@dataclass
class _Working:
    cash: float
    holdings: list[float]
    nav: float
    traded: float = 0.0
    sold: set[str] = field(default_factory=set)


def evaluate(
    orders: Sequence[object],
    state: PortfolioState,
    profile: ClientProfile,
    snapshot: MarketSnapshot,
    rules: Rules,
    costs: CostModel,
) -> GateDecision:
    """Decide on a batch of proposed orders for one account on one day.

    Sells are evaluated first (they free cash and reduce concentration), then buys, each
    against the running post-trade state, so the whole approved batch is compliant.
    """
    checks = 0
    decisions: dict[int, Decision] = {}
    nav0 = state.nav(snapshot.prices)
    w = _Working(cash=state.cash, holdings=list(state.holdings), nav=nav0)
    pending = nav0 if state.redeem_all else state.pending_withdrawal

    valid: list[tuple[int, Order]] = []
    for k, o in enumerate(orders):
        checks += 1
        bad = R.check_well_formed(o, state.account_id, snapshot)
        if bad is not None:
            decisions[k] = Decision(o, "REJECTED", 0.0, bad)
        else:
            assert isinstance(o, Order)
            valid.append((k, o))

    def ctx() -> R.RuleContext:
        return R.RuleContext(
            day=state.day,
            profile=profile,
            rules=rules,
            snapshot=snapshot,
            costs=costs,
            cash=w.cash,
            holdings=tuple(w.holdings),
            nav=w.nav,
            nav_ref=nav0,
            pending=pending,
            redeem_all=state.redeem_all,
            traded_notional=w.traded,
            last_sell_day=state.last_sell_day,
            sold_in_batch=frozenset(w.sold),
        )

    approved: dict[int, ApprovedOrder] = {}

    for k, o in (x for x in valid if x[1].side is Side.SELL):
        i = snapshot.index[o.asset_id]
        c = ctx()
        checks += 2
        reason = R.check_tradable(i, c)
        if reason is not None:
            decisions[k] = Decision(o, "REJECTED", 0.0, reason)
            continue
        held = R.bound_no_short(i, c)
        if held <= 0:
            decisions[k] = Decision(o, "REJECTED", 0.0, Reason.NO_SHORT)
            continue
        qty = min(o.quantity, held)
        fill = costs.fill_price(Side.SELL, snapshot.prices[i])
        checks += 1
        if qty * fill < rules.min_trade_value and qty < held:
            decisions[k] = Decision(o, "REJECTED", 0.0, Reason.MIN_TRADE_SIZE)
            continue
        status, why = ("APPROVED", Reason.OK) if qty == o.quantity else ("RESIZED", Reason.NO_SHORT)
        decisions[k] = Decision(o, status, qty, why)
        approved[k] = ApprovedOrder(o.account_id, o.asset_id, Side.SELL, qty, o.source)
        p = snapshot.prices[i]
        w.cash += qty * costs.cash_per_unit(Side.SELL, p)
        w.nav -= qty * costs.cost_per_unit(Side.SELL, p)
        w.holdings[i] = held - qty if qty < held else 0.0
        w.traded += qty * fill
        w.sold.add(o.asset_id)

    for k, o in (x for x in valid if x[1].side is Side.BUY):
        i = snapshot.index[o.asset_id]
        asset = snapshot.assets[i]
        c = ctx()
        checks += 1
        reason = R.check_tradable(i, c)
        for rule in R.BUY_HARD_RULES:
            if reason is not None:
                break
            checks += 1
            reason = rule(asset, c)
        if reason is not None:
            decisions[k] = Decision(o, "REJECTED", 0.0, reason)
            continue
        limit, binding = float("inf"), Reason.OK
        for bound, why in R.BUY_BOUND_RULES:
            checks += 1
            b = bound(i, c)
            if b < limit:
                limit, binding = b, why
        if o.quantity <= limit:
            qty, status, why = o.quantity, "APPROVED", Reason.OK
        else:
            qty, status, why = limit * (1.0 - rules.resize_slack), "RESIZED", binding
        fill = costs.fill_price(Side.BUY, snapshot.prices[i])
        checks += 1
        if qty <= 0 or qty * fill < rules.min_trade_value:
            decisions[k] = Decision(
                o, "REJECTED", 0.0, why if status == "RESIZED" else Reason.MIN_TRADE_SIZE
            )
            continue
        decisions[k] = Decision(o, status, qty, why)
        approved[k] = ApprovedOrder(o.account_id, o.asset_id, Side.BUY, qty, o.source)
        p = snapshot.prices[i]
        w.cash -= qty * costs.cash_per_unit(Side.BUY, p)
        w.nav -= qty * costs.cost_per_unit(Side.BUY, p)
        w.holdings[i] += qty
        w.traded += qty * fill

    # Execution order mirrors evaluation order: all sells, then all buys.
    sells = [approved[k] for k, o in valid if k in approved and o.side is Side.SELL]
    buys = [approved[k] for k, o in valid if k in approved and o.side is Side.BUY]
    batch = ApprovedOrderBatch(_MINT_TOKEN, state.account_id, state.day, tuple(sells + buys))
    return GateDecision(
        approved=batch,
        decisions=tuple(decisions[k] for k in sorted(decisions)),
        checks=checks,
    )


def authorize_withdrawal(state: PortfolioState) -> float:
    """Amount of the pending withdrawal that can be paid now without cash going negative."""
    available = max(0.0, state.cash)
    if state.redeem_all:
        return available
    return min(max(0.0, state.pending_withdrawal), available)
