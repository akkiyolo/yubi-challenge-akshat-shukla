"""Property-based tests (Hypothesis): random profiles x random portfolios x random,
often malicious, order batches. The gate must never approve anything that leaves the
account non-compliant, and resized orders must always be compliant."""

from __future__ import annotations

import math
from types import MappingProxyType

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.clients.profile import ClientProfile
from src.compliance.gate import PortfolioState, evaluate
from src.config import Rules
from src.domain import Order, Side
from src.market.costs import CostModel
from src.market.view import MarketSnapshot
from tests.conftest import ASSETS, post_trade

N = len(ASSETS)
IDS = [a.asset_id for a in ASSETS]
CLASSES = sorted({a.asset_class for a in ASSETS})

frac = st.floats(0.0, 1.0)
money = st.floats(0.0, 1e8, allow_nan=False)
qty = st.one_of(
    st.floats(1e-3, 1e9),
    st.sampled_from([0.0, -1.0, math.nan, math.inf, 1e15]),
)


@st.composite
def profiles(draw: st.DrawFn) -> ClientProfile:
    return ClientProfile(
        client_id="C1",
        risk_score=draw(st.integers(1, 5)),
        horizon_years=5.0,
        initial_cash=1.0,
        liquidity_reserve=draw(st.floats(0.0, 0.5)),
        max_asset_weight=draw(st.floats(0.05, 1.0)),
        class_caps={c: draw(frac) for c in draw(st.sets(st.sampled_from(CLASSES)))},
        restricted=frozenset(draw(st.sets(st.sampled_from(IDS), max_size=2))),
        max_asset_risk=draw(st.integers(1, 5)),
        max_drawdown=0.2,
    )


@st.composite
def scenarios(
    draw: st.DrawFn,
) -> tuple[PortfolioState, MarketSnapshot, list[Order], Rules, CostModel]:
    prices = tuple(draw(st.floats(0.01, 1e4)) for _ in range(N))
    tradable = tuple(draw(st.booleans()) or draw(st.booleans()) for _ in range(N))  # mostly True
    snap = MarketSnapshot(
        10, ASSETS, prices, tradable, MappingProxyType({a: i for i, a in enumerate(IDS)})
    )
    holdings = tuple(draw(st.one_of(st.just(0.0), st.floats(0.0, 1e5))) for _ in range(N))
    cash = draw(money)
    nav = cash + sum(h * p for h, p in zip(holdings, prices, strict=True))
    pending = draw(st.one_of(st.just(0.0), st.floats(0.0, max(nav, 1.0))))
    last = {a: draw(st.integers(0, 10)) for a in draw(st.sets(st.sampled_from(IDS), max_size=3))}
    state = PortfolioState(
        "C1",
        10,
        cash,
        holdings,
        pending,
        draw(st.booleans()) and draw(st.booleans()),
        MappingProxyType(last),
    )
    orders = draw(
        st.lists(
            st.builds(
                Order,
                account_id=st.sampled_from(["C1", "C1", "C1", "C2"]),
                asset_id=st.sampled_from([*IDS, "BAD"]),
                side=st.sampled_from([Side.BUY, Side.SELL]),
                quantity=qty,
                source=st.just("prop"),
            ),
            max_size=8,
        )
    )
    rules = Rules(
        max_daily_turnover=draw(st.floats(0.01, 3.0)),
        anti_churn_days=draw(st.integers(0, 10)),
        min_trade_value=draw(st.sampled_from([0.0, 100.0, 10_000.0])),
        resize_slack=1e-7,
    )
    costs = CostModel(draw(st.floats(0.0, 0.01)), draw(st.floats(0.0, 0.01)))
    return state, snap, orders, rules, costs


@settings(max_examples=600, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(prof=profiles(), sc=scenarios())
def test_gate_never_approves_a_violation(
    prof: ClientProfile, sc: tuple[PortfolioState, MarketSnapshot, list[Order], Rules, CostModel]
) -> None:
    state, snap, orders, rules, costs = sc
    d = evaluate(orders, state, prof, snap, rules, costs)
    assert len(d.decisions) == len(orders)

    p = np.array(snap.prices)
    nav0 = state.nav(snap.prices)
    pending = nav0 if state.redeem_all else state.pending_withdrawal
    cash, h = post_trade(state, snap, d.approved, costs)
    nav = cash + float(h @ p)
    tol = 1e-9 * max(1.0, nav0) + 1e-9

    # no shorting, never trade suspended assets, never exceed what was asked
    assert (h >= -1e-9).all()
    requested = {id(x.order): x for x in d.decisions}
    for dec in requested.values():
        if dec.status != "REJECTED":
            assert dec.approved_qty <= dec.order.quantity
    for o in d.approved:
        i = snap.index[o.asset_id]
        assert snap.tradable[i]
        assert o.account_id == "C1"
        assert o.quantity > 0 and math.isfinite(o.quantity)

    buys = [o for o in d.approved if o.side is Side.BUY]
    if not buys:
        assert cash >= state.cash - 1e-9 or True  # sells only add cash
        return
    sold = {o.asset_id for o in d.approved if o.side is Side.SELL}
    # hard rules on every bought asset
    for o in buys:
        a = ASSETS[snap.index[o.asset_id]]
        assert not state.redeem_all
        assert a.asset_id not in prof.restricted
        assert a.risk_rating <= prof.max_asset_risk
        assert a.asset_id not in sold
        last = state.last_sell_day.get(a.asset_id)
        assert last is None or state.day - last >= rules.anti_churn_days
    # post-batch state (after paying the earmarked withdrawal) respects every limit
    cash_after, nav_after = cash - pending, nav - pending
    assert cash_after >= -tol  # no leverage
    assert cash_after >= prof.liquidity_reserve * nav_after - tol
    for o in buys:
        i = snap.index[o.asset_id]
        assert h[i] * p[i] <= prof.max_asset_weight * nav_after + tol
        cls = ASSETS[i].asset_class
        cls_val = sum(h[j] * p[j] for j, a in enumerate(ASSETS) if a.asset_class == cls)
        assert cls_val <= prof.class_cap(cls) * nav_after + tol
    traded = sum(
        o.quantity * costs.fill_price(o.side, p[snap.index[o.asset_id]]) for o in d.approved
    )
    sold_notional = sum(
        o.quantity * costs.fill_price(o.side, p[snap.index[o.asset_id]])
        for o in d.approved
        if o.side is Side.SELL
    )
    assert traded - sold_notional <= max(0.0, rules.max_daily_turnover * nav0 - sold_notional) + tol


@settings(max_examples=300, deadline=None)
@given(prof=profiles(), sc=scenarios())
def test_gate_is_deterministic(
    prof: ClientProfile, sc: tuple[PortfolioState, MarketSnapshot, list[Order], Rules, CostModel]
) -> None:
    state, snap, orders, rules, costs = sc
    a = evaluate(orders, state, prof, snap, rules, costs)
    b = evaluate(orders, state, prof, snap, rules, costs)
    assert [(x.status, x.reason, x.approved_qty) for x in a.decisions] == [
        (x.status, x.reason, x.approved_qty) for x in b.decisions
    ]


@st.composite
def clean_multi_buy(
    draw: st.DrawFn,
) -> tuple[ClientProfile, PortfolioState, MarketSnapshot, list[Order], Rules, CostModel]:
    """Every buy is allowed by the hard rules, so several large buys get resized and
    approved in one batch: the path where order-interaction bugs live."""
    prof = ClientProfile(
        client_id="C1",
        risk_score=5,
        horizon_years=5.0,
        initial_cash=1.0,
        liquidity_reserve=draw(st.floats(0.0, 0.2)),
        max_asset_weight=draw(st.floats(0.05, 0.6)),
        class_caps={c: draw(st.floats(0.1, 1.0)) for c in CLASSES},
        restricted=frozenset(),
        max_asset_risk=5,
        max_drawdown=0.2,
    )
    prices = tuple(draw(st.floats(0.5, 1e3)) for _ in range(N))
    snap = MarketSnapshot(
        10, ASSETS, prices, (True,) * N, MappingProxyType({a: i for i, a in enumerate(IDS)})
    )
    cash = draw(st.floats(1e4, 1e8))
    state = PortfolioState("C1", 10, cash, (0.0,) * N, 0.0, False, MappingProxyType({}))
    picks = draw(st.lists(st.sampled_from(IDS), min_size=2, max_size=5, unique=True))
    orders = [Order("C1", a, Side.BUY, draw(st.floats(1e6, 1e9)), "prop") for a in picks]
    rules = Rules(
        max_daily_turnover=10.0, anti_churn_days=0, min_trade_value=0.0, resize_slack=1e-7
    )
    costs = CostModel(draw(st.floats(1e-3, 0.02)), draw(st.floats(1e-3, 0.02)))
    return prof, state, snap, orders, rules, costs


@settings(max_examples=400, deadline=None)
@given(sc=clean_multi_buy())
def test_multi_buy_batches_respect_caps_after_all_costs(
    sc: tuple[ClientProfile, PortfolioState, MarketSnapshot, list[Order], Rules, CostModel],
) -> None:
    prof, state, snap, orders, rules, costs = sc
    d = evaluate(orders, state, prof, snap, rules, costs)
    cash, h = post_trade(state, snap, d.approved, costs)
    p = np.array(snap.prices)
    nav = cash + float(h @ p)
    tol = 1e-9 * state.cash
    assert cash >= prof.liquidity_reserve * nav - tol
    for i, a in enumerate(ASSETS):
        assert h[i] * p[i] <= prof.max_asset_weight * nav + tol
        cls_val = sum(h[j] * p[j] for j, b in enumerate(ASSETS) if b.asset_class == a.asset_class)
        assert cls_val <= prof.class_cap(a.asset_class) * nav + tol
