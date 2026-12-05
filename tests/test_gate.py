"""Gate behaviour on whole batches: ordering, resizing, logging, withdrawals."""

from __future__ import annotations

import math

import pytest

from src.compliance.gate import authorize_withdrawal, evaluate
from src.compliance.reasons import Reason
from src.domain import Order, Side
from tests.conftest import COSTS, ZERO_COSTS, post_trade, profile, rules, snapshot, state


def buy(asset: str, q: float, acc: str = "C1") -> Order:
    return Order(acc, asset, Side.BUY, q, "test")


def sell(asset: str, q: float, acc: str = "C1") -> Order:
    return Order(acc, asset, Side.SELL, q, "test")


def test_empty_batch() -> None:
    d = evaluate([], state(), profile(), snapshot(), rules(), COSTS)
    assert len(d.approved) == 0 and d.decisions == () and d.checks == 0


def test_compliant_order_approved_unchanged() -> None:
    d = evaluate([buy("BOND", 1000.0)], state(), profile(), snapshot(), rules(), COSTS)
    assert [o.quantity for o in d.approved] == [1000.0]
    assert d.decisions[0].status == "APPROVED" and d.decisions[0].reason == Reason.OK


def test_oversized_order_resized_to_cap() -> None:
    d = evaluate(
        [buy("EQ2", 1e9)],
        state(),
        profile(),
        snapshot(),
        rules(max_daily_turnover=10.0),
        ZERO_COSTS,
    )
    (dec,) = d.decisions
    assert dec.status == "RESIZED" and dec.reason == Reason.CONCENTRATION_ASSET
    assert dec.approved_qty == pytest.approx(6000.0, rel=1e-6)
    assert dec.approved_qty < 6000.0  # stops just short of the boundary


def test_resize_reason_is_tightest_rule() -> None:
    d = evaluate([buy("BOND", 1e9)], state(), profile(), snapshot(), rules(), ZERO_COSTS)
    # bond cap 30% (asset) binds before reserve (95%) and turnover (50%)
    assert d.decisions[0].reason == Reason.CONCENTRATION_ASSET
    d = evaluate(
        [buy("BOND", 1e9)], state(), profile(max_asset_weight=1.0), snapshot(), rules(), ZERO_COSTS
    )
    assert d.decisions[0].reason == Reason.MAX_TURNOVER


@pytest.mark.parametrize(
    "order,reason",
    [
        (buy("EQ", 10.0), Reason.UNSUITABLE),
        (buy("NOPE", 10.0), Reason.UNKNOWN_ASSET),
        (buy("BOND", math.nan), Reason.INVALID_QUANTITY),
        (buy("BOND", 10.0, acc="C9"), Reason.WRONG_ACCOUNT),
        (sell("BOND", 10.0), Reason.NO_SHORT),  # nothing held
    ],
)
def test_rejections(order: Order, reason: Reason) -> None:
    d = evaluate([order], state(), profile(), snapshot(), rules(), COSTS)
    assert len(d.approved) == 0
    assert d.decisions[0].status == "REJECTED" and d.decisions[0].reason == reason


def test_restricted_rejected() -> None:
    d = evaluate(
        [buy("GOLD", 10.0)],
        state(),
        profile(restricted=frozenset({"GOLD"})),
        snapshot(),
        rules(),
        COSTS,
    )
    assert d.decisions[0].reason == Reason.RESTRICTED


def test_suspended_both_sides_rejected() -> None:
    snap = snapshot(tradable=(True, True, False, True, True))
    st = state(holdings=(0.0, 0.0, 100.0, 0.0, 0.0), cash=999_000.0)
    d = evaluate([sell("BOND", 10.0), buy("BOND", 10.0)], st, profile(), snap, rules(), COSTS)
    assert [x.reason for x in d.decisions] == [Reason.SUSPENDED, Reason.SUSPENDED]


def test_short_sell_resized_to_holding() -> None:
    st = state(holdings=(0.0, 0.0, 100.0, 0.0, 0.0), cash=999_000.0)
    d = evaluate([sell("BOND", 500.0)], st, profile(), snapshot(), rules(), COSTS)
    assert d.decisions[0].status == "RESIZED" and d.decisions[0].reason == Reason.NO_SHORT
    assert d.approved.orders[0].quantity == 100.0


def test_sells_processed_first_and_fund_buys() -> None:
    # fully invested in the cash fund, no cash: the buy is only fundable from the sale
    st = state(cash=0.0, holdings=(0.0, 0.0, 0.0, 0.0, 100_000.0))
    snap = snapshot()
    d = evaluate(
        [buy("BOND", 1000.0), sell("CASHF", 20_000.0)], st, profile(), snap, rules(), ZERO_COSTS
    )
    assert [o.side for o in d.approved] == [Side.SELL, Side.BUY]
    assert d.decisions[0].status == "APPROVED"  # decisions stay in input order
    # selling 100% of NAV uses the whole turnover budget (50%), so a buy is blocked
    d = evaluate(
        [buy("BOND", 1000.0), sell("CASHF", 100_000.0)], st, profile(), snap, rules(), ZERO_COSTS
    )
    assert d.decisions[0].reason == "MAX_TURNOVER"


def test_buy_and_sell_same_asset_same_batch_is_churn() -> None:
    st = state(holdings=(0.0, 0.0, 100.0, 0.0, 0.0), cash=999_000.0)
    d = evaluate([sell("BOND", 50.0), buy("BOND", 50.0)], st, profile(), snapshot(), rules(), COSTS)
    assert d.decisions[1].reason == Reason.ANTI_CHURN


def test_min_trade_size() -> None:
    d = evaluate(
        [buy("BOND", 1.0)], state(), profile(), snapshot(), rules(min_trade_value=100.0), COSTS
    )
    assert d.decisions[0].reason == Reason.MIN_TRADE_SIZE
    # selling a tiny *whole* position is allowed (cleans up dust)
    st = state(holdings=(0.0, 0.0, 1.0, 0.0, 0.0), cash=999_990.0)
    d = evaluate(
        [sell("BOND", 1.0)], st, profile(), snapshot(), rules(min_trade_value=100.0), COSTS
    )
    assert d.decisions[0].status == "APPROVED"


def test_zero_cash_rejects_buys() -> None:
    d = evaluate([buy("BOND", 10.0)], state(cash=0.0), profile(), snapshot(), rules(), COSTS)
    assert d.decisions[0].status == "REJECTED"


def test_pending_withdrawal_blocks_buys_with_earmarked_cash() -> None:
    d = evaluate(
        [buy("BOND", 10_000.0)],
        state(cash=100_000.0, pending=100_000.0),
        profile(),
        snapshot(),
        rules(),
        COSTS,
    )
    assert d.decisions[0].status == "REJECTED"


def test_redeeming_account_can_only_sell() -> None:
    st = state(holdings=(0.0, 0.0, 100.0, 0.0, 0.0), cash=1000.0, redeem_all=True)
    d = evaluate(
        [buy("CASHF", 10.0), sell("BOND", 100.0)], st, profile(), snapshot(), rules(), COSTS
    )
    assert d.decisions[0].reason == Reason.ACCOUNT_REDEEMING
    assert d.decisions[1].status == "APPROVED"


def test_unsuitable_holding_can_still_be_sold() -> None:
    st = state(holdings=(1000.0, 0.0, 0.0, 0.0, 0.0), cash=900_000.0)  # EQ is unsuitable now
    d = evaluate([sell("EQ", 1000.0)], st, profile(), snapshot(), rules(), COSTS)
    assert d.decisions[0].status == "APPROVED"


def test_batch_of_buys_respects_caps_after_all_costs() -> None:
    """Regression for AI audit #1: later buys' costs must not push earlier buys over cap."""
    snap = snapshot()
    st = state()
    prof = profile(max_asset_weight=0.30)
    orders = [buy("EQ2", 1e9), buy("BOND", 1e9), buy("GOLD", 1e9), buy("CASHF", 1e9)]
    d = evaluate(orders, st, prof, snap, rules(max_daily_turnover=10.0), COSTS)
    cash, h = post_trade(st, snap, d.approved, COSTS)
    nav = cash + float(h @ snap.prices)
    for i in range(len(h)):
        assert h[i] * snap.prices[i] <= 0.30 * nav * (1 + 1e-12)
    assert cash >= 0.05 * nav * (1 - 1e-12)


def test_decisions_cover_every_input_order() -> None:
    orders: list[object] = [buy("BOND", 10.0), "junk", sell("EQ", 1.0), buy("NOPE", 1.0)]
    d = evaluate(orders, state(), profile(), snapshot(), rules(), COSTS)
    assert len(d.decisions) == len(orders)
    assert [x.order for x in d.decisions] == orders


def test_gate_is_pure() -> None:
    st, snap, prof = state(), snapshot(), profile()
    orders = [buy("EQ2", 1e9), buy("BOND", 100.0)]
    a = evaluate(orders, st, prof, snap, rules(), COSTS)
    b = evaluate(orders, st, prof, snap, rules(), COSTS)
    assert a.decisions == b.decisions
    assert [o for o in a.approved] == [o for o in b.approved]
    assert st.cash == 1_000_000.0 and st.holdings == (0.0,) * 5


class TestWithdrawal:
    def test_pays_pending_when_funded(self) -> None:
        assert authorize_withdrawal(state(cash=500.0, pending=200.0)) == 200.0

    def test_partial_when_cash_short(self) -> None:
        assert authorize_withdrawal(state(cash=150.0, pending=200.0)) == 150.0

    def test_never_from_negative_or_zero_cash(self) -> None:
        assert authorize_withdrawal(state(cash=0.0, pending=200.0)) == 0.0

    def test_full_redemption_pays_all_cash(self) -> None:
        assert authorize_withdrawal(state(cash=321.0, redeem_all=True)) == 321.0
