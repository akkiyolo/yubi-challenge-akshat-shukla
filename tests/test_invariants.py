"""The invariant checker must catch violations (negative tests) and pass clean days."""

from __future__ import annotations

import numpy as np
import pytest

from src.invariants.checker import AccountSnapshot, InvariantChecker, InvariantViolation
from src.ledger.events import CashFlowEvent, Event, FillEvent
from tests.conftest import ASSETS, profile, rules

P0 = np.array([100.0, 50.0, 10.0, 20.0, 1.0])
P1 = np.array([101.0, 49.0, 10.0, 20.0, 1.0])
ALL = np.ones(5, dtype=bool)


def fill(
    asset: str,
    side: str,
    q: float,
    mark: float,
    fee_rate: float = 0.0,
    slip: float = 0.0,
    day: int = 1,
) -> FillEvent:
    px = mark * (1 + slip) if side == "BUY" else mark * (1 - slip)
    fee = q * px * fee_rate
    cash = -(q * px + fee) if side == "BUY" else q * px - fee
    return FillEvent(day, "C1", asset, side, q, mark, px, fee, cash, "test")  # type: ignore[arg-type]


def apply(prev: AccountSnapshot, events: list[Event]) -> AccountSnapshot:
    idx = {a.asset_id: i for i, a in enumerate(ASSETS)}
    cash, h = prev.cash, prev.holdings.copy()
    for e in events:
        if isinstance(e, FillEvent):
            h[idx[e.asset_id]] += e.quantity if e.side == "BUY" else -e.quantity
            cash += e.cash_delta
        elif isinstance(e, CashFlowEvent) and e.kind == "contribution":
            cash += e.amount
        elif isinstance(e, CashFlowEvent) and e.kind == "withdrawal_paid":
            cash -= e.amount
    return AccountSnapshot(cash, h)


def check(
    events: list[Event],
    prev: AccountSnapshot | None = None,
    now: AccountSnapshot | None = None,
    prof=None,
    tradable=ALL,
    checker=None,
) -> InvariantChecker:  # type: ignore[no-untyped-def]
    prev = prev or AccountSnapshot(1_000_000.0, np.zeros(5))
    now = now or apply(prev, events)
    c = checker or InvariantChecker(ASSETS, rules())
    c.check_account_day(1, "C1", prof or profile(), prev, now, P0, P1, tradable, events)
    return c


def test_clean_day_passes() -> None:
    c = check([fill("BOND", "BUY", 1000.0, 10.0, 0.001, 0.001)])
    assert c.stats.executed_breaches == 0 and c.stats.fills_checked == 1


def test_unsuitable_buy_detected() -> None:
    with pytest.raises(InvariantViolation, match="unsuitable"):
        check([fill("EQ", "BUY", 100.0, 101.0)])  # rating 4 > 3


def test_restricted_buy_detected() -> None:
    with pytest.raises(InvariantViolation, match="restricted"):
        check([fill("GOLD", "BUY", 10.0, 20.0)], prof=profile(restricted=frozenset({"GOLD"})))


def test_suspended_fill_detected() -> None:
    with pytest.raises(InvariantViolation, match="suspended"):
        check([fill("BOND", "BUY", 10.0, 10.0)], tradable=np.array([True, True, False, True, True]))


def test_asset_cap_breach_detected() -> None:
    with pytest.raises(InvariantViolation, match="asset cap"):
        check([fill("BOND", "BUY", 40_000.0, 10.0)])  # 40% > 30%


def test_class_cap_breach_detected() -> None:
    prev = AccountSnapshot(1_000_000.0, np.zeros(5))
    with pytest.raises(InvariantViolation, match="class cap"):
        check([fill("GOLD", "BUY", 9000.0, 20.0)], prev=prev)  # 18% > 15% commodity


def test_reserve_breach_detected() -> None:
    prev = AccountSnapshot(100_000.0, np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
    p = profile(max_asset_weight=1.0, class_caps={"govt_bond": 1.0, "cash": 1.0})
    with pytest.raises(InvariantViolation, match="liquidity reserve"):
        check(
            [fill("BOND", "BUY", 9600.0, 10.0)],
            prev=prev,
            prof=p,
            checker=InvariantChecker(ASSETS, rules(max_daily_turnover=5.0)),
        )


def test_turnover_breach_detected() -> None:
    p = profile(max_asset_weight=1.0, class_caps={"govt_bond": 1.0})
    with pytest.raises(InvariantViolation, match="turnover"):
        check([fill("BOND", "BUY", 60_000.0, 10.0)], prof=p)


def test_churn_detected_across_days() -> None:
    c = InvariantChecker(ASSETS, rules())
    prev = AccountSnapshot(900_000.0, np.array([0.0, 0.0, 10_000.0, 0.0, 0.0]))
    sale = [fill("BOND", "SELL", 5000.0, 10.0)]
    c.check_account_day(1, "C1", profile(), prev, apply(prev, sale), P0, P1, ALL, sale)
    prev2 = apply(prev, sale)
    buy = [fill("BOND", "BUY", 100.0, 10.0, day=3)]
    with pytest.raises(InvariantViolation, match="churn"):
        c.check_account_day(3, "C1", profile(), prev2, apply(prev2, buy), P1, P1, ALL, buy)


def test_negative_cash_detected() -> None:
    prev = AccountSnapshot(100.0, np.zeros(5))
    p = profile(max_asset_weight=1.0, liquidity_reserve=0.0, class_caps={"govt_bond": 1.0})
    with pytest.raises(InvariantViolation, match="negative cash"):
        check(
            [fill("BOND", "BUY", 20.0, 10.0)],
            prev=prev,
            prof=p,
            checker=InvariantChecker(ASSETS, rules(max_daily_turnover=10.0)),
        )


def test_short_position_detected() -> None:
    with pytest.raises(InvariantViolation, match="short"):
        check([fill("BOND", "SELL", 10.0, 10.0)])


def test_missing_event_detected() -> None:
    prev = AccountSnapshot(1_000_000.0, np.zeros(5))
    tampered = AccountSnapshot(1_000_500.0, np.zeros(5))  # cash appeared from nowhere
    with pytest.raises(InvariantViolation, match="does not match"):
        check([], prev=prev, now=tampered)


def test_conservation_violation_detected() -> None:
    # a fill whose recorded cost does not match its cash impact breaks conservation
    bad = FillEvent(1, "C1", "BOND", "BUY", 100.0, 10.0, 10.0, 0.0, -1500.0, "test")
    with pytest.raises(InvariantViolation, match="conservation"):
        check([bad])


def test_passive_drift_is_monitored_not_halting() -> None:
    prev = AccountSnapshot(100_000.0, np.array([0.0, 20_000.0, 0.0, 0.0, 0.0]))  # EQ2 1m of 1.1m
    c = check([], prev=prev)
    assert c.stats.passive_drift_account_days == 1 and c.stats.executed_breaches == 0
