"""Unit tests: every compliance rule, in pass / fail / resize form."""

from __future__ import annotations

import math

import pytest

from src.compliance import rules as R
from src.compliance.reasons import Reason
from src.domain import Order, Side
from tests.conftest import ASSETS, COSTS, ZERO_COSTS, profile, rules, snapshot


def ctx(**kw: object) -> R.RuleContext:
    snap = kw.pop("snapshot", snapshot())
    base: dict[str, object] = dict(
        day=10,
        profile=profile(),
        rules=rules(),
        snapshot=snap,
        costs=ZERO_COSTS,
        cash=1_000_000.0,
        holdings=(0.0,) * len(ASSETS),
        nav=1_000_000.0,
        nav_ref=1_000_000.0,
        pending=0.0,
        redeem_all=False,
        traded_notional=0.0,
        last_sell_day={},
        sold_in_batch=frozenset(),
    )
    base.update(kw)
    return R.RuleContext(**base)  # type: ignore[arg-type]


EQ, EQ2, BOND, GOLD, CASHF = ASSETS


class TestWellFormed:
    snap = snapshot()

    def test_ok(self) -> None:
        assert R.check_well_formed(Order("C1", "EQ2", Side.BUY, 1.0), "C1", self.snap) is None

    @pytest.mark.parametrize(
        "order,reason",
        [
            (Order("C2", "EQ2", Side.BUY, 1.0), Reason.WRONG_ACCOUNT),
            (Order("C1", "NOPE", Side.BUY, 1.0), Reason.UNKNOWN_ASSET),
            (Order("C1", "EQ2", "BUY", 1.0), Reason.INVALID_ORDER),  # type: ignore[arg-type]
            (Order("C1", "EQ2", Side.BUY, math.nan), Reason.INVALID_QUANTITY),
            (Order("C1", "EQ2", Side.BUY, math.inf), Reason.INVALID_QUANTITY),
            (Order("C1", "EQ2", Side.BUY, -1.0), Reason.INVALID_QUANTITY),
            (Order("C1", "EQ2", Side.BUY, 0.0), Reason.INVALID_QUANTITY),
            (Order("C1", "EQ2", Side.BUY, True), Reason.INVALID_QUANTITY),  # type: ignore[arg-type]
            (Order("C1", "EQ2", Side.BUY, "10"), Reason.INVALID_QUANTITY),  # type: ignore[arg-type]
            ("not an order", Reason.INVALID_ORDER),
            (None, Reason.INVALID_ORDER),
        ],
    )
    def test_fail(self, order: object, reason: Reason) -> None:
        assert R.check_well_formed(order, "C1", self.snap) == reason


def test_tradable() -> None:
    assert R.check_tradable(0, ctx()) is None
    c = ctx(snapshot=snapshot(tradable=(False, True, True, True, True)))
    assert R.check_tradable(0, c) == Reason.SUSPENDED


def test_suitability() -> None:
    c = ctx()  # max_asset_risk = 3
    assert R.check_suitability(EQ2, c) is None  # rating 3
    assert R.check_suitability(EQ, c) == Reason.UNSUITABLE  # rating 4


def test_restricted() -> None:
    c = ctx(profile=profile(restricted=frozenset({"GOLD"})))
    assert R.check_restricted(GOLD, c) == Reason.RESTRICTED
    assert R.check_restricted(BOND, c) is None


def test_redeeming() -> None:
    assert R.check_not_redeeming(BOND, ctx()) is None
    assert R.check_not_redeeming(BOND, ctx(redeem_all=True)) == Reason.ACCOUNT_REDEEMING


def test_anti_churn() -> None:
    assert R.check_anti_churn(BOND, ctx()) is None
    assert (
        R.check_anti_churn(BOND, ctx(last_sell_day={"BOND": 6})) == Reason.ANTI_CHURN
    )  # 4 days ago
    assert R.check_anti_churn(BOND, ctx(last_sell_day={"BOND": 5})) is None  # exactly 5 days ago
    assert R.check_anti_churn(BOND, ctx(sold_in_batch=frozenset({"BOND"}))) == Reason.ANTI_CHURN


class TestBounds:
    def test_asset_cap_zero_costs(self) -> None:
        # 30% of 1m = 300k at price 50 -> 6000 units
        assert R.bound_asset_cap(1, ctx()) == pytest.approx(6000.0)

    def test_asset_cap_existing_holding(self) -> None:
        h = (0.0, 2000.0, 0.0, 0.0, 0.0)  # already 100k of EQ2
        assert R.bound_asset_cap(1, ctx(holdings=h, cash=900_000.0)) == pytest.approx(4000.0)

    def test_asset_cap_already_over_is_negative(self) -> None:
        h = (0.0, 7000.0, 0.0, 0.0, 0.0)  # 350k of EQ2 = 35%
        assert R.bound_asset_cap(1, ctx(holdings=h, cash=650_000.0)) < 0

    def test_asset_cap_respects_pending_withdrawal(self) -> None:
        # pending 500k: effective NAV 500k, 30% -> 150k -> 3000 units
        assert R.bound_asset_cap(1, ctx(pending=500_000.0)) == pytest.approx(3000.0)

    def test_asset_cap_costs_use_worst_case_floor(self) -> None:
        c = ctx(costs=COSTS)
        kappa = COSTS.max_cost_fraction()
        floor = 1_000_000.0 - kappa * 1_000_000.0
        assert R.bound_asset_cap(1, c) == pytest.approx(0.30 * floor / 50.0)

    def test_class_cap(self) -> None:
        # commodity cap 15% -> 150k at 20 -> 7500
        assert R.bound_class_cap(3, ctx()) == pytest.approx(7500.0)
        # class value counts other assets in the same class (equity: EQ + EQ2)
        h = (3000.0, 0.0, 0.0, 0.0, 0.0)  # 300k equity already, cap 600k
        assert R.bound_class_cap(1, ctx(holdings=h, cash=700_000.0)) == pytest.approx(6000.0)

    def test_class_cap_unlisted_class_is_zero(self) -> None:
        c = ctx(profile=profile(class_caps={"equity": 0.6}))
        assert R.bound_class_cap(2, c) <= 0  # govt_bond not listed -> cap 0

    def test_liquidity_reserve(self) -> None:
        # zero costs: cash - q p >= 0.05 * NAV -> q <= 950k / p
        assert R.bound_liquidity_reserve(2, ctx()) == pytest.approx(95_000.0)

    def test_liquidity_reserve_with_costs_exact(self) -> None:
        c = ctx(costs=COSTS)
        q = R.bound_liquidity_reserve(2, c)
        unit = COSTS.cash_per_unit(Side.BUY, 10.0)
        cash_after = 1_000_000.0 - q * unit
        nav_after = 1_000_000.0 - q * (unit - 10.0)
        assert cash_after == pytest.approx(0.05 * nav_after, rel=1e-12)

    def test_cash_bound_no_leverage(self) -> None:
        assert R.bound_cash(2, ctx(cash=1000.0, nav=1000.0)) == pytest.approx(100.0)
        assert R.bound_cash(2, ctx(cash=1000.0, pending=2000.0)) < 0

    def test_turnover(self) -> None:
        assert R.bound_turnover(2, ctx()) == pytest.approx(50_000.0)
        assert R.bound_turnover(2, ctx(traded_notional=400_000.0)) == pytest.approx(10_000.0)

    def test_no_short(self) -> None:
        h = (0.0, 0.0, 12.5, 0.0, 0.0)
        assert R.bound_no_short(2, ctx(holdings=h)) == 12.5
