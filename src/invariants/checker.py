"""Post-trade invariant checker: defense in depth.

Re-validates every account after every simulated day, using its own independent
implementation (it does not call the gate's rule functions) and only the ledger's
events plus market prices. Any violation raises InvariantViolation, which halts the run
with a non-zero exit code and a precise message.

Hard invariants (halt):
  I1 no executed trade breaches a compliance rule (suitability, restricted, suspended,
     anti-churn, asset/class caps, liquidity reserve, turnover)
  I2 cash >= 0 and holdings >= 0 (no shorting); together these mean no leverage
  I3 holdings and cash equal yesterday's plus today's events (ledger completeness)
  I4 conservation: NAV_t = NAV_{t-1} + market P&L + flows - costs (rel. 1e-8)
Monitored (reported, not halting, because the market causes them, not a trade):
  * passive cap drift: a position above its cap that was not bought today
  * holdings that became unsuitable after a profile change, or are stuck in a suspension
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from src.clients.profile import ClientProfile
from src.config import Rules
from src.domain import AssetMeta
from src.ledger.events import CashFlowEvent, Event, FillEvent

FloatArray = npt.NDArray[np.float64]

ABS_TOL = 1e-6  # INR
REL_TOL = 1e-9  # caps / reserve / turnover, relative to NAV
CONSERVATION_TOL = 1e-8


class InvariantViolation(RuntimeError):
    pass


@dataclass
class AccountSnapshot:
    cash: float
    holdings: FloatArray


@dataclass
class InvariantStats:
    account_days_checked: int = 0
    fills_checked: int = 0
    executed_breaches: int = 0
    passive_drift_account_days: int = 0
    unsuitable_holding_account_days: int = 0
    max_conservation_error: float = 0.0
    min_cash: float = float("inf")
    details: list[str] = field(default_factory=list)


class InvariantChecker:
    def __init__(self, assets: Sequence[AssetMeta], rules: Rules) -> None:
        self._assets = tuple(assets)
        self._idx = {a.asset_id: i for i, a in enumerate(self._assets)}
        self._classes = sorted({a.asset_class for a in self._assets})
        self._rules = rules
        self._last_sell: dict[tuple[str, str], int] = {}
        self.stats = InvariantStats()

    def _fail(self, day: int, account: str, msg: str) -> None:
        self.stats.executed_breaches += 1
        text = f"INVARIANT VIOLATION day={day} account={account}: {msg}"
        self.stats.details.append(text)
        raise InvariantViolation(text)

    def check_account_day(
        self,
        day: int,
        account: str,
        profile: ClientProfile,
        prev: AccountSnapshot,
        now: AccountSnapshot,
        prev_prices: FloatArray,
        prices: FloatArray,
        tradable: npt.NDArray[np.bool_],
        events: Sequence[Event],
    ) -> None:
        st = self.stats
        st.account_days_checked += 1
        fills = [e for e in events if isinstance(e, FillEvent)]
        flows = [e for e in events if isinstance(e, CashFlowEvent)]
        contrib = sum(e.amount for e in flows if e.kind == "contribution")
        paid = sum(e.amount for e in flows if e.kind == "withdrawal_paid")
        nav_now = now.cash + float(now.holdings @ prices)
        scale = max(1.0, abs(nav_now), abs(prev.cash + float(prev.holdings @ prev_prices)))

        # I2: no negative cash, no short positions
        st.min_cash = min(st.min_cash, now.cash)
        if now.cash < -ABS_TOL:
            self._fail(day, account, f"negative cash {now.cash:.6f}")
        if (now.holdings < -1e-12).any():
            j = int(np.argmin(now.holdings))
            self._fail(
                day, account, f"short position {self._assets[j].asset_id} qty={now.holdings[j]}"
            )

        # I3: ledger completeness (independent recomputation from events)
        exp_h = prev.holdings.copy()
        exp_cash = prev.cash + contrib - paid
        for f in fills:
            i = self._idx[f.asset_id]
            exp_h[i] += f.quantity if f.side == "BUY" else -f.quantity
            exp_cash += f.cash_delta
        if (
            float(np.max(np.abs(exp_h - now.holdings), initial=0.0)) > 1e-9
            or abs(exp_cash - now.cash) > ABS_TOL
        ):
            self._fail(day, account, "state does not match yesterday's state plus today's events")

        # I4: conservation of value
        market_pnl = float(prev.holdings @ (prices - prev_prices))
        costs = sum(f.cost for f in fills)
        expected = (
            prev.cash + float(prev.holdings @ prev_prices) + market_pnl + contrib - paid - costs
        )
        err = abs(nav_now - expected) / scale
        st.max_conservation_error = max(st.max_conservation_error, err)
        if err > CONSERVATION_TOL:
            self._fail(
                day, account, f"conservation error {err:.3e} (nav={nav_now}, expected={expected})"
            )

        # I1: every executed trade was compliant
        pre_cash = prev.cash + contrib
        nav_ref = pre_cash + float(prev.holdings @ prices)
        sold_notional = sum(f.quantity * f.fill_price for f in fills if f.side == "SELL")
        bought_notional = sum(f.quantity * f.fill_price for f in fills if f.side == "BUY")
        sold_today = {f.asset_id for f in fills if f.side == "SELL"}
        for f in fills:
            st.fills_checked += 1
            i = self._idx[f.asset_id]
            a = self._assets[i]
            if not tradable[i]:
                self._fail(day, account, f"filled {f.side} in suspended {a.asset_id}")
            if f.quantity <= 0 or not np.isfinite(f.quantity):
                self._fail(day, account, f"invalid fill quantity {f.quantity}")
            if f.side == "SELL":
                continue
            if a.asset_id in profile.restricted:
                self._fail(day, account, f"bought restricted {a.asset_id}")
            if a.risk_rating > profile.max_asset_risk:
                self._fail(
                    day,
                    account,
                    f"unsuitable buy {a.asset_id} rating {a.risk_rating} > {profile.max_asset_risk}",
                )
            last = self._last_sell.get((account, a.asset_id))
            if a.asset_id in sold_today or (
                last is not None and day - last < self._rules.anti_churn_days
            ):
                self._fail(
                    day,
                    account,
                    f"churn: bought {a.asset_id} back within {self._rules.anti_churn_days} days",
                )
        bought_assets = {f.asset_id for f in fills if f.side == "BUY"}
        if bought_assets:
            tol = REL_TOL * scale + ABS_TOL
            w_val = now.holdings * prices
            for aid in bought_assets:
                i = self._idx[aid]
                if w_val[i] > profile.max_asset_weight * nav_now + tol:
                    self._fail(
                        day,
                        account,
                        f"asset cap: {aid} {w_val[i] / nav_now:.6f} > {profile.max_asset_weight}",
                    )
                cls = self._assets[i].asset_class
                cv = sum(w_val[j] for j, b in enumerate(self._assets) if b.asset_class == cls)
                if cv > profile.class_cap(cls) * nav_now + tol:
                    self._fail(
                        day,
                        account,
                        f"class cap: {cls} {cv / nav_now:.6f} > {profile.class_cap(cls)}",
                    )
            if now.cash < profile.liquidity_reserve * nav_now - tol:
                self._fail(
                    day,
                    account,
                    f"liquidity reserve: cash {now.cash:.2f} < {profile.liquidity_reserve} x NAV",
                )
            limit = max(0.0, self._rules.max_daily_turnover * nav_ref - sold_notional)
            if bought_notional > limit + tol:
                self._fail(
                    day, account, f"turnover: bought {bought_notional:.2f} > allowed {limit:.2f}"
                )
        for f in fills:
            if f.side == "SELL":
                self._last_sell[(account, f.asset_id)] = day

        # Monitored conditions
        if nav_now > 0:
            w = now.holdings * prices / nav_now
            for i, a in enumerate(self._assets):
                if now.holdings[i] <= 0:
                    continue
                if w[i] > profile.max_asset_weight + 1e-9 and a.asset_id not in bought_assets:
                    st.passive_drift_account_days += 1
                    break
            if any(
                now.holdings[i] > 0
                and (a.risk_rating > profile.max_asset_risk or a.asset_id in profile.restricted)
                for i, a in enumerate(self._assets)
            ):
                st.unsuitable_holding_account_days += 1
