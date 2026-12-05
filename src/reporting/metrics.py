"""Performance metrics for the system and its two baselines.

Returns are time-weighted (TWR): r_t = (NAV_t - F_t) / NAV_{t-1} - 1, where F_t is the
day's external cash flow. That neutralises contributions/withdrawals so accounts and
baselines are comparable.

Baselines (per account, over the same active window, no costs, ignoring cash flows):
  * buy_hold:     the client's first strategic target, bought on day 1 and left to drift
  * equal_weight: equal weights over the assets the client's initial profile allows,
                  rebalanced every `ew_rebalance_days`
Note the baselines are not compliance-constrained (equal weight may break caps), which
flatters them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from src.simulation.engine import RunResult

FloatArray = npt.NDArray[np.float64]


def twr_returns(nav: FloatArray, flows: FloatArray) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Daily TWR per account [days, A] and the mask of days the account was invested."""
    prev = np.vstack([np.zeros((1, nav.shape[1])), nav[:-1]])
    active = prev > 1e-6
    r = np.zeros_like(nav)
    np.divide(nav - flows, prev, out=r, where=active)
    r = np.where(active, r - 1.0, 0.0)
    return r, active


def drifting_returns(weights: FloatArray, gross: FloatArray) -> FloatArray:
    """Buy-and-hold daily returns from start weights (cash earns 0). gross: [days, N] p_t/p_{t-1}."""
    value = np.concatenate([weights, [max(0.0, 1.0 - float(weights.sum()))]])
    out = np.zeros(gross.shape[0])
    for t in range(gross.shape[0]):
        new = value * np.concatenate([gross[t], [1.0]])
        out[t] = new.sum() / value.sum() - 1.0
        value = new
    return out


def rebalanced_returns(weights: FloatArray, gross: FloatArray, every: int) -> FloatArray:
    """Periodically rebalanced returns, fully invested. No allowed asset -> all cash -> 0."""
    out = np.zeros(gross.shape[0])
    if float(weights.sum()) <= 0:
        return out
    value = weights.copy()
    for t in range(gross.shape[0]):
        if t % every == 0:
            value = weights * value.sum() if value.sum() > 0 else weights.copy()
        new = value * gross[t]
        out[t] = new.sum() / value.sum() - 1.0
        value = new
    return out


@dataclass(frozen=True)
class Perf:
    ann_return: float
    ann_vol: float
    sharpe: float
    max_drawdown: float
    days: int

    def as_dict(self) -> dict[str, float]:
        return {
            "ann_return": self.ann_return,
            "ann_vol": self.ann_vol,
            "sharpe": self.sharpe,
            "max_drawdown": self.max_drawdown,
            "days": self.days,
        }


def perf(r: FloatArray, rf: float, ppy: int) -> Perf:
    n = len(r)
    if n < 2:
        return Perf(0.0, 0.0, 0.0, 0.0, n)
    idx = np.cumprod(1.0 + r)
    ann_ret = float(idx[-1] ** (ppy / n) - 1.0)
    vol = float(np.std(r, ddof=1) * np.sqrt(ppy))
    sharpe = float((np.mean(r) * ppy - rf) / vol) if vol > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], idx]))
    mdd = float(np.max(1.0 - np.concatenate([[1.0], idx]) / peak))
    return Perf(ann_ret, vol, sharpe, mdd, n)


def account_metrics(
    res: RunResult, rf: float, ppy: int, ew_rebalance_days: int = 21
) -> list[dict[str, Any]]:
    mk = res.market
    rows = mk.prices[mk.warmup :]
    gross = rows[1:] / rows[:-1]  # gross[t-1] = p_t / p_{t-1}, t = 1..days-1
    r_sys, active = twr_returns(res.nav, res.flows)
    out: list[dict[str, Any]] = []
    for k, spec in enumerate(res.specs):
        acc = spec.client_id
        prof = spec.profile
        act = np.flatnonzero(active[:, k])
        tgt = res.first_targets.get(acc)
        rec: dict[str, Any] = {
            "account_id": acc,
            "risk_score": prof.risk_score,
            "strategy": tgt.strategy if tgt is not None else "none",
            "initial_cash": prof.initial_cash,
            "final_nav": float(res.nav[-1, k]),
            "total_contributions": float(res.flows[:, k][res.flows[:, k] > 0].sum()),
            "total_withdrawals": float(-res.flows[:, k][res.flows[:, k] < 0].sum()),
            "total_costs": float(res.costs[:, k].sum()),
        }
        if act.size < 2 or tgt is None:
            out.append(rec | {"active_days": int(act.size)})
            continue
        start, end = int(act[0]), int(act[-1])
        rs = r_sys[start : end + 1, k]
        g = gross[start - 1 : end]  # returns for days start..end
        w0 = np.asarray(tgt.weights)
        bh = drifting_returns(w0, g)
        allowed = np.array(
            [
                a.asset_id not in prof.restricted
                and a.risk_rating <= prof.max_asset_risk
                and prof.class_cap(a.asset_class) > 0
                for a in mk.assets
            ],
            dtype=float,
        )
        ew_w = allowed / allowed.sum() if allowed.sum() > 0 else allowed
        ew = rebalanced_returns(ew_w, g, ew_rebalance_days)
        # the system's first active day is pure cost (cash -> positions at that close)
        bh[0] = 0.0
        ew[0] = 0.0
        ps, pb, pe = perf(rs, rf, ppy), perf(bh, rf, ppy), perf(ew, rf, ppy)
        avg_nav = float(np.mean(res.nav[start : end + 1, k]))
        years = len(rs) / ppy
        rec |= {
            "active_days": len(rs),
            **{f"sys_{k2}": v for k2, v in ps.as_dict().items() if k2 != "days"},
            **{f"bh_{k2}": v for k2, v in pb.as_dict().items() if k2 != "days"},
            **{f"ew_{k2}": v for k2, v in pe.as_dict().items() if k2 != "days"},
            "turnover_ann": float(res.traded[start : end + 1, k].sum() / avg_nav / years)
            if avg_nav > 0
            else 0.0,
            "tracking_error": float(np.std(rs - bh, ddof=1) * np.sqrt(ppy)),
        }
        out.append(rec)
    return out


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [k for k in rows[0] if k.startswith(("sys_", "bh_", "ew_"))] + [
        "turnover_ann",
        "tracking_error",
    ]
    agg: dict[str, Any] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r], dtype=float)
        if vals.size:
            agg[k] = {
                "median": float(np.median(vals)),
                "mean": float(np.mean(vals)),
                "p10": float(np.percentile(vals, 10)),
                "p90": float(np.percentile(vals, 90)),
            }
    return agg


def book_twr(res: RunResult) -> FloatArray:
    """Whole-book TWR index (aggregate NAV with aggregate flows)."""
    nav = res.nav.sum(axis=1, keepdims=True)
    flows = res.flows.sum(axis=1, keepdims=True)
    r, _ = twr_returns(nav, flows)
    return np.asarray(np.cumprod(1.0 + r[:, 0]), dtype=np.float64)
