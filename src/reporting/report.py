"""Writes reports/<scenario>/: summary.json, accounts.csv, gate_decisions.csv, index.html.

summary.json holds only deterministic content (no timings, no paths, no timestamps), so
two runs with the same seed and inputs produce byte-identical files.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import AppConfig  # noqa: E402
from src.ledger.events import GateDecisionEvent  # noqa: E402
from src.reporting.metrics import (  # noqa: E402
    account_metrics,
    aggregate,
    book_twr,
    drifting_returns,
    rebalanced_returns,
)
from src.simulation.engine import RunResult  # noqa: E402

# Validated categorical palette (dataviz reference instance), fixed slot order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _round(x: Any, nd: int = 12) -> Any:
    """Round floats to `nd` significant figures so last-bit differences between
    platforms (summation order, libm) do not change the output bytes."""
    if isinstance(x, float):
        return float(f"{x:.{nd}g}") if np.isfinite(x) else str(x)
    if isinstance(x, dict):
        return {str(k): _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    if isinstance(x, (np.floating,)):
        return _round(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def build_summary(
    res: RunResult, cfg: AppConfig, config_text: str, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    g, inv = res.gate, res.invariants
    rogue = {k.split(":", 1)[1]: v for k, v in g.by_source_status.items() if k.startswith("rogue:")}
    rogue_reasons: dict[str, int] = {}
    for ev in res.ledger:
        if isinstance(ev, GateDecisionEvent) and ev.source == "rogue":
            rogue_reasons[ev.reason] = rogue_reasons.get(ev.reason, 0) + 1
    tw = book_twr(res)
    nav_tot = res.nav.sum(axis=1)
    return _round(
        {
            "scenario": res.scenario,
            "seed": res.seed,
            "accounts": len(res.specs),
            "simulated_days": int(res.nav.shape[0]),
            "first_date": res.market.dates[res.market.warmup],
            "last_date": res.market.dates[-1],
            "config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
            "executed_breaches": inv.executed_breaches,
            "invariants": {
                "account_days_checked": inv.account_days_checked,
                "fills_checked": inv.fills_checked,
                # exact value is float noise (differs across CPUs); its magnitude is stable
                "max_conservation_rel_error_log10_ceil": int(
                    np.ceil(np.log10(max(inv.max_conservation_error, 1e-300)))
                ),
                "conservation_within_1e-8": bool(inv.max_conservation_error <= 1e-8),
                "min_cash": inv.min_cash,
                "passive_cap_drift_account_days": inv.passive_drift_account_days,
                "unsuitable_holding_account_days": inv.unsuitable_holding_account_days,
            },
            "gate": {
                "proposals": g.proposals,
                "orders_evaluated": g.orders,
                "rule_checks": g.rule_checks,
                "by_status": dict(sorted(g.by_status.items())),
                "by_reason": dict(sorted(g.by_reason.items())),
                "rogue_orders": dict(sorted(rogue.items())),
                "rogue_by_reason": dict(sorted(rogue_reasons.items())),
            },
            "book": {
                "aum_start": float(nav_tot[0]),
                "aum_end": float(nav_tot[-1]),
                "twr_total_return": float(tw[-1] - 1.0),
                "total_costs": float(res.costs.sum()),
                "total_traded": float(res.traded.sum()),
                "contributions": float(res.flows[res.flows > 0].sum()),
                "withdrawals": float(-res.flows[res.flows < 0].sum()),
            },
            "agents": {
                "decisions": res.decisions,
                "target_recomputations": res.target_recomputations,
            },
            "performance_across_accounts": aggregate(rows),
        }
    )


def _png(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax: Any, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)


def _plots(res: RunResult, rows: list[dict[str, Any]]) -> dict[str, str]:
    mk = res.market
    days = res.nav.shape[0]
    x = np.arange(days)
    out: dict[str, str] = {}
    prices = mk.prices[mk.warmup :]
    gross = prices[1:] / prices[:-1]

    # 1. book value index vs baselines (initial-cash weighted baseline indices)
    w_cash = np.array([s.profile.initial_cash for s in res.specs])
    bh_idx = np.zeros(days)
    ew_idx = np.zeros(days)
    for k, s in enumerate(res.specs):
        t = res.first_targets.get(s.client_id)
        if t is None:
            continue
        r_bh = np.concatenate([[0.0, 0.0], drifting_returns(np.asarray(t.weights), gross[1:])])
        prof = s.profile
        allowed = np.array(
            [
                a.asset_id not in prof.restricted
                and a.risk_rating <= prof.max_asset_risk
                and prof.class_cap(a.asset_class) > 0
                for a in mk.assets
            ],
            dtype=float,
        )
        ew_w = allowed / max(allowed.sum(), 1.0)
        r_ew = np.concatenate([[0.0, 0.0], rebalanced_returns(ew_w, gross[1:], 21)])
        bh_idx += w_cash[k] * np.cumprod(1 + r_bh[:days])
        ew_idx += w_cash[k] * np.cumprod(1 + r_ew[:days])
    bh_idx /= w_cash.sum()
    ew_idx /= w_cash.sum()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(x, book_twr(res), color=SERIES[0], lw=2, label="System (book TWR)")
    ax.plot(x, bh_idx, color=SERIES[1], lw=2, label="Buy & hold strategic target")
    ax.plot(x, ew_idx, color=SERIES[2], lw=2, label="Naive equal weight")
    stress = np.flatnonzero(mk.regime[mk.warmup :] == 1)
    if stress.size:
        ax.fill_between(
            x,
            0,
            1,
            where=mk.regime[mk.warmup :] == 1,
            transform=ax.get_xaxis_transform(),
            color="#999999",
            alpha=0.12,
            lw=0,
            label="Stress regime",
        )
    _style(ax, "Growth of 1 (time-weighted, net of costs for the system)", "index")
    ax.set_xlabel("simulated trading day", color=TEXT2)
    ax.legend(frameon=False, fontsize=8)
    out["value"] = _png(fig)

    # 2. allocation over time (aggregate, by asset class)
    cv = res.class_values
    tot = cv.sum(axis=1, keepdims=True)
    share = np.divide(cv, tot, out=np.zeros_like(cv), where=tot > 0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.stackplot(
        x,
        share.T,
        labels=res.class_names,
        colors=SERIES[: share.shape[1]],
        edgecolor="white",
        linewidth=0.3,
    )
    _style(ax, "Aggregate allocation by asset class", "share of AUM")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    out["alloc"] = _png(fig)

    # 3. drawdowns: per-account max drawdown, system vs buy & hold
    sys_dd = [r["sys_max_drawdown"] for r in rows if "sys_max_drawdown" in r]
    bh_dd = [r["bh_max_drawdown"] for r in rows if "bh_max_drawdown" in r]
    tol = [
        s.profile.max_drawdown
        for s, r in zip(res.specs, rows, strict=True)
        if "sys_max_drawdown" in r
    ]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xi = np.arange(len(sys_dd))
    ax.bar(xi - 0.2, sys_dd, width=0.4, color=SERIES[0], label="System")
    ax.bar(xi + 0.2, bh_dd, width=0.4, color=SERIES[1], label="Buy & hold")
    ax.scatter(xi, tol, marker="_", s=80, color=TEXT, label="Client tolerance", zorder=3)
    _style(ax, "Max drawdown per account vs client tolerance", "max drawdown")
    ax.set_xlabel("account (in book order)", color=TEXT2)
    ax.legend(frameon=False, fontsize=8)
    out["dd"] = _png(fig)

    # 4. gate activity by reason (non-OK)
    reasons = {
        k: v for k, v in sorted(res.gate.by_reason.items(), key=lambda kv: kv[1]) if k != "OK"
    }
    fig, ax = plt.subplots(figsize=(9, max(2.0, 0.32 * len(reasons) + 1)))
    if reasons:
        ax.barh(list(reasons), list(reasons.values()), color=SERIES[6])
        for i, v in enumerate(reasons.values()):
            ax.text(v, i, f" {v}", va="center", fontsize=8, color=TEXT)
    else:
        ax.text(
            0.5,
            0.5,
            "no resized or rejected orders",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=TEXT2,
        )
    _style(ax, "Gate interventions by reason code (resized + rejected orders)")
    out["gate"] = _png(fig)
    return out


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:,.4f}" if abs(v) < 100 else f"{v:,.0f}"
        return html.escape(str(v))

    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join(
        "<tr>" + "".join(f"<td>{fmt(r.get(c, ''))}</td>" for c in cols) + "</tr>" for r in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_html(
    path: Path, res: RunResult, summary: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    imgs = _plots(res, rows)
    perf = summary["performance_across_accounts"]
    perf_rows = [
        {
            "metric": m,
            "system": perf.get(f"sys_{m}", {}).get("median", ""),
            "buy_hold": perf.get(f"bh_{m}", {}).get("median", ""),
            "equal_weight": perf.get(f"ew_{m}", {}).get("median", ""),
        }
        for m in ("ann_return", "ann_vol", "sharpe", "max_drawdown")
    ]
    gate_rows = [
        {"status / reason": k, "count": v}
        for k, v in {**summary["gate"]["by_status"], **summary["gate"]["by_reason"]}.items()
    ]
    acct_cols = [
        "account_id",
        "risk_score",
        "strategy",
        "final_nav",
        "sys_ann_return",
        "sys_ann_vol",
        "sys_sharpe",
        "sys_max_drawdown",
        "bh_ann_return",
        "tracking_error",
        "turnover_ann",
    ]
    ok = summary["executed_breaches"] == 0
    badge = f"<span class='{'ok' if ok else 'bad'}'>executed_breaches = {summary['executed_breaches']}</span>"
    inv = summary["invariants"]
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>APMS report: {html.escape(res.scenario)}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:{TEXT};max-width:1000px;margin:24px auto;padding:0 16px;line-height:1.45}}
h1{{font-size:22px;margin-bottom:4px}} h2{{font-size:16px;margin-top:28px;border-bottom:1px solid {GRID};padding-bottom:4px}}
.muted{{color:{TEXT2};font-size:13px}} .tiles{{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}}
.tile{{border:1px solid {GRID};border-radius:8px;padding:10px 14px;min-width:150px}} .tile b{{display:block;font-size:20px}}
.ok{{color:#006b12;font-weight:600}} .bad{{color:#b00020;font-weight:600}}
table{{border-collapse:collapse;font-size:12px;width:100%;margin:8px 0}} th,td{{border-bottom:1px solid {GRID};padding:4px 6px;text-align:right}}
th:first-child,td:first-child{{text-align:left}} img{{max-width:100%}} details{{margin:8px 0}}
</style></head><body>
<h1>Autonomous Portfolio Management System: {html.escape(res.scenario)} scenario</h1>
<div class="muted">seed {res.seed} · {summary["accounts"]} accounts · {summary["simulated_days"]} trading days ({summary["first_date"]} → {summary["last_date"]}) · {badge}</div>
<div class="tiles">
<div class="tile">Executed breaches<b class="{"ok" if ok else "bad"}">{summary["executed_breaches"]}</b></div>
<div class="tile">Orders through the gate<b>{summary["gate"]["orders_evaluated"]:,}</b></div>
<div class="tile">Account-days re-validated<b>{inv["account_days_checked"]:,}</b></div>
<div class="tile">Book TWR<b>{summary["book"]["twr_total_return"] * 100:.2f}%</b></div>
<div class="tile">AUM end (INR)<b>{summary["book"]["aum_end"]:,.0f}</b></div>
</div>
<h2>Portfolio value vs benchmarks</h2><img alt="value index" src="data:image/png;base64,{imgs["value"]}">
<p class="muted">Medians across accounts (table view):</p>{_table(perf_rows, ["metric", "system", "buy_hold", "equal_weight"])}
<h2>Allocation over time</h2><img alt="allocation" src="data:image/png;base64,{imgs["alloc"]}">
<h2>Drawdowns</h2><img alt="drawdowns" src="data:image/png;base64,{imgs["dd"]}">
<h2>Compliance gate activity</h2><img alt="gate" src="data:image/png;base64,{imgs["gate"]}">
{_table(gate_rows, ["status / reason", "count"])}
<p class="muted">Every decision is logged with its reason code in gate_decisions.csv. Max conservation error
{res.invariants.max_conservation_error:.2e}; passive cap-drift account-days {inv["passive_cap_drift_account_days"]}
(price moves, cured by the next rebalance); unsuitable-holding account-days {inv["unsuitable_holding_account_days"]}
(after a profile downgrade, until sold or while suspended).</p>
<h2>Accounts</h2><details open><summary>Per-account metrics</summary>{_table(rows, acct_cols)}</details>
</body></html>"""
    path.write_text(doc, encoding="utf-8", newline="\n")


def write_reports(
    res: RunResult, cfg: AppConfig, config_text: str, out_dir: Path, html_report: bool = True
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = account_metrics(
        res, cfg.simulation.risk_free_annual, cfg.simulation.trading_days_per_year
    )
    summary = build_summary(res, cfg, config_text, rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    cols = sorted({k for r in rows for k in r}, key=lambda c: (c != "account_id", c))
    with (out_dir / "accounts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(_round(r, 10))
    with (out_dir / "gate_decisions.csv").open("w", newline="", encoding="utf-8") as fh:
        w2 = csv.writer(fh, lineterminator="\n")
        w2.writerow(
            [
                "day",
                "account_id",
                "source",
                "asset_id",
                "side",
                "requested_qty",
                "approved_qty",
                "status",
                "reason",
            ]
        )
        for ev in res.ledger:
            if isinstance(ev, GateDecisionEvent):
                w2.writerow(
                    [
                        ev.day,
                        ev.account_id,
                        ev.source,
                        ev.asset_id,
                        ev.side,
                        ev.requested_qty,
                        ev.approved_qty,
                        ev.status,
                        ev.reason,
                    ]
                )
    if html_report:
        write_html(out_dir / "index.html", res, summary, rows)
    return summary
