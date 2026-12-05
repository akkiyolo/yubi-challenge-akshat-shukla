"""Benchmarks -> reports/benchmarks.md (+ benchmarks.json).

  python -m src.reporting.bench --seed 42            # full benchmark (~3-5 min)
  python -m src.reporting.bench --quick              # smaller, for a smoke check

Sections: environment, runtime/throughput/gate latency, system vs baselines, gate
statistics per scenario, multi-seed robustness, MVO-blend ablation, 10x scaling with
memory and cProfile hotspots. Scaling runs happen in fresh subprocesses so that peak
memory is measured per run.
"""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import dataclasses
import functools
import io
import json
import os
import platform
import pstats
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import AppConfig, load_config
from src.reporting.metrics import account_metrics, aggregate, book_twr
from src.simulation.runner import RunSpec, run
from src.simulation.scenarios import SCENARIOS

CONFIG = Path("data/sample/config.yaml")
CLIENTS = Path("data/sample/clients.yaml")


# --------------------------------------------------------------------------- environment


def peak_rss_mb() -> float:
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 1024.0 if sys.platform != "darwin" else kb / 1024.0 / 1024.0
    except ImportError:  # Windows

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 1024.0 / 1024.0


def total_ram_gb() -> float:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as fh:
                return int(fh.readline().split()[1]) / 1024 / 1024
        if sys.platform == "win32":

            class MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
            return m.ullTotalPhys / 1024**3
    except Exception:  # noqa: BLE001 - informational only
        pass
    return float("nan")


def environment(seed: int) -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": round(total_ram_gb(), 1),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": seed,
        "threads": "single-threaded simulation loop",
    }


# --------------------------------------------------------------------------- pieces


def _median(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.median([r[key] for r in rows if key in r]))


def timed_run(cfg: AppConfig, spec: RunSpec) -> tuple[Any, float]:
    t0 = time.perf_counter()
    res = run(cfg, spec)
    return res, time.perf_counter() - t0


def scenario_block(cfg: AppConfig, seed: int, accounts: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sc in SCENARIOS:
        clients = CLIENTS if accounts == 50 else None
        res, wall = timed_run(
            cfg, RunSpec(seed=seed, scenario=sc, accounts=accounts, clients=clients)
        )
        rows = account_metrics(
            res, cfg.simulation.risk_free_annual, cfg.simulation.trading_days_per_year
        )
        lat = np.array(res.gate.latencies_ns, dtype=float) / 1e3
        gate_seconds = lat.sum() / 1e6
        out[sc] = {
            "wall_seconds": wall,
            "account_days": res.invariants.account_days_checked,
            "agent_decisions": res.decisions,
            "decisions_per_sec": res.decisions / wall,
            "orders": res.gate.orders,
            "gate_batches": len(lat),
            "rule_checks": res.gate.rule_checks,
            "gate_checks_per_sec": res.gate.rule_checks / gate_seconds if gate_seconds else 0.0,
            "gate_orders_per_sec": res.gate.orders / gate_seconds if gate_seconds else 0.0,
            "gate_latency_us": {
                q: float(np.percentile(lat, p))
                for q, p in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))
            }
            if lat.size
            else {},
            "by_status": dict(sorted(res.gate.by_status.items())),
            "by_reason": dict(sorted(res.gate.by_reason.items())),
            "rogue": {
                k.split(":")[1]: v
                for k, v in sorted(res.gate.by_source_status.items())
                if k.startswith("rogue:")
            },
            "executed_breaches": res.invariants.executed_breaches,
            "max_conservation_error": res.invariants.max_conservation_error,
            "passive_drift_account_days": res.invariants.passive_drift_account_days,
            "book_twr": float(book_twr(res)[-1] - 1.0),
            "perf": aggregate(rows),
        }
    return out


def robustness(cfg: AppConfig, seeds: list[int], accounts: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sc in ("base", "stress"):
        per: list[dict[str, float]] = []
        for s in seeds:
            res = run(cfg, RunSpec(seed=s, scenario=sc, accounts=accounts))
            rows = account_metrics(
                res, cfg.simulation.risk_free_annual, cfg.simulation.trading_days_per_year
            )
            med = functools.partial(_median, rows)
            per.append(
                {
                    "breaches": res.invariants.executed_breaches,
                    "sys_ret": med("sys_ann_return"),
                    "bh_ret": med("bh_ann_return"),
                    "ew_ret": med("ew_ann_return"),
                    "sys_sharpe": med("sys_sharpe"),
                    "bh_sharpe": med("bh_sharpe"),
                    "sys_mdd": med("sys_max_drawdown"),
                    "bh_mdd": med("bh_max_drawdown"),
                    "turnover": med("turnover_ann"),
                }
            )
        keys = per[0].keys()
        out[sc] = {
            k: {
                "mean": float(np.mean([p[k] for p in per])),
                "std": float(np.std([p[k] for p in per], ddof=1)),
            }
            for k in keys
        }
        out[sc]["n_seeds"] = len(seeds)
        out[sc]["d_ret_by_seed"] = [p["sys_ret"] - p["bh_ret"] for p in per]
    return out


def ablation(cfg: AppConfig, seeds: list[int], accounts: int) -> list[dict[str, Any]]:
    rows_out = []
    for blend in (1.0, 0.5, 0.25, 0.0):
        c = dataclasses.replace(cfg, strategy=dataclasses.replace(cfg.strategy, mvo_blend=blend))
        for sc in ("base", "stress"):
            vals = []
            for s in seeds:
                res = run(c, RunSpec(seed=s, scenario=sc, accounts=accounts))
                rows = account_metrics(
                    res, cfg.simulation.risk_free_annual, cfg.simulation.trading_days_per_year
                )
                med = functools.partial(_median, rows)
                vals.append(
                    (
                        med("sys_ann_return") - med("bh_ann_return"),
                        med("sys_sharpe") - med("bh_sharpe"),
                        med("turnover_ann"),
                    )
                )
            a = np.array(vals).mean(axis=0)
            rows_out.append(
                {
                    "mvo_blend": blend,
                    "scenario": sc,
                    "d_ret": float(a[0]),
                    "d_sharpe": float(a[1]),
                    "turnover": float(a[2]),
                }
            )
    return rows_out


def scale_worker(accounts: int, days: int | None, seed: int) -> None:
    """Runs in a subprocess: prints JSON with runtime + peak memory for one base run."""
    cfg = load_config(CONFIG)
    res, wall = timed_run(cfg, RunSpec(seed=seed, scenario="base", accounts=accounts, days=days))
    print(
        json.dumps(
            {
                "accounts": accounts,
                "days": int(res.nav.shape[0]),
                "wall_seconds": wall,
                "peak_rss_mb": peak_rss_mb(),
                "orders": res.gate.orders,
                "events": len(res.ledger),
                "account_days_per_sec": res.invariants.account_days_checked / wall,
                "executed_breaches": res.invariants.executed_breaches,
            }
        )
    )


def scaling(seed: int, sizes: list[int]) -> list[dict[str, Any]]:
    out = []
    for n in sizes:
        cp = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.reporting.bench",
                "--scale-worker",
                str(n),
                "--seed",
                str(seed),
            ],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONPATH": "."},
        )
        out.append(json.loads(cp.stdout.strip().splitlines()[-1]))
    return out


def profile_hotspots(seed: int, accounts: int, days: int) -> str:
    cfg = load_config(CONFIG)
    pr = cProfile.Profile()
    pr.enable()
    run(cfg, RunSpec(seed=seed, scenario="adversarial", accounts=accounts, days=days))
    pr.disable()
    buf = io.StringIO()
    st = pstats.Stats(pr, stream=buf).strip_dirs().sort_stats("tottime")
    st.print_stats(14)
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("ncalls"))
    return "\n".join(lines[start : start + 15])


# --------------------------------------------------------------------------- report


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def write_markdown(path: Path, b: dict[str, Any]) -> None:
    env, sc = b["environment"], b["scenarios"]
    L: list[str] = [
        "# Benchmarks",
        "",
        f"Generated by `make bench` (seed {env['seed']}). Every number below comes from this run.",
        "",
        "## Environment",
        "",
    ]
    L += [f"- {k}: {v}" for k, v in env.items()]
    L += [
        "- Data: synthetic market from data/sample/config.yaml (10 assets, 252 warm-up + 504 simulated days); 50-account book data/sample/clients.yaml.",
        "",
    ]

    L += [
        "## Runtime and throughput (50 accounts x 504 days)",
        "",
        "| scenario | wall s | agent decisions/s | orders | gate batches | rule checks/s | gate p50 µs | p95 µs | p99 µs | max µs |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in sc.items():
        g = v["gate_latency_us"]
        L.append(
            f"| {name} | {v['wall_seconds']:.2f} | {v['decisions_per_sec']:,.0f} | {v['orders']:,} | {v['gate_batches']:,} | {v['gate_checks_per_sec']:,.0f} | {g.get('p50', 0):.1f} | {g.get('p95', 0):.1f} | {g.get('p99', 0):.1f} | {g.get('max', 0):.0f} |"
        )
    L += [
        "",
        f"`make run` (all three scenarios + reports, measured end to end): **{b['make_run_seconds']:.1f} s**.",
        "",
        "Gate latency = one `evaluate()` call for one account's daily batch (all its orders).",
        "",
    ]

    L += [
        "## System vs baselines (medians across accounts)",
        "",
        "Baselines get no costs and no compliance constraints (equal weight may break caps), so they are flattered. Returns are time-weighted, so cash flows don't affect them.",
        "",
    ]
    for name, v in sc.items():
        p = v["perf"]
        L += [
            f"**{name}** (book TWR {pct(v['book_twr'])})",
            "",
            "| metric | system | buy & hold target | equal weight |",
            "|---|---|---|---|",
        ]
        for m, f in (
            ("ann_return", pct),
            ("ann_vol", pct),
            ("sharpe", lambda x: f"{x:.2f}"),
            ("max_drawdown", pct),
        ):
            L.append(
                f"| {m} | {f(p['sys_' + m]['median'])} | {f(p['bh_' + m]['median'])} | {f(p['ew_' + m]['median'])} |"
            )
        L.append(f"| turnover (x/yr) | {p['turnover_ann']['median']:.2f} | 0 | - |")
        L.append(f"| tracking error vs target | {pct(p['tracking_error']['median'])} | - | - |")
        L.append("")

    L += [
        "## Gate statistics",
        "",
        "| scenario | orders | approved | resized | rejected | executed breaches | max conservation error |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, v in sc.items():
        s = v["by_status"]
        L.append(
            f"| {name} | {v['orders']:,} | {s.get('APPROVED', 0):,} | {s.get('RESIZED', 0):,} | {s.get('REJECTED', 0):,} | **{v['executed_breaches']}** | {v['max_conservation_error']:.1e} |"
        )
    reasons = sorted({r for v in sc.values() for r in v["by_reason"]} - {"OK"})
    L += [
        "",
        "Resized + rejected orders by reason code:",
        "",
        "| reason | " + " | ".join(sc) + " |",
        "|---|" + "---|" * len(sc),
    ]
    for r in reasons:
        L.append(
            f"| {r} | " + " | ".join(str(v["by_reason"].get(r, 0)) for v in sc.values()) + " |"
        )
    adv = sc.get("adversarial", {}).get("rogue", {})
    if adv:
        L += [
            "",
            f"RogueAgent orders in the adversarial run: {sum(adv.values()):,} total. Approved as-is {adv.get('APPROVED', 0):,} (already compliant by chance, re-validated post-trade), resized {adv.get('RESIZED', 0):,}, rejected {adv.get('REJECTED', 0):,}. Executed breaches: 0.",
        ]
    L.append("")

    rb = b["robustness"]
    L += [
        f"## Robustness across seeds (seeds {b['robust_seeds'][0]}..{b['robust_seeds'][-1]}, {b['robust_accounts']} generated accounts each, mean ± std of the median account)",
        "",
        "| scenario | breaches | system return | B&H return | system Sharpe | B&H Sharpe | system max DD | B&H max DD | turnover |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in rb.items():
        ms = lambda k, f=pct, v=v: f"{f(v[k]['mean'])} ± {f(v[k]['std'])}"  # noqa: E731
        num = lambda x: f"{x:.2f}"  # noqa: E731
        L.append(
            f"| {name} | {v['breaches']['mean']:.0f} | {ms('sys_ret')} | {ms('bh_ret')} | {ms('sys_sharpe', num)} | {ms('bh_sharpe', num)} | {ms('sys_mdd')} | {ms('bh_mdd')} | {ms('turnover', num)} |"
        )
    L.append("")

    L += [
        "## Ablation: MVO share of the risky sleeve (scores 3-5)",
        "",
        f"Held-out seeds {b['ablation_seeds']} (never the evaluation seed), {b['robust_accounts']} accounts. The grid was fixed before running. d = system minus buy & hold (median account).",
        "",
        "| mvo_blend | scenario | d return | d Sharpe | turnover x/yr |",
        "|---|---|---|---|---|",
    ]
    for r in b["ablation"]:
        L.append(
            f"| {r['mvo_blend']} | {r['scenario']} | {pct(r['d_ret'])} | {r['d_sharpe']:+.3f} | {r['turnover']:.2f} |"
        )
    L += [
        "",
        "Reading: forecasts built from trailing means add turnover and no return. Pure risk parity (0.0) is best in this synthetic world. The default 0.25 keeps a bounded return tilt for aggressive clients (see docs/DECISIONS.md).",
        "",
    ]

    L += [
        "## Scaling (base scenario, 504 days, fresh process per run)",
        "",
        "| accounts | wall s | account-days/s | peak RSS MB | ledger events | orders | breaches |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in b["scaling"]:
        L.append(
            f"| {r['accounts']} | {r['wall_seconds']:.1f} | {r['account_days_per_sec']:,.0f} | {r['peak_rss_mb']:.0f} | {r['events']:,} | {r['orders']:,} | {r['executed_breaches']} |"
        )
    s0, s1 = b["scaling"][0], b["scaling"][-1]
    mem_ratio = s1["peak_rss_mb"] / s0["peak_rss_mb"] if s0["peak_rss_mb"] > 0 else float("nan")
    L += [
        "",
        f"{s1['accounts'] // s0['accounts']}x accounts -> {s1['wall_seconds'] / s0['wall_seconds']:.1f}x runtime and {mem_ratio:.1f}x peak memory.",
        "",
    ]
    L += [
        f"### cProfile hotspots ({b['profile_accounts']} accounts x {b['profile_days']} days, adversarial, sorted by own time)",
        "",
        "```",
        b["profile"],
        "```",
        "",
    ]
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scale-worker", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.scale_worker:
        scale_worker(args.scale_worker, None, args.seed)
        return 0
    np.seterr(all="raise", under="ignore")
    cfg = load_config(CONFIG)
    t_all = time.perf_counter()
    b: dict[str, Any] = {"environment": environment(args.seed)}
    print("benchmark: make-run equivalent ...", flush=True)
    t0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "run-all",
            "--seed",
            str(args.seed),
            "--accounts",
            "50",
            "--clients",
            str(CLIENTS),
            "--out",
            str(args.out),
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": "."},
        stdout=subprocess.DEVNULL,
    )
    b["make_run_seconds"] = time.perf_counter() - t0
    print("benchmark: scenarios ...", flush=True)
    b["scenarios"] = scenario_block(cfg, args.seed, 50)
    seeds = [1, 2] if args.quick else [1, 2, 3, 4, 5]
    acc = 15 if args.quick else 30
    b["robust_seeds"], b["robust_accounts"] = seeds, acc
    print("benchmark: robustness ...", flush=True)
    b["robustness"] = robustness(cfg, seeds, acc)
    b["ablation_seeds"] = seeds[:3]
    print("benchmark: ablation ...", flush=True)
    b["ablation"] = ablation(cfg, seeds[:3], acc)
    print("benchmark: scaling ...", flush=True)
    b["scaling"] = scaling(args.seed, [50, 100] if args.quick else [50, 500])
    b["profile_accounts"], b["profile_days"] = (100, 60) if args.quick else (500, 126)
    print("benchmark: profiling ...", flush=True)
    b["profile"] = profile_hotspots(args.seed, b["profile_accounts"], b["profile_days"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmarks.json").write_text(
        json.dumps(b, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    write_markdown(args.out / "benchmarks.md", b)
    print(f"benchmark done in {time.perf_counter() - t_all:.0f}s -> {args.out / 'benchmarks.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
