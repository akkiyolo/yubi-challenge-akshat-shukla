"""Command-line entry point.

  python -m src.cli run --seed 42 --accounts 50 --days 504 --scenario base [--prices CSV]
  python -m src.cli run-all --seed 42            # base + stress + adversarial
  python -m src.cli generate-sample --seed 42    # rewrite data/sample/*

Exit codes: 0 success, 2 invariant violation (run halted), 3 bad input data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.clients.generator import generate_clients
from src.clients.io import save_clients
from src.config import AppConfig, load_config
from src.domain import DataError
from src.invariants.checker import InvariantViolation
from src.market.loader import write_prices
from src.market.synthetic import generate_market
from src.reporting.report import write_reports
from src.simulation.runner import RunSpec, run, seeds
from src.simulation.scenarios import SCENARIOS

DEFAULT_CONFIG = Path("data/sample/config.yaml")
EXIT_INVARIANT, EXIT_DATA = 2, 3


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seed", type=int, default=42, help="master RNG seed (default 42)")
    p.add_argument("--accounts", type=int, default=50, help="number of client accounts")
    p.add_argument(
        "--days", type=int, default=None, help="simulated trading days (default: config)"
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument(
        "--prices",
        type=Path,
        default=None,
        help="external price CSV (date,asset_id,price[,tradable])",
    )
    p.add_argument(
        "--assets-meta",
        type=Path,
        default=None,
        help="asset metadata CSV (asset_id,asset_class,risk_rating)",
    )
    p.add_argument(
        "--clients", type=Path, default=None, help="client YAML; default: generate from seed"
    )
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--no-html", action="store_true", help="skip the HTML report")
    p.add_argument(
        "--ledger", action="store_true", help="also write the full event ledger as JSONL"
    )


def _run_one(
    cfg: AppConfig, cfg_text: str, args: argparse.Namespace, scenario: str, out: Path
) -> dict[str, Any]:
    spec = RunSpec(
        seed=args.seed,
        scenario=scenario,
        accounts=args.accounts,
        days=args.days,
        prices=args.prices,
        assets_meta=args.assets_meta,
        clients=args.clients,
    )
    t0 = time.perf_counter()
    res = run(cfg, spec)
    summary = write_reports(res, cfg, cfg_text, out, html_report=not args.no_html)
    if args.ledger:
        res.ledger.write_jsonl(out / "ledger.jsonl")
    g = summary["gate"]["by_status"]
    print(
        f"[{scenario:<11}] accounts={summary['accounts']} days={summary['simulated_days']} "
        f"orders={summary['gate']['orders_evaluated']} approved={g.get('APPROVED', 0)} "
        f"resized={g.get('RESIZED', 0)} rejected={g.get('REJECTED', 0)} "
        f"executed_breaches={summary['executed_breaches']} "
        f"book_twr={summary['book']['twr_total_return']:+.2%} time={time.perf_counter() - t0:.1f}s -> {out}"
    )
    return summary


def _index_html(out: Path, summaries: dict[str, dict[str, Any]]) -> None:
    rows = "".join(
        f"<tr><td><a href='{s}/index.html'>{s}</a></td><td>{v['executed_breaches']}</td>"
        f"<td>{v['gate']['orders_evaluated']}</td><td>{v['gate']['by_status'].get('RESIZED', 0)}</td>"
        f"<td>{v['gate']['by_status'].get('REJECTED', 0)}</td><td>{v['book']['twr_total_return'] * 100:.2f}%</td></tr>"
        for s, v in summaries.items()
    )
    (out / "index.html").write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>APMS reports</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:800px;margin:24px auto}"
        "td,th{padding:4px 10px;border-bottom:1px solid #e6e6e6;text-align:right}td:first-child,th:first-child{text-align:left}</style>"
        "</head><body><h1>Autonomous Portfolio Management System</h1><table><tr><th>scenario</th><th>executed breaches</th>"
        f"<th>orders</th><th>resized</th><th>rejected</th><th>book TWR</th></tr>{rows}</table></body></html>",
        encoding="utf-8",
        newline="\n",
    )


def cmd_run(args: argparse.Namespace) -> int:
    cfg_text = args.config.read_text(encoding="utf-8")
    cfg = load_config(args.config)
    _run_one(cfg, cfg_text, args, args.scenario, args.out / args.scenario)
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    cfg_text = args.config.read_text(encoding="utf-8")
    cfg = load_config(args.config)
    t0 = time.perf_counter()
    summaries = {s: _run_one(cfg, cfg_text, args, s, args.out / s) for s in SCENARIOS}
    combined = {
        "seed": args.seed,
        "scenarios": summaries,
        "executed_breaches_total": sum(v["executed_breaches"] for v in summaries.values()),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    _index_html(args.out, summaries)
    print(
        f"all scenarios done in {time.perf_counter() - t0:.1f}s; executed_breaches_total={combined['executed_breaches_total']}"
    )
    return 0


def cmd_generate_sample(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    rngs = seeds(args.seed)
    market = generate_market(
        cfg.market, cfg.simulation, cfg.scenario("base"), rngs["market"], days=args.days
    )
    excludable = [a.asset_id for a in market.assets if a.asset_class not in cfg.market.cash_classes]
    specs = generate_clients(
        cfg.clients,
        args.accounts,
        market.sim_days,
        list(market.asset_ids),
        excludable,
        rngs["clients"],
    )
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    save_clients(specs, out / "clients.yaml")
    write_prices(market, out / "prices.csv", out / "assets.csv")
    print(
        f"wrote {out / 'clients.yaml'} ({len(specs)} clients), {out / 'prices.csv'}, {out / 'assets.csv'}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.cli",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="run one scenario")
    _common(p_run)
    p_run.add_argument("--scenario", choices=SCENARIOS, default="base")
    p_run.set_defaults(fn=cmd_run)
    p_all = sub.add_parser("run-all", help="run base, stress and adversarial")
    _common(p_all)
    p_all.set_defaults(fn=cmd_run_all)
    p_gen = sub.add_parser("generate-sample", help="regenerate the sample input files")
    _common(p_gen)
    p_gen.add_argument("--out-dir", type=Path, default=Path("data/sample"))
    p_gen.set_defaults(fn=cmd_generate_sample)
    args = ap.parse_args(argv)
    np.seterr(all="raise", under="ignore")
    try:
        return int(args.fn(args))
    except InvariantViolation as exc:
        print(f"HALTED: {exc}", file=sys.stderr)
        return EXIT_INVARIANT
    except DataError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return EXIT_DATA


if __name__ == "__main__":
    sys.exit(main())
