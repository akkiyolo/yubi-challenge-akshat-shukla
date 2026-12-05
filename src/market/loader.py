"""External market data loader and writer.

Price CSV schema (long format, one row per date x asset):
    date,asset_id,price[,tradable]
    2024-01-02,EQ_LARGE,101.25,1
* every (date, asset) pair must be present exactly once
* price must be a finite number > 0 (also while suspended: use the last traded price)
* tradable is optional (default 1); 0 marks a suspended asset that day

Asset metadata CSV schema (optional):
    asset_id,asset_class,risk_rating
Assets without metadata fail safe: class 'unclassified', risk rating 5. No client caps
an unknown class, so the gate will never buy them.

Problems raise DataError naming the file and line. Nothing is forward-filled silently.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from pathlib import Path

import numpy as np

from src.domain import AssetMeta, DataError
from src.market.data import MarketData

UNCLASSIFIED = "unclassified"


def load_asset_meta(path: str | Path) -> dict[str, AssetMeta]:
    out: dict[str, AssetMeta] = {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        need = {"asset_id", "asset_class", "risk_rating"}
        if reader.fieldnames is None or not need <= set(reader.fieldnames):
            raise DataError(f"{path}: header must contain {sorted(need)}")
        for line, row in enumerate(reader, start=2):
            try:
                rating = int(row["risk_rating"])
            except ValueError as exc:
                raise DataError(f"{path}:{line}: bad risk_rating {row['risk_rating']!r}") from exc
            if not 1 <= rating <= 5:
                raise DataError(f"{path}:{line}: risk_rating must be 1..5")
            aid = row["asset_id"].strip()
            if aid in out:
                raise DataError(f"{path}:{line}: duplicate asset {aid}")
            out[aid] = AssetMeta(aid, row["asset_class"].strip(), rating)
    return out


def load_prices(path: str | Path, meta_path: str | Path | None, warmup: int) -> MarketData:
    p = Path(path)
    if not p.is_file():
        raise DataError(f"price file not found: {p}")
    meta = load_asset_meta(meta_path) if meta_path else {}
    cells: dict[tuple[str, str], tuple[float, bool]] = {}
    with p.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not {"date", "asset_id", "price"} <= set(reader.fieldnames):
            raise DataError(f"{p}: header must contain date,asset_id,price")
        has_tradable = "tradable" in reader.fieldnames
        for line, row in enumerate(reader, start=2):
            key = (row["date"].strip(), row["asset_id"].strip())
            try:
                dt.date.fromisoformat(key[0])
            except ValueError as exc:
                raise DataError(f"{p}:{line}: date {key[0]!r} is not ISO YYYY-MM-DD") from exc
            if key in cells:
                raise DataError(f"{p}:{line}: duplicate row for {key}")
            raw = (row["price"] or "").strip()
            try:
                price = float(raw)
            except ValueError as exc:
                raise DataError(f"{p}:{line}: price {raw!r} is not a number") from exc
            if not math.isfinite(price) or price <= 0:
                raise DataError(f"{p}:{line}: price must be finite and > 0, got {raw!r}")
            tradable = True
            if has_tradable:
                flag = (row["tradable"] or "1").strip()
                if flag not in {"0", "1"}:
                    raise DataError(f"{p}:{line}: tradable must be 0 or 1")
                tradable = flag == "1"
            cells[key] = (price, tradable)
    if not cells:
        raise DataError(f"{p}: no rows")
    dates = sorted({d for d, _ in cells})
    ids = list(dict.fromkeys(a for _, a in cells))  # first-appearance order
    prices = np.empty((len(dates), len(ids)))
    tradable_m = np.ones((len(dates), len(ids)), dtype=bool)
    for i, d in enumerate(dates):
        for j, a in enumerate(ids):
            if (d, a) not in cells:
                raise DataError(f"{p}: missing price for {a} on {d}")
            prices[i, j], tradable_m[i, j] = cells[(d, a)]
    assets = tuple(meta.get(a, AssetMeta(a, UNCLASSIFIED, 5)) for a in ids)
    if len(dates) < warmup + 2:
        raise DataError(f"{p}: {len(dates)} dates is too short for warmup={warmup} (+2 days)")
    return MarketData(
        dates=tuple(dates),
        assets=assets,
        prices=prices,
        tradable=tradable_m,
        regime=np.full(len(dates), -1, dtype=np.int8),
        warmup=warmup,
    )


def write_prices(data: MarketData, path: str | Path, meta_path: str | Path | None = None) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["date", "asset_id", "price", "tradable"])
        for i, d in enumerate(data.dates):
            for j, a in enumerate(data.assets):
                w.writerow(
                    [d, a.asset_id, repr(float(data.prices[i, j])), int(data.tradable[i, j])]
                )
    if meta_path:
        with Path(meta_path).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["asset_id", "asset_class", "risk_rating"])
            for a in data.assets:
                w.writerow([a.asset_id, a.asset_class, a.risk_rating])
