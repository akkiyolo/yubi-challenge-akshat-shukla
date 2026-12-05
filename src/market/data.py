"""Market data container. Immutable after construction and validated loudly."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.domain import AssetMeta, DataError

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class MarketData:
    """Full price history: `warmup` history-only rows followed by the simulated days.

    Simulated day d corresponds to row `warmup + d`.
    """

    dates: tuple[str, ...]
    assets: tuple[AssetMeta, ...]
    prices: FloatArray  # [T, N] close prices, strictly positive
    tradable: BoolArray  # [T, N] False while an asset is suspended
    regime: npt.NDArray[np.int8]  # [T] 0 calm, 1 stress, -1 unknown (external data)
    warmup: int

    def __post_init__(self) -> None:
        t, n = self.prices.shape
        if n == 0 or t == 0:
            raise DataError("market data is empty")
        if len(self.assets) != n or len(self.dates) != t:
            raise DataError("market data: assets/dates do not match the price matrix shape")
        if self.tradable.shape != (t, n) or self.regime.shape != (t,):
            raise DataError("market data: tradable/regime shape mismatch")
        bad = ~np.isfinite(self.prices) | (self.prices <= 0)
        if bad.any():
            r, c = np.argwhere(bad)[0]
            raise DataError(
                f"invalid price {self.prices[r, c]!r} for {self.assets[c].asset_id} on {self.dates[r]}"
            )
        ids = [a.asset_id for a in self.assets]
        if len(set(ids)) != len(ids):
            raise DataError("duplicate asset ids")
        if not 0 <= self.warmup < t - 1:
            raise DataError(f"warmup {self.warmup} leaves no simulated days (rows={t})")
        for arr in (self.prices, self.tradable, self.regime):
            arr.setflags(write=False)

    @property
    def n_assets(self) -> int:
        return len(self.assets)

    @property
    def sim_days(self) -> int:
        return len(self.dates) - self.warmup

    @property
    def asset_ids(self) -> tuple[str, ...]:
        return tuple(a.asset_id for a in self.assets)

    def row(self, day: int) -> int:
        """Row index of simulated day `day`."""
        if not 0 <= day < self.sim_days:
            raise IndexError(f"simulated day {day} out of range [0, {self.sim_days})")
        return self.warmup + day

    def truncated(self, sim_days: int) -> MarketData:
        """Same data restricted to the first `sim_days` simulated days."""
        if sim_days >= self.sim_days:
            return self
        end = self.warmup + sim_days
        return MarketData(
            dates=self.dates[:end],
            assets=self.assets,
            prices=self.prices[:end].copy(),
            tradable=self.tradable[:end].copy(),
            regime=self.regime[:end].copy(),
            warmup=self.warmup,
        )
