"""Read-only windows onto market data.

`MarketView` is the ONLY object agents receive. It holds a *copy* of the rows up to and
including day t, so data after t does not exist inside it: look-ahead is impossible by
construction (there is no reference to the full array to reach through, not even via
numpy's `.base`).

`MarketSnapshot` is what the gate and executor see on day t: today's prices and
tradability, nothing else.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from src.domain import AssetMeta
from src.market.data import BoolArray, FloatArray, MarketData


class MarketView:
    __slots__ = ("_t", "_prices", "_tradable", "_assets", "_index")

    def __init__(self, data: MarketData, day: int) -> None:
        end = data.row(day) + 1
        self._t = day
        self._prices: FloatArray = np.array(data.prices[:end], dtype=np.float64, copy=True)
        self._tradable: BoolArray = np.array(data.tradable[:end], dtype=np.bool_, copy=True)
        self._prices.setflags(write=False)
        self._tradable.setflags(write=False)
        self._assets = data.assets
        self._index: Mapping[str, int] = MappingProxyType(
            {a.asset_id: i for i, a in enumerate(data.assets)}
        )

    @property
    def day(self) -> int:
        return self._t

    @property
    def assets(self) -> tuple[AssetMeta, ...]:
        return self._assets

    @property
    def index(self) -> Mapping[str, int]:
        return self._index

    @property
    def n_rows(self) -> int:
        return int(self._prices.shape[0])

    def prices(self) -> FloatArray:
        """All observed prices up to and including today, shape [rows, N]."""
        return self._prices

    def last_prices(self) -> FloatArray:
        out: FloatArray = self._prices[-1]
        return out

    def tradable_now(self) -> BoolArray:
        out: BoolArray = self._tradable[-1]
        return out

    def tradable_history(self) -> BoolArray:
        return self._tradable

    def log_returns(self, window: int) -> FloatArray:
        """Trailing log returns, shape [min(window, rows-1), N]."""
        p = self._prices[-(window + 1) :]
        return np.diff(np.log(p), axis=0)


@dataclass(frozen=True)
class MarketSnapshot:
    day: int
    assets: tuple[AssetMeta, ...]
    prices: tuple[float, ...]
    tradable: tuple[bool, ...]
    index: Mapping[str, int]

    @classmethod
    def from_data(cls, data: MarketData, day: int) -> MarketSnapshot:
        r = data.row(day)
        return cls(
            day=day,
            assets=data.assets,
            prices=tuple(float(x) for x in data.prices[r]),
            tradable=tuple(bool(x) for x in data.tradable[r]),
            index=MappingProxyType({a.asset_id: i for i, a in enumerate(data.assets)}),
        )
