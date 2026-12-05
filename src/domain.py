"""Small immutable domain types shared by every layer.

Kept dependency-free so that the compliance gate and the ledger can import them
without pulling in agents, market simulation or reporting code.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class DataError(ValueError):
    """Raised when an input file (prices, clients, config) is malformed.

    Bad inputs must fail loudly with a precise location, never be silently patched.
    """


@dataclass(frozen=True, slots=True)
class AssetMeta:
    asset_id: str
    asset_class: str
    risk_rating: int  # 1 (safest) .. 5 (riskiest)


@dataclass(frozen=True, slots=True)
class Order:
    """A proposed trade. Proposals are untrusted: any field may be garbage.

    quantity is in units of the asset. `source` names the agent that proposed it.
    """

    account_id: str
    asset_id: str
    side: Side
    quantity: float
    source: str = "unknown"
