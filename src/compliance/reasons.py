"""Reason codes attached to every gate decision."""

from __future__ import annotations

from enum import StrEnum


class Reason(StrEnum):
    OK = "OK"
    # structural
    WRONG_ACCOUNT = "WRONG_ACCOUNT"
    UNKNOWN_ASSET = "UNKNOWN_ASSET"
    INVALID_ORDER = "INVALID_ORDER"
    INVALID_QUANTITY = "INVALID_QUANTITY"
    # market
    SUSPENDED = "SUSPENDED"
    # suitability / client restrictions
    UNSUITABLE = "UNSUITABLE"
    RESTRICTED = "RESTRICTED"
    ACCOUNT_REDEEMING = "ACCOUNT_REDEEMING"
    # position / cash limits (these can resize)
    NO_SHORT = "NO_SHORT"
    CONCENTRATION_ASSET = "CONCENTRATION_ASSET"
    CONCENTRATION_CLASS = "CONCENTRATION_CLASS"
    LIQUIDITY_RESERVE = "LIQUIDITY_RESERVE"
    INSUFFICIENT_CASH = "INSUFFICIENT_CASH"  # buying beyond cash = leverage
    MAX_TURNOVER = "MAX_TURNOVER"
    # trading hygiene
    ANTI_CHURN = "ANTI_CHURN"
    MIN_TRADE_SIZE = "MIN_TRADE_SIZE"
