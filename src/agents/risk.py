"""RiskAgent: watches each account's drawdown and dials risk down when it gets close to
the client's tolerance, with hysteresis so it does not flip-flop daily.

Drawdown is measured on the time-weighted return index (immune to cash flows) against
its rolling peak over the research window, so a de-risked account is not stuck forever
below an old all-time high.
"""

from __future__ import annotations

from collections import deque

from src.agents.messages import AccountView, RiskSignal
from src.clients.profile import ClientProfile
from src.config import DeriskConfig


class RiskAgent:
    name = "risk"

    def __init__(self, cfg: DeriskConfig, window: int) -> None:
        self._cfg = cfg
        self._window = window
        self._hist: dict[str, deque[float]] = {}
        self._level: dict[str, str] = {}

    def assess(self, acct: AccountView, profile: ClientProfile) -> RiskSignal:
        h = self._hist.setdefault(acct.account_id, deque(maxlen=self._window))
        h.append(acct.twr_index)
        peak = max(h)
        dd = 1.0 - acct.twr_index / peak if peak > 0 else 0.0
        tol = max(profile.max_drawdown, 1e-9)
        prev = self._level.get(acct.account_id, "normal")
        c = self._cfg
        if dd >= c.severe_trigger * tol:
            level = "severe"
        elif dd >= c.mild_trigger * tol:
            level = "severe" if prev == "severe" else "mild"
        elif dd < c.recover_below * tol:
            level = "normal"
        else:
            level = prev
        self._level[acct.account_id] = level
        mult = {"normal": 1.0, "mild": c.mild_multiplier, "severe": c.severe_multiplier}[level]
        return RiskSignal(acct.account_id, acct.day, dd, level, mult)
