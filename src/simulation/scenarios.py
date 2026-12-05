"""Scenario overlays on the client book (market overlays live in market.synthetic)."""

from __future__ import annotations

import dataclasses

import numpy as np

from src.clients.profile import CashFlow, ClientSpec
from src.config import ScenarioConfig

SCENARIOS = ("base", "stress", "adversarial")


def apply_mass_withdrawal(
    specs: list[ClientSpec], scen: ScenarioConfig, days: int, rng: np.random.Generator
) -> list[ClientSpec]:
    """Stress: a fraction of clients all ask for a large withdrawal on the same day."""
    mw = scen.mass_withdrawal
    if mw is None or not specs:
        return specs
    day = min(days - 1, int(mw.at_frac * days))
    k = max(1, int(round(mw.client_frac * len(specs))))
    chosen = set(int(i) for i in rng.choice(len(specs), size=min(k, len(specs)), replace=False))
    out = []
    for i, s in enumerate(specs):
        redeemed_before = any(c.kind == "full_redemption" and c.day <= day for c in s.cashflows)
        if i in chosen and not redeemed_before:
            pct = round(float(rng.uniform(*mw.pct_range)), 3)
            flows = tuple(
                sorted(
                    (*s.cashflows, CashFlow(day=day, kind="withdrawal", pct=pct)),
                    key=lambda c: c.day,
                )
            )
            s = dataclasses.replace(s, cashflows=flows)
        out.append(s)
    return out
