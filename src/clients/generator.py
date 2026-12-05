"""Seeded generator for a varied synthetic client book.

All distribution parameters come from the `clients:` section of the config. Guarantees
the edge cases the brief cares about exist in every book (>= N full redemptions and
>= M mid-horizon risk downgrades) so they are always exercised.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.clients.profile import CashFlow, ClientProfile, ClientSpec, ProfileChange
from src.config import ClientGenConfig


def _limits_for_risk(cfg: ClientGenConfig, risk: int) -> dict[str, Any]:
    i = risk - 1
    return {
        "risk_score": risk,
        "max_asset_risk": risk,
        "max_asset_weight": cfg.max_asset_weight_by_risk[i],
        "class_caps": {c: caps[i] for c, caps in cfg.class_caps_by_risk.items()},
        "max_drawdown": cfg.max_drawdown_by_risk[i],
    }


def generate_clients(
    cfg: ClientGenConfig,
    n: int,
    days: int,
    asset_ids: list[str],
    excludable: list[str],
    rng: np.random.Generator,
) -> list[ClientSpec]:
    """Generate `n` clients for a `days`-long horizon.

    `excludable` lists assets a client may put on a restricted list (non-cash assets).
    """
    del asset_ids  # kept in the signature for clarity; restrictions use `excludable`
    width = max(3, len(str(n)))
    profiles: list[ClientProfile] = []
    flows: list[list[CashFlow]] = []
    changes: list[list[ProfileChange]] = []
    for i in range(n):
        risk = int(rng.choice(np.arange(1, 6), p=np.asarray(cfg.risk_score_probs)))
        cash = round(
            float(np.exp(rng.normal(cfg.initial_cash_log_mean, cfg.initial_cash_log_std))), 2
        )
        lim = _limits_for_risk(cfg, risk)
        restricted: list[str] = []
        if excludable and rng.random() < cfg.restricted_prob:
            k = int(rng.integers(1, min(2, len(excludable)) + 1))
            restricted = sorted(str(a) for a in rng.choice(excludable, size=k, replace=False))
        lo, hi = cfg.liquidity_reserve_range
        profiles.append(
            ClientProfile(
                client_id=f"C{i + 1:0{width}d}",
                horizon_years=float(rng.integers(1, 21)),
                initial_cash=cash,
                liquidity_reserve=round(float(rng.uniform(lo, hi)), 3),
                restricted=frozenset(restricted),
                **lim,
            )
        )
        f: list[CashFlow] = []
        if rng.random() < cfg.contribution_prob:
            amt = round(cash * float(rng.uniform(*cfg.contribution_frac_range)), 2)
            f.extend(CashFlow(day=d, kind="contribution", amount=amt) for d in range(21, days, 21))
        if rng.random() < cfg.withdrawal_prob:
            d = int(rng.integers(days // 5, max(days // 5 + 1, days - 5)))
            f.append(
                CashFlow(
                    day=d,
                    kind="withdrawal",
                    pct=round(float(rng.uniform(*cfg.withdrawal_pct_range)), 3),
                )
            )
        flows.append(f)
        changes.append([])

    def add_redemption(i: int) -> None:
        d = int(rng.integers(days // 2, max(days // 2 + 1, days - 10)))
        flows[i] = [c for c in flows[i] if c.day < d] + [CashFlow(day=d, kind="full_redemption")]

    def add_downgrade(i: int) -> None:
        old = profiles[i].risk_score
        new = max(1, old - int(rng.integers(1, 3)))
        d = int(rng.integers(days // 4, max(days // 4 + 1, 3 * days // 4)))
        changes[i].append(ProfileChange(day=d, updates=_limits_for_risk(cfg, new)))

    redeem = [i for i in range(n) if rng.random() < cfg.full_redemption_prob]
    for i in rng.permutation(n):
        if len(redeem) >= min(cfg.min_full_redemptions, n):
            break
        if int(i) not in redeem:
            redeem.append(int(i))
    for i in redeem:
        add_redemption(i)

    can_down = [i for i in range(n) if profiles[i].risk_score >= 2 and i not in redeem]
    down = [i for i in can_down if rng.random() < cfg.downgrade_prob]
    for i in rng.permutation(can_down) if can_down else []:
        if len(down) >= min(cfg.min_downgrades, len(can_down)):
            break
        if int(i) not in down:
            down.append(int(i))
    for i in down:
        add_downgrade(i)

    return [
        ClientSpec(
            profile=profiles[i],
            cashflows=tuple(sorted(flows[i], key=lambda c: c.day)),
            changes=tuple(changes[i]),
        )
        for i in range(n)
    ]
