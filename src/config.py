"""Typed configuration loaded from YAML.

Every tunable number lives in the YAML config (data/sample/config.yaml), not in code.
Loading is strict: unknown or missing keys raise DataError, so a typo in a rule file
can never silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.domain import DataError


def _build[T](cls: type[T], raw: Any, where: str) -> T:
    """Construct a (possibly nested) dataclass from a dict, rejecting unknown keys."""
    if not isinstance(raw, dict):
        raise DataError(f"{where}: expected a mapping, got {type(raw).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(raw) - set(fields)
    if unknown:
        raise DataError(f"{where}: unknown keys {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        if name not in raw:
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise DataError(f"{where}: missing key '{name}'")
            continue
        value = raw[name]
        sub = _NESTED.get((cls.__name__, name))
        if sub is not None:
            value = _build(sub, value, f"{where}.{name}")
        kwargs[name] = value
    return cls(**kwargs)


@dataclass(frozen=True)
class SimulationConfig:
    days: int
    warmup_days: int
    risk_free_annual: float
    trading_days_per_year: int = 252


@dataclass(frozen=True)
class CostConfig:
    fee_bps: float
    slippage_bps: float


@dataclass(frozen=True)
class Rules:
    """Firm-wide compliance rules enforced by the gate (client-specific limits live in profiles)."""

    max_daily_turnover: float  # gross traded notional / NAV per day; buys resized to fit
    anti_churn_days: int  # no buy-back of an asset within N days of selling it
    min_trade_value: float  # smaller orders are rejected (dust)
    resize_slack: float  # resized orders stop this fraction short of the boundary


@dataclass(frozen=True)
class DeriskConfig:
    mild_trigger: float  # fraction of client's max drawdown tolerance
    severe_trigger: float
    recover_below: float
    mild_multiplier: float
    severe_multiplier: float


@dataclass(frozen=True)
class StrategyConfig:
    research_window: int
    min_history: int
    mu_shrinkage: float  # weight on the trailing mean vs the cross-sectional mean
    reoptimize_every: int
    drift_band: float
    cap_buffer: float  # targets use this fraction of every cap, leaving room for drift
    risk_parity_max_score: int  # risk scores <= this use risk parity, above use MVO
    mvo_blend: float  # weight of the MVO solution in the risky sleeve (rest: risk parity)
    target_vol_by_risk: list[float]
    risk_aversion_by_risk: list[float]
    derisk: DeriskConfig


@dataclass(frozen=True)
class RegimeConfig:
    p_calm_to_stress: float
    p_stress_to_calm: float
    stress_vol_mult: float
    stress_corr_blend: float
    stress_drift_annual: float


@dataclass(frozen=True)
class JumpConfig:
    daily_prob: float
    mean: float
    std: float


@dataclass(frozen=True)
class AssetSpec:
    asset_id: str
    asset_class: str
    risk_rating: int
    mu: float
    sigma: float
    loadings: dict[str, float]
    start_price: float = 100.0


@dataclass(frozen=True)
class MarketConfig:
    assets: list[dict[str, Any]]
    risky_classes: list[str]  # classes whose correlations spike in stress
    cash_classes: list[str]  # classes treated as the safe/cash-like asset
    regime: RegimeConfig
    jumps: JumpConfig

    def asset_specs(self) -> list[AssetSpec]:
        return [_build(AssetSpec, a, f"market.assets[{i}]") for i, a in enumerate(self.assets)]


@dataclass(frozen=True)
class ClientGenConfig:
    risk_score_probs: list[float]
    initial_cash_log_mean: float
    initial_cash_log_std: float
    liquidity_reserve_range: list[float]
    max_asset_weight_by_risk: list[float]
    class_caps_by_risk: dict[str, list[float]]
    max_drawdown_by_risk: list[float]
    restricted_prob: float
    contribution_prob: float
    contribution_frac_range: list[float]
    withdrawal_prob: float
    withdrawal_pct_range: list[float]
    full_redemption_prob: float
    downgrade_prob: float
    min_full_redemptions: int
    min_downgrades: int


@dataclass(frozen=True)
class SuspensionConfig:
    start_frac: float
    length: int
    resume_gap: float
    min_risk_rating: int


@dataclass(frozen=True)
class MassWithdrawalConfig:
    at_frac: float
    client_frac: float
    pct_range: list[float]


@dataclass(frozen=True)
class ScenarioConfig:
    force_stress_from_frac: float | None = None
    force_stress_days: int = 0
    crash_return: float = 0.0
    suspension: SuspensionConfig | None = None
    mass_withdrawal: MassWithdrawalConfig | None = None
    rogue_orders_per_day: int = 0


@dataclass(frozen=True)
class AppConfig:
    simulation: SimulationConfig
    costs: CostConfig
    rules: Rules
    strategy: StrategyConfig
    market: MarketConfig
    clients: ClientGenConfig
    scenarios: dict[str, dict[str, Any]] = field(default_factory=dict)

    def scenario(self, name: str) -> ScenarioConfig:
        if name not in self.scenarios:
            raise DataError(f"unknown scenario '{name}', known: {sorted(self.scenarios)}")
        raw = dict(self.scenarios[name] or {})
        susp = raw.pop("suspension", None)
        mass = raw.pop("mass_withdrawal", None)
        cfg = _build(ScenarioConfig, raw, f"scenarios.{name}")
        return dataclasses.replace(
            cfg,
            suspension=_build(SuspensionConfig, susp, f"scenarios.{name}.suspension")
            if susp
            else None,
            mass_withdrawal=(
                _build(MassWithdrawalConfig, mass, f"scenarios.{name}.mass_withdrawal")
                if mass
                else None
            ),
        )


_NESTED: dict[tuple[str, str], type[Any]] = {
    ("AppConfig", "simulation"): SimulationConfig,
    ("AppConfig", "costs"): CostConfig,
    ("AppConfig", "rules"): Rules,
    ("AppConfig", "strategy"): StrategyConfig,
    ("AppConfig", "market"): MarketConfig,
    ("AppConfig", "clients"): ClientGenConfig,
    ("StrategyConfig", "derisk"): DeriskConfig,
    ("MarketConfig", "regime"): RegimeConfig,
    ("MarketConfig", "jumps"): JumpConfig,
}


def load_config(path: str | Path) -> AppConfig:
    p = Path(path)
    if not p.is_file():
        raise DataError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = _build(AppConfig, raw, str(p))
    validate_config(cfg)
    return cfg


def validate_config(cfg: AppConfig) -> None:
    s = cfg.strategy
    if len(s.target_vol_by_risk) != 5 or len(s.risk_aversion_by_risk) != 5:
        raise DataError("strategy: per-risk-score lists must have 5 entries (scores 1..5)")
    r = cfg.rules
    if not (r.max_daily_turnover > 0) or r.anti_churn_days < 0 or r.min_trade_value < 0:
        raise DataError("rules: turnover must be > 0, churn days and min trade >= 0")
    if not (0 <= r.resize_slack < 0.01):
        raise DataError("rules.resize_slack must be in [0, 0.01)")
    if cfg.simulation.days < 2 or cfg.simulation.warmup_days < 0:
        raise DataError("simulation: days must be >= 2 and warmup_days >= 0")
    if cfg.costs.fee_bps < 0 or cfg.costs.slippage_bps < 0:
        raise DataError("costs must be non-negative")
