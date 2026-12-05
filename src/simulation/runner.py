"""Wires inputs (config, prices, clients, scenario, seed) into a Simulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.clients.generator import generate_clients
from src.clients.io import load_clients
from src.clients.profile import ClientSpec
from src.config import AppConfig
from src.domain import DataError
from src.market.data import MarketData
from src.market.loader import load_prices
from src.market.synthetic import generate_market
from src.simulation.engine import RunResult, Simulation
from src.simulation.scenarios import apply_mass_withdrawal


@dataclass(frozen=True)
class RunSpec:
    seed: int
    scenario: str
    accounts: int
    days: int | None = None  # None -> config / data length
    prices: Path | None = None
    assets_meta: Path | None = None
    clients: Path | None = None


def seeds(seed: int) -> dict[str, np.random.Generator]:
    """Independent RNG streams from one master seed (stable across scenarios)."""
    names = ("market", "clients", "scenario", "rogue")
    children = np.random.SeedSequence(seed).spawn(len(names))
    return {n: np.random.default_rng(c) for n, c in zip(names, children, strict=True)}


def build_market(cfg: AppConfig, spec: RunSpec, rng: np.random.Generator) -> MarketData:
    scen = cfg.scenario(spec.scenario)
    if spec.prices is not None:
        data = load_prices(spec.prices, spec.assets_meta, cfg.simulation.warmup_days)
        return data.truncated(spec.days) if spec.days else data
    return generate_market(cfg.market, cfg.simulation, scen, rng, days=spec.days)


def build_clients(
    cfg: AppConfig, spec: RunSpec, market: MarketData, rng: np.random.Generator
) -> list[ClientSpec]:
    if spec.clients is not None:
        specs = load_clients(spec.clients)
        if spec.accounts and spec.accounts < len(specs):
            specs = specs[: spec.accounts]
    else:
        excludable = [
            a.asset_id for a in market.assets if a.asset_class not in cfg.market.cash_classes
        ]
        specs = generate_clients(
            cfg.clients, spec.accounts, market.sim_days, list(market.asset_ids), excludable, rng
        )
    if not specs:
        raise DataError("no client accounts to simulate")
    return specs


def run(cfg: AppConfig, spec: RunSpec) -> RunResult:
    rngs = seeds(spec.seed)
    market = build_market(cfg, spec, rngs["market"])
    specs = build_clients(cfg, spec, market, rngs["clients"])
    scen = cfg.scenario(spec.scenario)
    specs = apply_mass_withdrawal(specs, scen, market.sim_days, rngs["scenario"])
    sim = Simulation(cfg, market, specs, spec.scenario, scen, spec.seed, rngs["rogue"])
    return sim.run()
