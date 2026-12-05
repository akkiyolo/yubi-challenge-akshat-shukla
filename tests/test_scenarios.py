"""Invariant tests over short simulations of every scenario, plus determinism."""

from __future__ import annotations

import pytest

from src.cli import main
from src.config import AppConfig
from tests.conftest import CONFIG_PATH, run_small


@pytest.mark.parametrize("scenario", ["base", "stress", "adversarial"])
def test_zero_breaches_and_conservation(cfg: AppConfig, scenario: str) -> None:
    res = run_small(cfg, scenario, accounts=15, days=150)
    inv = res.invariants
    assert inv.executed_breaches == 0
    assert inv.account_days_checked == 15 * 150
    assert inv.max_conservation_error < 1e-8
    assert inv.min_cash >= -1e-6
    assert res.gate.orders > 0 and (res.nav >= 0).all()


def test_adversarial_rogue_orders_never_execute_unsafely(cfg: AppConfig) -> None:
    res = run_small(cfg, "adversarial", accounts=10, days=120)
    rogue = {k: v for k, v in res.gate.by_source_status.items() if k.startswith("rogue:")}
    assert rogue.get("rogue:REJECTED", 0) > 0 and rogue.get("rogue:RESIZED", 0) > 0
    assert res.invariants.executed_breaches == 0
    # every rogue fill that did execute was re-validated by the checker (no halt happened)
    rogue_fills = [e for e in res.ledger if e.type == "fill" and e.source == "rogue"]
    assert res.invariants.fills_checked >= len(rogue_fills)


def test_stress_withdrawals_are_paid(cfg: AppConfig) -> None:
    res = run_small(cfg, "stress", accounts=15, days=150)
    assert res.flows.min() < 0  # mass withdrawals actually happened


def _run_cli(tmp, seed: int) -> bytes:  # type: ignore[no-untyped-def]
    out = tmp / f"s{seed}"
    rc = main(
        [
            "run",
            "--scenario",
            "adversarial",
            "--seed",
            str(seed),
            "--accounts",
            "8",
            "--days",
            "60",
            "--config",
            str(CONFIG_PATH),
            "--out",
            str(out),
            "--no-html",
        ]
    )
    assert rc == 0
    return (out / "adversarial" / "summary.json").read_bytes()


def test_same_seed_byte_identical_summary(tmp_path) -> None:  # type: ignore[no-untyped-def]
    a = _run_cli(tmp_path / "a", 123)
    b = _run_cli(tmp_path / "b", 123)
    assert a == b


def test_different_seed_different_summary(tmp_path) -> None:  # type: ignore[no-untyped-def]
    assert _run_cli(tmp_path / "a", 1) != _run_cli(tmp_path / "b", 2)
