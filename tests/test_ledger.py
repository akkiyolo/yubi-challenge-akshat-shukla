"""Ledger: append-only, immutable events, exact replay."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from src.config import AppConfig
from src.ledger.events import CashFlowEvent, FillEvent
from src.ledger.ledger import Ledger, read_jsonl, replay
from tests.conftest import run_small


def test_events_are_immutable() -> None:
    ev = CashFlowEvent(0, "C1", "contribution", 100.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.amount = 1e9  # type: ignore[misc]


def test_ledger_has_no_mutation_api() -> None:
    led = Ledger(["C1"], ["A"])
    for name in ("remove", "pop", "clear", "delete", "update", "__setitem__", "__delitem__"):
        assert not hasattr(led, name)
    led.append(CashFlowEvent(0, "C1", "contribution", 100.0))
    snapshot = led.events()
    assert isinstance(snapshot, tuple)  # callers get an immutable copy


def test_unknown_account_rejected() -> None:
    with pytest.raises(KeyError):
        Ledger(["C1"], ["A"]).append(CashFlowEvent(0, "C2", "contribution", 1.0))


def test_state_follows_events() -> None:
    led = Ledger(["C1"], ["A"])
    led.append(CashFlowEvent(0, "C1", "contribution", 1000.0))
    led.append(FillEvent(1, "C1", "A", "BUY", 5.0, 100.0, 100.05, 0.25, -500.5, "t"))
    led.append(CashFlowEvent(2, "C1", "withdrawal_requested", 300.0))
    led.append(CashFlowEvent(2, "C1", "withdrawal_paid", 300.0))
    st = led.state("C1")
    assert st.holdings[0] == 5.0 and st.cash == pytest.approx(199.5)
    assert st.pending_withdrawal == 0.0 and st.last_buy_day == {"A": 1}


@pytest.mark.parametrize("scenario", ["stress", "adversarial"])
def test_replay_from_disk_reproduces_every_account_exactly(
    cfg: AppConfig, tmp_path: Path, scenario: str
) -> None:
    res = run_small(cfg, scenario, accounts=10, days=120)
    path = tmp_path / "ledger.jsonl"
    res.ledger.write_jsonl(path)
    events = read_jsonl(path)
    assert len(events) == len(res.ledger)
    rebuilt = replay(events, res.account_ids, res.market.asset_ids)
    for acc in res.account_ids:
        assert rebuilt[acc].same_as(res.ledger.state(acc)), acc
