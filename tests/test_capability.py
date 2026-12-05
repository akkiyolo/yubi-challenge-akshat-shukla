"""Gate-bypass tests: nothing but a genuine gate-minted batch can be executed."""

from __future__ import annotations

import copy
import pickle

import pytest

from src.compliance import gate
from src.compliance.gate import ApprovedOrder, ApprovedOrderBatch, evaluate
from src.domain import Order, Side
from src.execution.executor import Executor
from src.ledger.ledger import Ledger
from tests.conftest import ASSETS, COSTS, profile, rules, snapshot, state


def make_executor() -> tuple[Executor, Ledger]:
    led = Ledger(["C1"], [a.asset_id for a in ASSETS])
    return Executor(led, COSTS), led


def genuine_batch(day: int = 10) -> ApprovedOrderBatch:
    d = evaluate(
        [Order("C1", "BOND", Side.BUY, 100.0)],
        state(day=day),
        profile(),
        snapshot(day=day),
        rules(),
        COSTS,
    )
    return d.approved


def test_genuine_batch_executes() -> None:
    ex, led = make_executor()
    fills = ex.execute(genuine_batch(), snapshot())
    assert len(fills) == 1 and led.state("C1").holdings[2] == 100.0


def test_cannot_construct_without_gate_token() -> None:
    bad = (ApprovedOrder("C1", "EQ", Side.BUY, 1e9, "rogue"),)
    with pytest.raises(PermissionError):
        ApprovedOrderBatch(object(), "C1", 10, bad)
    with pytest.raises(PermissionError):
        ApprovedOrderBatch(None, "C1", 10, bad)


def test_executor_rejects_plain_lists_and_lookalikes() -> None:
    ex, led = make_executor()
    raw = [ApprovedOrder("C1", "EQ", Side.BUY, 1e9, "rogue")]
    for fake in (raw, tuple(raw), {"orders": raw}, Order("C1", "EQ", Side.BUY, 1.0)):
        with pytest.raises(PermissionError):
            ex.execute(fake, snapshot())  # type: ignore[arg-type]

    class LookAlike:
        account_id, day, orders = "C1", 10, tuple(raw)

        def is_authentic(self) -> bool:
            return True

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(raw)

    with pytest.raises(PermissionError):
        ex.execute(LookAlike(), snapshot())  # type: ignore[arg-type]
    assert len(led) == 0


def test_cannot_subclass() -> None:
    with pytest.raises(TypeError):

        class Forged(ApprovedOrderBatch):  # noqa: F841
            pass


def test_cannot_mutate_after_approval() -> None:
    batch = genuine_batch()
    with pytest.raises(AttributeError):
        batch._orders = ()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del batch._orders


def test_tampering_via_object_setattr_is_detected() -> None:
    batch = genuine_batch()
    huge = (ApprovedOrder("C1", "EQ", Side.BUY, 1e9, "rogue"),)
    object.__setattr__(batch, "_orders", huge)  # deliberate low-level tampering
    ex, led = make_executor()
    with pytest.raises(PermissionError, match="seal"):
        ex.execute(batch, snapshot())
    assert len(led) == 0


def test_forging_via_new_without_init_is_detected() -> None:
    forged = ApprovedOrderBatch.__new__(ApprovedOrderBatch)
    object.__setattr__(forged, "_account_id", "C1")
    object.__setattr__(forged, "_day", 10)
    object.__setattr__(forged, "_orders", (ApprovedOrder("C1", "EQ", Side.BUY, 1e9, "rogue"),))
    object.__setattr__(forged, "_seal", b"\x00" * 32)
    ex, _ = make_executor()
    with pytest.raises(PermissionError):
        ex.execute(forged, snapshot())


def test_copy_and_pickle_refused() -> None:
    batch = genuine_batch()
    for fn in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError):
            fn(batch)


def test_replay_of_spent_batch_refused() -> None:
    ex, _ = make_executor()
    batch = genuine_batch()
    ex.execute(batch, snapshot())
    with pytest.raises(PermissionError, match="already"):
        ex.execute(batch, snapshot())


def test_stale_batch_refused() -> None:
    ex, _ = make_executor()
    with pytest.raises(PermissionError, match="stale"):
        ex.execute(genuine_batch(day=9), snapshot(day=10))


def test_mint_token_is_module_private() -> None:
    # The token exists only inside the gate module; nothing re-exports it.
    import src.execution.executor as ex_mod

    assert not hasattr(ex_mod, "_MINT_TOKEN")
    assert gate._MINT_TOKEN is not None
