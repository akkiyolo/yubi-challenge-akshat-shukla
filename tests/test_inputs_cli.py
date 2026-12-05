"""Config / client inputs and CLI behaviour (exit codes, outputs)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src import cli
from src.clients.generator import generate_clients
from src.clients.io import load_clients, save_clients
from src.clients.profile import CashFlow, ClientSpec, ProfileChange
from src.config import AppConfig, load_config
from src.domain import DataError
from tests.conftest import CONFIG_PATH, profile


def test_config_rejects_unknown_and_missing_keys(tmp_path: Path) -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["rules"]["max_turnover_typo"] = 1
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(DataError, match="unknown keys"):
        load_config(tmp_path / "c.yaml")
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    del raw["rules"]["anti_churn_days"]
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(DataError, match="missing key"):
        load_config(tmp_path / "c.yaml")


def test_generator_guarantees_edge_cases(cfg: AppConfig) -> None:
    specs = generate_clients(cfg.clients, 50, 504, ["A", "B"], ["A", "B"], np.random.default_rng(0))
    assert len({s.client_id for s in specs}) == 50
    assert (
        sum(any(c.kind == "full_redemption" for c in s.cashflows) for s in specs)
        >= cfg.clients.min_full_redemptions
    )
    assert sum(bool(s.changes) for s in specs) >= cfg.clients.min_downgrades
    assert len({s.profile.risk_score for s in specs}) >= 4  # varied book


def test_clients_yaml_roundtrip(cfg: AppConfig, tmp_path: Path) -> None:
    specs = generate_clients(cfg.clients, 10, 200, ["A", "B"], ["A", "B"], np.random.default_rng(1))
    save_clients(specs, tmp_path / "c.yaml")
    back = load_clients(tmp_path / "c.yaml")
    assert [s.profile for s in back] == [s.profile for s in specs]
    assert [s.cashflows for s in back] == [s.cashflows for s in specs]


def test_profile_timeline() -> None:
    spec = ClientSpec(
        profile(), changes=(ProfileChange(day=10, updates={"risk_score": 1, "max_asset_risk": 1}),)
    )
    assert spec.profile_at(9).risk_score == 3
    assert spec.profile_at(10).risk_score == 1 and spec.profile_at(500).max_asset_risk == 1


@pytest.mark.parametrize(
    "kw",
    [
        {"risk_score": 6},
        {"liquidity_reserve": -0.1},
        {"max_asset_weight": 1.5},
        {"class_caps": {"equity": 2.0}},
        {"initial_cash": float("nan")},
    ],
)
def test_profile_validation(kw: dict[str, object]) -> None:
    with pytest.raises(DataError):
        profile(**kw)


def test_cashflow_validation() -> None:
    with pytest.raises(DataError):
        CashFlow(day=1, kind="withdrawal")  # neither amount nor pct
    with pytest.raises(DataError):
        CashFlow(day=1, kind="bonus", amount=1.0)
    with pytest.raises(DataError):
        profile().with_updates({"not_a_field": 1})


def test_cli_run_writes_reports(tmp_path: Path) -> None:
    rc = cli.main(
        [
            "run",
            "--scenario",
            "base",
            "--accounts",
            "5",
            "--days",
            "40",
            "--config",
            str(CONFIG_PATH),
            "--out",
            str(tmp_path),
            "--ledger",
        ]
    )
    assert rc == 0
    out = tmp_path / "base"
    for f in ("summary.json", "accounts.csv", "gate_decisions.csv", "index.html", "ledger.jsonl"):
        assert (out / f).is_file(), f


def test_cli_external_prices_and_bad_data_exit_code(tmp_path: Path) -> None:
    good = tmp_path / "p.csv"
    rows = ["date,asset_id,price"]
    for d in range(1, 29):
        for a, base in (("X", 100.0), ("Y", 50.0)):
            rows.append(f"2024-02-{d:02d},{a},{base + d}")
    good.write_text("\n".join(rows) + "\n", encoding="utf-8")
    meta = tmp_path / "a.csv"
    meta.write_text(
        "asset_id,asset_class,risk_rating\nX,equity,3\nY,govt_bond,1\n", encoding="utf-8"
    )
    cfg_small = tmp_path / "cfg.yaml"
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["simulation"]["warmup_days"] = 5
    raw["strategy"]["min_history"] = 3
    cfg_small.write_text(yaml.safe_dump(raw), encoding="utf-8")
    args = [
        "run",
        "--accounts",
        "3",
        "--config",
        str(cfg_small),
        "--out",
        str(tmp_path / "o"),
        "--no-html",
    ]
    assert cli.main([*args, "--prices", str(good), "--assets-meta", str(meta)]) == 0
    bad = tmp_path / "bad.csv"
    bad.write_text(
        good.read_text(encoding="utf-8").replace("2024-02-10,X,110.0", "2024-02-10,X,nan"),
        encoding="utf-8",
    )
    assert cli.main([*args, "--prices", str(bad)]) == cli.EXIT_DATA


def test_cli_invariant_violation_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.invariants.checker import InvariantChecker, InvariantViolation

    def boom(self, *a, **k):  # type: ignore[no-untyped-def]
        raise InvariantViolation("INVARIANT VIOLATION day=0 account=C001: injected")

    monkeypatch.setattr(InvariantChecker, "check_account_day", boom)
    rc = cli.main(
        [
            "run",
            "--accounts",
            "2",
            "--days",
            "10",
            "--config",
            str(CONFIG_PATH),
            "--out",
            str(tmp_path),
            "--no-html",
        ]
    )
    assert rc == cli.EXIT_INVARIANT
