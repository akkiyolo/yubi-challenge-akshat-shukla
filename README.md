# Autonomous Portfolio Management System

[![ci](https://github.com/akkiyolo/yubi-challenge-akshat-shukla/actions/workflows/ci.yml/badge.svg)](https://github.com/akkiyolo/yubi-challenge-akshat-shukla/actions/workflows/ci.yml)

Yubi Campus Challenge, **Problem 5**. A multi-agent system that manages **50 client
accounts over a simulated two-year horizon (504 trading days)** with **zero compliance
breaches and zero unsuitable trades**, under base, stress and adversarial conditions.

The core idea is **"agents propose, the gate disposes."** Agents are untrusted and may
propose anything. Only a small, pure, deterministic **compliance gate** can authorise a
trade. The executor accepts nothing but a sealed `ApprovedOrderBatch` that only the gate
can mint. An **independent invariant checker** then re-validates every account after every
day and halts the run on any violation.

## One-command run

```bash
make run          # uv sync --frozen, then all 3 scenarios x 50 accounts x 504 days, reports -> ./reports
```

or, with Docker only (no network needed at runtime):

```bash
docker build -t yubi-apms .
docker run --rm --network none -v "$PWD/reports:/app/reports" yubi-apms
```

Typical runtime: about 9 s for all three scenarios on a laptop (see `reports/benchmarks.md`).

CI (`.github/workflows/ci.yml`) runs lint, types and tests on Linux, re-runs all scenarios and
fails if the committed `summary.json` files differ by a single byte, then builds the Docker
image and runs it with `--network none`.
Outputs:

| file | content |
|---|---|
| `reports/index.html` | links to each scenario's static report |
| `reports/<scenario>/index.html` | value vs benchmarks, allocations over time, drawdowns, gate activity, per-account table |
| `reports/<scenario>/summary.json` | deterministic summary incl. `executed_breaches` (byte-identical for the same seed) |
| `reports/<scenario>/accounts.csv` | per-account metrics vs both baselines |
| `reports/<scenario>/gate_decisions.csv` | every gate decision with its reason code |
| `reports/summary.json` | all scenarios combined |

Exit codes: `0` success, `2` invariant violation (run halted, precise message on stderr),
`3` bad input data (file and line named).

## Other commands

```bash
make test                  # 151 pytest + Hypothesis cases with coverage (~25 s; 99% on compliance/ledger/invariants)
make check                 # ruff + ruff format --check + mypy --strict (compliance, ledger) + tests (also run by CI)
make bench                 # reports/benchmarks.md: latency, throughput, baselines, robustness, 10x scaling, cProfile
make run-base | run-stress | run-adversarial
make run-csv               # same engine on an external price CSV (data/sample/prices.csv)
make sample                # regenerate data/sample/{clients.yaml,prices.csv,assets.csv}

python -m src.cli run --seed 42 --accounts 50 --days 504 --scenario base|stress|adversarial \
       [--prices prices.csv --assets-meta assets.csv] [--clients clients.yaml] [--config cfg.yaml] [--ledger]
```

`make` on Windows: use `mingw32-make`, or run the `uv run python -m src.cli ...` line directly.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        CFG[config.yaml<br/>rules, strategy, market]
        CL[clients.yaml<br/>profiles, cash flows, changes]
        PX[prices.csv or<br/>synthetic generator]
    end
    PX --> MD[(MarketData)]
    MD -->|copy of rows <= t| MV[MarketView]
    subgraph Agents["Agents (untrusted)"]
        RA[ResearchAgent<br/>LW covariance, shrunk mu] --> PA[PortfolioAgent<br/>risk parity / MVO tilt<br/>+ vol target + caps]
        RK[RiskAgent<br/>drawdown hysteresis] --> PA
        PA --> RB[RebalanceAgent<br/>drift band, netting]
        RG[RogueAgent<br/>adversarial only]
    end
    MV --> RA
    MV --> RK
    RB -->|OrderProposal| G
    RG -->|OrderProposal| G
    G{{Compliance gate<br/>pure function<br/>approve / resize / reject}} -->|ApprovedOrderBatch<br/>sealed capability| EX[Executor<br/>fills + costs]
    G -->|GateDecisionEvent| L
    EX -->|FillEvent| L[(Append-only ledger)]
    L --> ST[Account state<br/>= fold of events]
    ST --> INV[Invariant checker<br/>independent re-validation<br/>halts on violation]
    ST --> REP[Reports<br/>JSON / CSV / HTML]
    CFG --> G
    CL --> G
```

### Execution flow of one simulated day *t*

1. **Mark to market** every account at day *t*'s close.
2. **Cash flows:** contributions are credited. Withdrawal and redemption requests become a pending liability.
3. **Gate:** yesterday's proposals are evaluated against today's prices and exact fill costs:
   `evaluate(orders, state, profile, snapshot, rules, costs) -> GateDecision`.
   Sells first, then buys, each against the running post-trade state. Every order is
   approved, resized down to the largest compliant quantity, or rejected, always with a reason code.
4. **Execute** the sealed `ApprovedOrderBatch` (slippage + fee) and append `FillEvent`s.
5. **Pay withdrawals** from cash, never more than cash on hand (pending amounts were earmarked in step 3).
6. **Invariants:** for every account, cash ≥ 0, no shorts, every fill compliant, state equal
   to yesterday plus today's events, and value conserved to 1e-8. Any violation halts the run.
7. **Agents** decide on data up to *t* only (`MarketView` holds a copy of rows ≤ *t*). Their
   proposals wait for day *t+1*'s gate. Deciding at *t* and filling at *t*'s price would be look-ahead.

### Compliance rules (gate)

| rule | type | reason code |
|---|---|---|
| well-formed order (account, asset, finite qty > 0) | reject | `WRONG_ACCOUNT`, `UNKNOWN_ASSET`, `INVALID_ORDER`, `INVALID_QUANTITY` |
| asset not suspended | reject | `SUSPENDED` |
| suitability: asset risk rating ≤ client allowance | reject buy | `UNSUITABLE` |
| restricted / excluded list | reject buy | `RESTRICTED` |
| account in full redemption | reject buy | `ACCOUNT_REDEEMING` |
| anti-churn: no buy-back within N days of a sale | reject buy | `ANTI_CHURN` |
| per-asset concentration cap | resize buy | `CONCENTRATION_ASSET` |
| per-asset-class concentration cap | resize buy | `CONCENTRATION_CLASS` |
| liquidity reserve (min cash / NAV) | resize buy | `LIQUIDITY_RESERVE` |
| no leverage (cash ≥ 0 after earmarked withdrawals) | resize buy | `INSUFFICIENT_CASH` |
| max daily turnover | resize buy | `MAX_TURNOVER` |
| no shorting | resize sell | `NO_SHORT` |
| minimum trade size | reject | `MIN_TRADE_SIZE` |
| withdrawal fundable | pay ≤ cash | (`authorize_withdrawal`) |

Sells are only blocked when they are malformed, would short, or the asset is suspended.
A sale can only reduce risk, so blocking it could trap a client in an unsuitable position.
Each bound is a closed form; the derivations are in `src/compliance/rules.py`.

### Strategy

- **ResearchAgent:** trailing 126-day returns; Ledoit–Wolf shrinkage of the correlation
  matrix toward identity (variances preserved); expected returns are 25% trailing mean
  plus 75% cross-sectional mean.
- **PortfolioAgent:** builds the universe the client may hold, then sets risky-sleeve weights
  by risk parity (`mvo_blend` can mix in mean-variance; the default 0 was chosen by the held-out
  ablation in `reports/benchmarks.md`). **Two-sided volatility targeting** to the client's target
  (by risk score × RiskAgent multiplier): above target, scale down into the cash fund; below
  target, tilt toward w ∝ σ until the target is met (closed-form root, no return forecasts).
  Caps are enforced at 95% by water-filling; weight trimmed by caps goes to the cash fund.
- **RiskAgent:** drawdown of the TWR index against a rolling peak, with mild/severe de-risk
  levels and hysteresis.
- **RebalanceAgent:** trades only outside a 4% drift band (or when forced: a new profile,
  a pending withdrawal, a disallowed or over-cap holding). It nets to one order per asset,
  applies the minimum trade size and turnover limit, and puts sells first.

## Input schemas

All tunables live in `data/sample/config.yaml`; loading is strict (unknown or missing keys fail).

**Prices** (`--prices`), long format, one row per date × asset:
```
date,asset_id,price,tradable
2024-01-02,EQ_LARGE,101.25,1
```
`tradable` is optional (0 = suspended; still give the last price). Missing rows, NaN,
non-positive prices, duplicates and non-ISO dates raise `DataError` naming the file and
line. Nothing is forward-filled. The first `warmup_days` rows are history only.

**Asset metadata** (`--assets-meta`): `asset_id,asset_class,risk_rating` (1–5). Assets
without metadata fail safe: risk rating 5 and class `unclassified`, which no client caps,
so they are never bought.

**Clients** (`--clients`): YAML. Each client has `client_id, risk_score, horizon_years,
initial_cash, liquidity_reserve, max_asset_weight, class_caps{}, restricted[],
max_asset_risk, max_drawdown`, plus `cashflows` (`contribution` amount | `withdrawal`
amount or pct | `full_redemption`) and `profile_changes` (`day`, `updates{}`). See
`src/clients/io.py` and `data/sample/clients.yaml`. Without `--clients`, a book is
generated from the seed.

## Scenarios

| scenario | market | client events | agents |
|---|---|---|---|
| `base` | regime-switching, correlated, rare jumps | scheduled flows, redemption(s), downgrades | normal |
| `stress` | forced 60-day stress regime + one-day crash, correlation spike, one asset suspended 30 days then reopens −25% | + mass withdrawal by 40% of clients on one day | normal |
| `adversarial` | as stress | as stress | + RogueAgent: 10 malicious orders/day (unsuitable, restricted, 10× NAV, short, leverage, suspended, churn, NaN/negative/unknown/wrong-account) |

## Determinism

One `--seed` drives independent NumPy streams (market, clients, scenario, rogue) through
`SeedSequence.spawn`. `summary.json` contains no timings or paths, and floats are rounded
to 12 significant figures, so the Linux container and a Windows host produce the same bytes. `tests/test_scenarios.py` proves byte-identical output for the same seed.

## Project layout

```
src/
  cli.py                 entry point (run, run-all, generate-sample)
  config.py              strict typed YAML config
  domain.py              Order, Side, AssetMeta, DataError
  market/                synthetic generator, CSV loader, MarketView/MarketSnapshot, cost model
  clients/               profiles + timeline, YAML I/O, generator
  agents/                messages, research, portfolio, risk, rebalance, rogue, optim (RP/MVO/LW)
  compliance/            gate.py (evaluate, ApprovedOrderBatch), rules.py, reasons.py
  execution/             executor (accepts only sealed batches)
  ledger/                immutable events, append-only ledger, replay
  invariants/            independent post-trade checker
  simulation/            engine (daily loop), orchestrator, scenarios, runner
  reporting/             metrics, JSON/CSV/HTML reports, benchmarks
tests/                   unit, property-based (Hypothesis), invariant, edge-case, look-ahead, replay, determinism
data/sample/             config.yaml, clients.yaml, prices.csv, assets.csv
docs/                    DECISIONS.md, AI_AUDIT_NOTES.md, DEFENSE.md
```
