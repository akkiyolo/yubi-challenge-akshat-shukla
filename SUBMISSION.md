**Submission Header:** Problem 5 – Autonomous Portfolio Management System

**Candidate Name:** Akshat Shukla

**Institution & Roll Identifier:** VIT Bhopal University | 23BCE10711

**GitHub Repository Link:** https://github.com/akkiyolo/yubi-challenge-akshat-shukla

**Target Commit Hash:** 73fcf4ec366cb3da401135875058f9787e0d5900

### 1. Problem Definition
Manage 50 accounts for 504 trading days, each with its own risk score, caps, exclusions, reserve, cash flows and profile changes. The goal is sound risk-adjusted returns with **zero executed compliance breaches and zero unsuitable trades**, including under crashes, suspensions, mass withdrawals and malicious agents.

### 2. Solution Approach with usecase
- Clients, rules and market data are inputs (YAML/CSV).
- Each day, Research → Risk → Portfolio → Rebalance agents propose trades using data up to *t* only.
- A pure compliance gate approves, **resizes** or rejects every order with a reason code; the executor accepts only a sealed, gate-minted `ApprovedOrderBatch` and fills at *t+1* with costs.
- Withdrawals are earmarked then paid; downgrades trigger re-targeting.
- An independent invariant checker re-validates all accounts daily, halting on violation.

**Trade-offs:** untrusted agents, so safety lives in a small, exhaustively tested gate; resize before reject (most violations are size); sells never blocked for risk; next-day fills remove look-ahead.

### 3. User Interface Design
`make run` writes offline HTML reports: growth versus baselines, allocation over time, drawdown versus tolerance, gate interventions by reason, plus data tables; `executed_breaches` leads.

### 4. System Architecture & Technical Approach
For each account, weights are chosen within the client's feasible set (suitable and unrestricted assets, asset/class caps, reserve, long-only, unlevered).
- **Risky sleeve:** risk parity (coordinate descent). An optional mean-variance blend exists; a held-out ablation set it to 0.
- **Estimates:** Ledoit–Wolf covariance on standardised returns; expected returns heavily shrunk.
- **Vol targeting:** two-sided. Scale down into the cash fund, or tilt toward w∝σ until the client's target volatility is reached (closed-form root).
- **Gate:** closed-form bounds, e.g. `q ≤ (cap·F − h·p)/p`, where F is the worst-case NAV after the whole batch.
- **Market:** factor-correlated returns, regimes, jumps, crash, suspension.

NumPy only; frozen-dataclass messages; append-only event ledger; seeded streams.

### 5. Invariants, Concurrency & Edge Conditions
Daily, per account: no executed trade breaches suitability, restriction, suspension, anti-churn, caps, reserve or turnover; cash ≥ 0 and no shorts (so no leverage); state equals yesterday plus events; and conservation (NAV change = P&L + flows − costs) holds to 1e-8. Also tested: no look-ahead (scrambled future prices leave the past identical), determinism, exact ledger replay.

151 test cases (12 s): every rule, Hypothesis properties over malicious batches, capability-bypass attempts, zero cash, 100% withdrawal, suspended holding, single asset, −50% day, downgrade, simultaneous withdrawals, NaN prices, empty batches. Single-threaded by design: daily event order is part of the invariants.

### 6. Empirical Benchmarks & Performance Metrics
Laptop: Intel 8 logical CPUs, 7.8 GB RAM, Windows 11, Python 3.12.14, seed 42 (`reports/benchmarks.md`).
- `make run` (3 scenarios × 50 accounts × 504 days): **9.0 s**.
- Gate latency per account-batch: p50 97 µs, p99 220 µs (base); about 510k rule checks/s.
- **Executed breaches: 0** in every scenario. The adversarial run blocked or resized 4,781 of 5,030 rogue orders; the other 249 were compliant. Maximum conservation error 6.3e-16.
- Medians, system vs buy-and-hold target:
  - base: return 8.28% vs 8.44%, Sharpe 0.52 vs 0.51, max drawdown 5.92% vs 6.09%, turnover 0.59×/yr;
  - stress: max drawdown 13.6% vs 14.9%, Sharpe −0.29 vs −0.32, return 3.85% vs 4.52% (the cost of de-risking).
- 5 held-out seeds: stress max drawdown 11.7% vs 14.1%.
- Baselines pay no costs, face no constraints.

### 7. Trade-Off Analysis & Scalability Limits
CI re-verifies byte-identical output on Linux. Correctness over speed: per-account loops, double-checked state, full event log. A held-out ablation showed MVO forecasts add turnover, not return, so the default is pure risk parity.

At **10× (500 accounts)**, runtime is 15.1 s (9.2×) and peak memory 58 MB (1.6×), with 0 breaches. cProfile bottleneck: the per-account invariant checker, then rebalance checks; removing `np.allclose` already cut runtime 35%.

Remediation:
1. Vectorise the invariant checker over an [accounts × assets] array.
2. Shard accounts across processes; only the read-only research output is shared, and the gate is pure, so sharding is safe.
3. Skip in-band accounts early.

### 8. AI Assistance Audit Log
Built with **Claude Code (Claude Opus 5.5)**, reviewed by the candidate; seven real defects are in `docs/AI_AUDIT_NOTES.md`. Key one: the AI-derived cap bound ignored the costs of *later* buys in the same batch, so an earlier buy ended 0.0033% over its cap. The independent invariant checker caught it on the first adversarial run (`EQ_MID 0.350033 > 0.35`). Fix: bound against worst-case post-batch NAV (order-independent). A mutation check then showed the AI's Hypothesis test *could not* detect the old bug. A targeted multi-buy property now does.
