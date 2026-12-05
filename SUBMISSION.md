**Submission Header:** Problem 5 – Autonomous Portfolio Management System

**Candidate Name:** <FULL_NAME>

**Institution & Roll Identifier:** <COLLEGE_NAME> | <ROLL_NUMBER>

**GitHub Repository Link:** <REPO_URL>

**Target Commit Hash:** <COMMIT_SHA>

### 1. Problem Definition
Manage 50 client accounts for two simulated years (504 trading days). Each account has its own risk score, concentration caps, exclusions, liquidity reserve, cash flows and mid-horizon profile changes. The goal is good risk-adjusted returns with **zero executed compliance breaches and zero unsuitable trades**, including under crashes, suspensions, mass withdrawals and actively malicious agents.

### 2. Solution Approach with usecase
- A client is onboarded from YAML (risk score, caps, exclusions, scheduled flows).
- Each day, agents (Research → Risk → Portfolio → Rebalance) propose trades from data up to *t* only.
- The compliance gate approves, **resizes** or rejects every order with a reason code. Only a sealed `ApprovedOrderBatch` reaches the executor, which fills at *t+1* with slippage and fees.
- Withdrawals are earmarked and then paid from cash. Downgrades trigger immediate re-targeting and sale of now-unsuitable holdings.
- An independent invariant checker re-validates every account daily and halts on any violation.
- Outputs are a static HTML report, JSON/CSV metrics and a full decision log.

**Trade-offs:** Agents are treated as untrusted and safety lives in a small pure gate, because a safety layer is only credible if it can be tested exhaustively. Resizing is preferred to rejecting, because most violations are size problems. Sells are never blocked for risk reasons, because selling cannot add risk. Fills are next-day, which costs realism but removes look-ahead.

### 3. User Interface Design
`make run` writes `reports/index.html` and one static page per scenario: growth of 1 against the buy-and-hold and equal-weight baselines with stress regimes shaded, allocation by asset class over time, per-account drawdown against the client's tolerance, and gate interventions by reason. KPI tiles lead with `executed_breaches`, and data tables accompany every chart. It needs no server and runs offline.

### 4. System Architecture & Technical Approach
**Formulation:** for each account, choose weights *w* in the client's feasible set (suitable and unrestricted assets, asset/class caps, reserve, w ≥ 0, no leverage). The risky sleeve uses risk parity (equal risk contributions, solved by coordinate descent) for scores 1–2, and a 75/25 risk-parity/mean-variance blend for scores 3–5. Mean-variance is solved by projected gradient on an exact capped-simplex projection. Covariance is Ledoit–Wolf shrunk on standardised 126-day returns. Expected returns are 25% trailing mean plus 75% cross-sectional mean. A vol-target overlay scales risk by risk score and a drawdown multiplier.

**Gate bounds** are closed form. For example, the asset cap is `q ≤ (cap·F − h·p)/p`, where `F` is the worst-case NAV after the whole batch. The market model has Cholesky-correlated returns from factor loadings, a two-state Markov regime (vol ×2.2, correlation spike), jumps, crashes and suspensions.

**Choices:** NumPy only (no solver or agent framework), frozen dataclasses as typed messages, an append-only event ledger whose state is a pure fold of events, and `SeedSequence` streams for determinism. Daily work is O(accounts × assets) and vectorised where it matters.

### 5. Invariants, Concurrency & Edge Conditions
Enforced on every account every day, halting on violation:
- no executed trade breaches suitability, restriction, suspension, anti-churn, asset or class cap, reserve or turnover;
- cash ≥ 0 and no shorts, hence no leverage;
- state equals yesterday's state plus today's events;
- value is conserved: NAV change = market P&L + flows − costs, to 1e-8;
- no look-ahead;
- byte-identical output for the same seed, and exact ledger replay.

Tests (78, about 25 s): unit tests for every rule (pass/fail/resize); Hypothesis properties over random and malicious batches (including a targeted multi-buy property); 10 capability-bypass attempts; and a look-ahead test that scrambles future prices. Edge cases: zero cash, a 100% withdrawal, a full redemption, a suspended holding, a single-asset universe, a −50% day, a downgrade, simultaneous withdrawals, NaN or missing prices (loud `DataError`) and an empty batch. The simulation is single-threaded by design: the daily order of events is part of the invariants.

### 6. Empirical Benchmarks & Performance Metrics
BENCH_PLACEHOLDER

### 7. Trade-Off Analysis & Scalability Limits
SCALE_PLACEHOLDER

### 8. AI Assistance Audit Log
Built with **Claude Code (Claude Opus 5.5)**, directed and reviewed by the candidate. Four real defects are logged in `docs/AI_AUDIT_NOTES.md`. The most important: the AI-derived concentration bound accounted for an order's own costs but **not the costs of later buys in the same batch**, so an earlier buy could end up 0.0033% over its cap. The independent invariant checker caught it on the first adversarial run (`EQ_MID 0.350033 > 0.35`). The fix is to bound against a worst-case post-batch NAV, which makes the bound order-independent. A mutation check then showed the AI-written Hypothesis test **could not** detect the old bug. A targeted multi-buy property now fails on the old formula and passes on the fixed one.
