# Defense cheat sheet

1. **"How do you *guarantee* zero breaches, rather than hope for it?"**
   Three layers. (a) Agents can only *propose*. (b) `compliance/gate.py::evaluate` is a pure function that resizes or rejects every order against closed-form bounds (`rules.py`). (c) `invariants/checker.py` independently re-checks every account every day and exits with code 2 on any violation. The executor only accepts an `ApprovedOrderBatch`, which needs a module-private token to construct and carries an HMAC seal (`tests/test_capability.py` tries 10 bypasses). The run *cannot* finish with a breach: it would halt instead.

2. **"What if a constraint changes live, e.g. a client is downgraded or the turnover limit drops?"**
   Rules are data. Client limits come from `profile_at(day)` (YAML `profile_changes`), firm rules from `config.yaml`. The gate reads them on every call, so new limits apply to the very next order. A downgrade also triggers the orchestrator (`structural` change), so the PortfolioAgent re-targets and the RebalanceAgent sells now-unsuitable holdings. Sells are always allowed, so the client is never trapped. Tested in `test_profile_downgrade_mid_horizon`. To add a rule: write a small `check_*` or `bound_*` function, append it to `BUY_HARD_RULES` or `BUY_BOUND_RULES`, and add an independent check in the invariant checker.

3. **"How do you prove there's no look-ahead?"**
   By construction and by test. `MarketView` holds a *copy* of rows ≤ t (a numpy slice would expose the future through `.base`). Decisions at t fill at t+1. `test_full_simulation_prefix_identical_when_future_changes` scrambles every price after day 50 and shows that every NAV and every ledger event up to day 50 is identical.

4. **"Why risk parity for some clients and MVO for others?"**
   By default every client gets risk parity; what differs is the volatility target (4% for score 1 up to 18% for score 5), caps and suitability. Risk parity needs only the covariance, which can be estimated reliably; MVO also needs expected returns, which are noisy. I tested it rather than assumed it: an ablation on held-out seeds with a grid fixed in advance (`reports/benchmarks.md`) ranked pure risk parity best and pure MVO worst on return, Sharpe and turnover, the DeMiguel (2009) result. So the default is `mvo_blend: 0`; the MVO solver stays as a config knob for someone with genuine return views. Follow-up "why not tune on seed 42?": that is the evaluation seed; tuning on it would be overfitting.

5. **"What breaks at 10× (500 accounts)?"**
   Measured in `reports/benchmarks.md` (scaling table + cProfile). Runtime and memory grow roughly linearly because accounts are independent. The cost is per-account Python work (gate rule calls, invariant checks, building views), not the numerics; the profile names the top functions. Remediation: (1) vectorise the invariant checker across accounts as NumPy arrays [accounts × assets]; (2) shard accounts across processes (only the ResearchAgent output is shared, and it is read-only and broadcastable); (3) skip agent work for accounts within their drift band. Already done: replacing `np.allclose` in the checker (the #2 hotspot) cut `make run` from 13.9 s to 9.0 s with byte-identical results. The gate stays per-account and pure, so sharding is trivially safe.

6. **"Why resize instead of reject? Doesn't resizing hide bad behaviour?"**
   Most violations are size problems (too much of a good asset), so resizing keeps the client on target. Hard violations (unsuitable, restricted, suspended, churn, malformed) are always rejected and never resized. Every decision is logged with a reason code (`gate_decisions.csv`), so nothing is hidden: the adversarial report shows thousands of RogueAgent orders broken down by reason.

7. **"Your cap bound: what if later orders in the same batch change NAV?"**
   That was a real bug (AI audit #1), caught by the invariant checker. Caps are now checked against a worst-case post-batch NAV, `F = NAV − pending − κ·free_cash`, with `κ = 1 − 1/((1+s)(1+f))`. No later order can push NAV below F, so the bound is order-independent. A targeted Hypothesis property kills the old formula (AI audit #2).

8. **"How do you handle withdrawals you can't fund, e.g. the asset is suspended?"**
   Withdrawal requests become a pending liability that the gate *earmarks*: it subtracts the amount from cash and NAV before sizing any buy, so buys never compete with a payout. `authorize_withdrawal` pays `min(pending, cash)`. The rest stays pending and is paid as sales settle. A full redemption sells everything tradable, and suspended units stay until the asset reopens (`test_full_redemption_closes_account`, `test_asset_suspended_while_held`).

9. **"Concentration caps can be broken by price moves alone. Isn't that a breach?"**
   No *executed* breach: the invariant is that no *trade* leaves a position above its cap (the gate rejects any buy of an over-cap asset). Passive drift is counted (`passive_cap_drift_account_days`), and the RebalanceAgent sells the excess on its next decision. Targets use 95% of each cap (`cap_buffer`) to leave room. This is the standard regulatory distinction between active and passive breaches.

10. **"How do you know your accounting is right?"**
    Every account, every day: `NAV_t = NAV_{t−1} + Σ h·Δp + flows − costs`, held to a 1e-8 relative error (the measured maximum is ~1e-16), plus a state-completeness check (state = yesterday + today's events). The ledger is append-only and state is a pure fold of events, so `test_replay_from_disk_reproduces_every_account_exactly` rebuilds every account bit-for-bit from the JSONL file. Same seed gives a byte-identical `summary.json` (`test_same_seed_byte_identical_summary`).

**Likely follow-ups:** *Python can't enforce privacy.* True: anyone could import `_MINT_TOKEN`. The token and seal stop accidental and agent-level misuse, and the independent checker catches anything else. *Why synthetic data?* The CLI takes an external CSV (`make run-csv`); the generator exists to produce stress, suspension and crash conditions on demand. *Determinism across machines?* `summary.json` rounds to 10 decimals so last-bit BLAS differences don't change the bytes. Within a machine, outputs are exactly reproducible.
