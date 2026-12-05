# AI Assistance Audit Notes

Tooling: this codebase was written with **Claude Code (Claude Opus 5.5, Anthropic)** acting
as the implementing engineer, directed and reviewed by the candidate. Entries below are
real defects in AI-generated code, recorded as they were found. None are invented.

---

## 1. Concentration-cap bound ignored costs of *later* orders in the same batch

- **What was wrong:** the gate resized each BUY so that, after its own fill, the asset
  weight stayed at or below its cap: `(h + q)p <= cap * (E - q*d)`. The derivation
  accounted for that order's own slippage and fee, but not for the buys of *other*
  assets evaluated later in the same batch. Their costs also reduce NAV, which raises the
  weight of the asset bought earlier, so it can end up above its cap.
- **How it was found:** the independent post-trade invariant checker halted the first
  full `adversarial` run:
  `INVARIANT VIOLATION day=171 account=C045: asset cap: EQ_MID 0.350033 > 0.35`.
  The RogueAgent's oversized buys put several large buys into one batch, which made
  the effect big enough to see (3.3e-5 above the cap, far above float noise).
  `base` and `stress` had passed, because their batches are small.
- **Diagnosis:** a per-order bound that is correct in isolation is not correct for a
  sequence: a later order can break a constraint that an earlier order was sized
  against. This is a composition bug, and per-rule unit tests would not catch it.
- **Fix:** caps are now checked against a worst-case NAV floor for the whole batch:
  `F = (NAV - pending) - kappa * max(cash - pending, 0)`, where
  `kappa = 1 - 1/((1+slippage)(1+fee))` is the largest fraction of spent cash that costs
  can destroy. Every later buy is bounded by the free cash, so NAV can never fall below
  `F`. A cap that holds against `F` therefore holds after any remaining orders. The bound
  became `q <= (cap*F - h p) / p`, which is simpler and provably order-independent.
  Regression coverage: `test_batch_of_buys_respects_caps_after_all_costs` and the
  Hypothesis property `test_multi_buy_batches_respect_caps_after_all_costs` (see entry 2).
- **Commit:** first committed already fixed, in the initial implementation commit
  ("Implement APMS end to end..."). The buggy version never reached git.

---

## 2. The AI-written property test was too weak to catch entry 1

- **What was wrong:** the first Hypothesis test (`test_gate_never_approves_a_violation`)
  draws fully random profiles, states and malicious batches, and it passed 600 examples.
  But random class caps leave most classes capped at 0, and random batches are mostly
  rejected. The path where entry 1 lives (several large buys, all resized *and approved*
  in one batch, with non-trivial costs) almost never came up.
- **How it was found:** mutation check. We re-inserted the buggy cap formula from
  entry 1 into the gate and ran the property suite: it **still passed**. A safety test
  that passes on known-broken code gives false confidence.
- **Diagnosis:** wide random generation is not the same as covering the risky path.
  The generator spent its budget on inputs the gate rejects early.
- **Fix:** added a targeted generator, `clean_multi_buy`. Every buy passes the hard rules
  (all classes capped > 0, suitable, unrestricted, tradable), there are 2–5 distinct huge
  buys per batch, and costs are between 0.1% and 2%. Against the mutant it fails at once,
  with the falsifying example `4922.48 <= 0.5 * 9694.67`. Against the real gate it
  passes 400 examples. The broad test is kept for malformed and malicious input coverage.
- **Commit:** "Add gate, capability and property tests" (this commit series).

---

## 3. Price loader silently reordered the asset universe

- **What was wrong:** `load_prices` built the asset list with `sorted(...)`, so an external
  CSV's assets came back in alphabetical order, not file order. That's not a numerical
  error in itself, but it was a silent change to the input. Any column-indexed comparison
  with the source (or with a metadata order a user relies on) would be wrong.
- **How it was found:** `test_csv_roundtrip` (write the synthetic market to CSV, load it
  back, compare) failed on `np.array_equal(back.prices, m.prices)`.
- **Fix:** keep first-appearance order (`dict.fromkeys`). Dates are still sorted, but are
  now validated as ISO `YYYY-MM-DD` first, so sorting strings is guaranteed to be
  chronological (a non-ISO date raises `DataError` with file:line).
- **Commit:** "Add market, ledger, invariant, scenario and edge-case tests".

---

## 4. Equal-weight baseline divided 0/0 for a client with no eligible assets

- **What was wrong:** `rebalanced_returns` assumed at least one allowed asset. With an
  external two-asset universe, a client whose profile allows neither asset gets all-zero
  weights, and the baseline computed `0/0`.
- **How it was found:** `test_cli_external_prices_and_bad_data_exit_code`. The CLI runs with
  `np.seterr(all="raise")` precisely so that NaNs crash instead of spreading, and the run
  failed with `FloatingPointError: invalid value encountered in scalar divide`.
  Without that setting it would have silently written NaN metrics into the report.
- **Fix:** no allowed asset means the baseline holds all cash, so its returns are 0 (an
  explicit guard), and the docstring states it.
- **Commit:** "Add market, ledger, invariant, scenario and edge-case tests".

---

## 5. Design flaw: every client's portfolio was nearly the same (bond-heavy)

- **What was wrong:** the AI-designed PortfolioAgent used risk parity plus a vol-target
  overlay that could only scale risk *down*. Risk parity's sleeve volatility (~4–5%) was
  below every client's target (4–18%), so the overlay never bound. Aggressive (risk 5) and
  conservative clients both ended up ~50% government bonds, with under 10% equity. All
  invariants held, so no test failed: the system was compliant but did not serve the
  clients' stated risk appetite.
- **How it was found:** by reading the generated report (the "allocation by asset class"
  chart), not by a test. A first benchmark also showed the system ~2.3%/yr behind its own
  buy-and-hold baseline.
- **Diagnosis:** an optimiser objective was mis-specified: "volatility ≤ target" was coded
  where "volatility ≈ target" was meant. A second, smaller issue: weight trimmed by caps
  went to idle cash (~15% of the book) instead of the cash-like fund.
- **Fix:** two-sided targeting (`optim.tilt_to_target_vol`) tilts the sleeve toward
  w_i ∝ σ_i until expected vol equals the target, using the positive root of a convex
  quadratic. Cap overflow spills into the cash-like fund. Equity share went from ~8% to
  ~22% and idle cash from ~15% to ~7% (about the reserves). Base-scenario median Sharpe
  went from about −0.04 to about 0.52. Unit test: `test_tilt_to_target_vol_hits_target_or_endpoint`.
- **Lesson:** invariant tests prove safety, not suitability-in-spirit. The reports are part
  of the verification loop.
- **Commit:** "Two-sided vol targeting, cap spill to cash fund, benchmarks, docs".

---

## 6. Wrong assumption: "rounding to 10 decimals makes output platform-independent"

- **What was wrong:** the AI rounded summary floats to 10 *decimal places* and claimed in
  DECISIONS.md that this absorbs last-bit numeric differences between machines.
  It doesn't for large values (INR sums around 1e8), and the summary also contained a
  pure float-noise value (the maximum conservation error, ~5e-16).
- **How it was found:** final verification. A fresh clone was built and run in the Linux
  Docker container and its `summary.json` was compared byte-for-byte with the Windows
  host's. `total_costs` differed at the 13th significant digit
  (`378152.2243683058` vs `378152.224368306`), and the conservation error differed
  (5.06e-16 vs 4.99e-16).
- **Fix:** round to 12 *significant figures*. Report the conservation error as its
  order of magnitude (`log10` ceiling = −15) plus a `conservation_within_1e-8` flag; the
  exact value stays in the HTML report and benchmarks. After the fix, all four summary
  files are byte-identical between the Linux container and Windows.
- **Commit:** "Round summary floats to 12 significant figures..." and "summary.json:
  report conservation error magnitude...".

---

## 7. Judgment flaw: a default that the AI's own evidence did not support

- **What was wrong:** the AI ran a held-out ablation over `mvo_blend` ∈ {1, 0.5, 0.25, 0}.
  Pure risk parity (0) won on return, Sharpe and turnover in both base and stress. The AI
  still shipped 0.25 and justified it with prose ("keeps a bounded return tilt for
  aggressive clients") that no number supported.
- **How it was found:** a final critical review before the defense, asking "what would a
  strict reviewer attack?". The DEFENSE.md answer also still quoted a pre-fix number
  (MVO "costs about 1.2%/yr").
- **Fix:** default changed to `mvo_blend: 0`. The MVO path is skipped entirely when the blend
  is 0, which also removed the solver from the hot path. The MVO code stays tested and
  configurable. DECISIONS, DEFENSE, README and SUBMISSION were regenerated from the new
  `make bench` output.
- **Lesson:** a pre-registered ablation only means something if the decision follows it.
