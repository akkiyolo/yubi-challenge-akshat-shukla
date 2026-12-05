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
  Regression coverage: the Hypothesis property test generates multi-order malicious
  batches and asserts that the final post-batch state respects every cap.
- **Commit:** first committed already fixed, in the initial implementation commit
  ("Implement APMS end to end..."). The buggy version never reached git.
