# Design decisions

One line each: **choice**, the alternative, and why.

## Safety architecture
- **Agents propose, the gate disposes.** Alt: constraints inside the optimizer. Why: optimizers are complex and can't be fully trusted. A small pure gate is easy to test exhaustively, and it makes breaches structurally impossible rather than just unlikely.
- **Capability token + HMAC seal on `ApprovedOrderBatch`.** Alt: a convention like "only call execute after gate". Why: the executor rejects anything that isn't minted by the gate module, and tampered or replayed batches too. Python can't enforce true privacy, so the post-trade invariant checker is the third layer.
- **The invariant checker re-implements the rules independently** instead of calling the gate's functions. Why: a shared bug would otherwise pass both layers. This independence is what caught AI audit entry #1.
- **Resize before reject.** Alt: reject any non-compliant order. Why: the brief asks for it, and it keeps the portfolio moving toward target, since most violations are size problems.
- **Sells are blocked only for: malformed, short, suspended.** Alt: run sells through every rule. Why: a sale can only reduce risk. Blocking sales could trap a client in an unsuitable or over-cap position, or leave a withdrawal unfundable.
- **Caps are checked against a worst-case post-batch NAV** (see AI audit #1). Alt: re-verify the whole batch and iterate. Why: closed form, order-independent, provable.
- **Turnover limit binds buys only; sells count toward it but are never blocked.** Why: the same monotone-safety argument as above.
- **Liquidity reserve counts only cash** (not the liquid fund). Alt: count cash-like assets. Why: simplest, most conservative reading.
- **Pending withdrawals are earmarked:** the gate subtracts them from cash and NAV before sizing buys. Why: buys can never compete with a client's payout, and caps still hold after the payout.

## Timing and data
- **Decide on day t's close, fill at day t+1's close (+slippage).** Alt: fill at the same close. Why: filling at the price you decided on is subtle look-ahead.
- **The gate evaluates at execution time (t+1 prices).** Why: pre-trade compliance at routing time, with exact fill costs. That's realistic, and it's not look-ahead, because the trade happens at t+1.
- **`MarketView` holds a *copy* of rows up to t.** Alt: a numpy slice view. Why: a slice keeps `.base` pointing at the full array, so future data would still be reachable.
- **NaN or missing prices raise `DataError` with file:line.** Alt: forward-fill. Why: the brief says fail loudly. Suspension is modelled explicitly with a `tradable=0` column.
- **Assets without metadata fail safe** (risk 5, class `unclassified`, so no client can buy them). Alt: guess. Why: never infer suitability.
- **Fractional units.** Alt: integer lots. Why: mutual-fund style accounts, and it avoids rounding noise in the conservation proof.
- **Suspension instead of delisting** in the stress scenario (halt, then resume at a −25% gap). Why: it tests the "asset suspended while held" path without needing corporate-action accounting.

## Strategy
- **Risk parity for risk scores 1–2, mean-variance for 3–5.** Why: conservative clients shouldn't depend on noisy return forecasts. RP needs only the covariance. MVO uses forecasts for clients who accept risk.
- **Expected returns: 25% trailing mean + 75% cross-sectional mean.** Why: trailing means are very noisy, and heavy shrinkage stops MVO from chasing them.
- **Ledoit–Wolf on standardised returns (correlation toward identity).** Alt: LW toward a scaled identity on covariances. Why: asset vols differ ~50×, so a scaled-identity target would distort the variances themselves.
- **Rolling 126-day window + LW** instead of EWMA + LW. Why: the LW intensity formula is exact for equally weighted samples, and it's easier to defend.
- **Volatility targeting overlay** (target vol by risk score × RiskAgent multiplier). Why: one interpretable lever that ties the risk score, drawdown control and the cash-fund allocation together.
- **Drift band 4% + reoptimise every 21 days**, not daily. Why: avoids churn; costs are real in the simulation.
- **Targets use 95% of each cap (`cap_buffer`).** Why: room for price drift before a hard cap is touched.
- **Passive cap drift is monitored, not halting.** Why: it's caused by the market, not by a trade, so it isn't an executed breach. The RebalanceAgent sells on its next decision. Counts are reported.
- **RiskAgent drawdown uses a rolling 126-day peak of the TWR index.** Why: immune to cash flows, and a de-risked account isn't stuck forever below an old high.
- **Conservative clients get higher per-asset caps (0.5 for risk 1).** Why: with only two suitable assets (short G-sec, liquid fund), a 30% cap would force 40% idle cash.

## Engineering
- **Dataclasses, not pydantic.** Why: one fewer dependency, and frozen dataclasses are enough for typed immutable messages.
- **No scipy:** risk parity (CCD), projected-gradient MVO and the exact capped-simplex projection are in about 100 lines of NumPy. Why: fewer dependencies, and every line can be explained.
- **The Docker image runs as root.** Alt: a non-root user. Why: a host bind mount that Docker creates is root-owned and a non-root user can't write reports into it. The container needs no network and no secrets.
- **summary.json rounds floats to 10 decimals and has no timings.** Why: byte-identical across runs, and robust to last-bit BLAS differences between machines.
- **The brief PDF isn't committed** (gitignored). Why: we're not sure it may be redistributed in a public repo.
