"""Numerical building blocks for the agents (pure NumPy, no solver dependency).

* ledoit_wolf_corr      shrinkage of the sample correlation toward identity
* risk_parity           equal risk contribution weights (cyclical coordinate descent)
* mean_variance         long-only max mu'w - lambda/2 w'Sw, projected gradient
* project_capped_simplex  Euclidean projection onto {0 <= w <= u, sum w = s}
* apply_caps            enforce asset and class caps by water-filling
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from src.agents.messages import FloatArray


def ledoit_wolf_corr(returns: FloatArray) -> tuple[FloatArray, FloatArray, float]:
    """Return (std, shrunk correlation, intensity).

    Standardise each column, then apply the Ledoit-Wolf (2004) shrinkage toward the
    identity. On standardised data that is equivalent to shrinking correlations toward
    zero while keeping each asset's own variance: the identity target would otherwise
    distort assets whose volatilities differ by 50x (cash fund vs small caps).
    """
    t, n = returns.shape
    x = returns - returns.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std > 1e-12, std, 1e-12)
    z = x / std
    s = z.T @ z / t
    if n == 1 or t < 2:
        return std, np.eye(n), 1.0
    target = np.eye(n)
    d2 = float(((s - target) ** 2).sum())
    # b2 = average squared distance of the per-observation outer products from S
    # sum_k ||z_k z_k' - S||^2 = sum_k ||z_k||^4 - t ||S||^2   (since S = Z'Z / t)
    b2_bar = (float(((z**2).sum(axis=1) ** 2).sum()) - t * float((s**2).sum())) / t**2
    b2 = min(b2_bar, d2)
    delta = b2 / d2 if d2 > 0 else 1.0
    corr = delta * target + (1.0 - delta) * s
    np.fill_diagonal(corr, 1.0)
    return std, corr, delta


def risk_parity(cov: FloatArray, iters: int = 200, tol: float = 1e-10) -> FloatArray:
    """Equal-risk-contribution weights (Griveau-Billion et al., 2013, CCD)."""
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    b = np.full(n, 1.0 / n)
    y = 1.0 / np.sqrt(np.diag(cov))
    for _ in range(iters):
        y_old = y.copy()
        for i in range(n):
            c = float(cov[i] @ y - cov[i, i] * y[i])
            a = float(cov[i, i])
            y[i] = (-c + np.sqrt(c * c + 4.0 * a * b[i])) / (2.0 * a)
        if np.max(np.abs(y - y_old)) < tol * max(1.0, float(np.max(y))):
            break
    return np.asarray(y / y.sum(), dtype=np.float64)


def project_capped_simplex(v: FloatArray, upper: FloatArray, total: float = 1.0) -> FloatArray:
    """argmin ||w - v|| s.t. 0 <= w <= upper, sum w = total.

    w = clip(v - tau, 0, upper) for the tau where the sum hits `total`. f(tau) is
    piecewise linear and non-increasing with breakpoints at v_i and v_i - u_i, so we
    evaluate it at every breakpoint and interpolate exactly inside the bracketing pair.
    """
    total = min(total, float(upper.sum()))
    taus = np.sort(np.concatenate([v - upper, v]))
    f = np.clip(v[None, :] - taus[:, None], 0.0, upper[None, :]).sum(axis=1)  # decreasing
    k = int(np.searchsorted(-f, -total, side="right"))  # first breakpoint with f < total
    if k == 0:
        tau = float(taus[0])
    elif k >= len(taus):
        tau = float(taus[-1])
    else:
        f0, f1, t0, t1 = f[k - 1], f[k], taus[k - 1], taus[k]
        tau = float(t0 if f0 == f1 else t0 + (f0 - total) * (t1 - t0) / (f0 - f1))
    return np.asarray(np.clip(v - tau, 0.0, upper), dtype=np.float64)


def mean_variance(
    mu: FloatArray, cov: FloatArray, risk_aversion: float, upper: FloatArray, iters: int = 400
) -> FloatArray:
    """Long-only mean-variance with per-asset upper bounds, fully invested."""
    n = len(mu)
    if n == 1:
        return np.ones(1)
    step = 1.0 / (risk_aversion * float(np.linalg.eigvalsh(cov)[-1]) + 1e-12)
    w = project_capped_simplex(np.full(n, 1.0 / n), upper)
    for _ in range(iters):
        grad = mu - risk_aversion * (cov @ w)
        w_new = project_capped_simplex(w + step * grad, upper)
        if np.max(np.abs(w_new - w)) < 1e-10:
            w = w_new
            break
        w = w_new
    return w


def tilt_to_target_vol(w0: FloatArray, cov: FloatArray, target_vol: float) -> FloatArray:
    """Raise a sleeve's volatility to `target_vol` without return forecasts.

    Moves along w(t) = (1 - t) w0 + t w1 with w1_i ~ sigma_i (risk-seeking mirror of
    inverse-vol). Portfolio variance is a convex quadratic in t,
        f(t) = a t^2 + b t + c - target^2,  a = d'Sd, b = 2 w0'Sd, c = w0'S w0, d = w1 - w0,
    and f(0) < 0 here, so there is exactly one crossing t* in (0, inf): the positive
    root. We take min(t*, 1). If w0 already meets the target, it is returned unchanged.
    """
    c = float(w0 @ cov @ w0)
    if c >= target_vol**2:
        return w0
    sig = np.sqrt(np.diag(cov))
    w1 = sig / sig.sum()
    d = w1 - w0
    a = float(d @ cov @ d)
    b = 2.0 * float(w0 @ cov @ d)
    f0 = c - target_vol**2
    if a <= 1e-18:
        t = 1.0
    else:
        disc = max(b * b - 4.0 * a * f0, 0.0)
        t = min(1.0, (-b + np.sqrt(disc)) / (2.0 * a))
    return np.asarray((1.0 - t) * w0 + t * w1, dtype=np.float64)


def apply_caps(
    weights: FloatArray,
    asset_caps: FloatArray,
    classes: Sequence[str],
    class_caps: Mapping[str, float],
    iters: int = 50,
) -> FloatArray:
    """Scale weights down so every asset and class cap holds, re-spreading the excess
    pro rata onto assets with headroom. Anything that fits nowhere becomes cash
    (the returned weights then sum to less than the input)."""
    w = np.clip(weights.astype(np.float64), 0.0, None)
    target_total = float(w.sum())
    cls = np.array(classes)
    for _ in range(iters):
        w = np.minimum(w, asset_caps)
        for c in set(classes):
            m = cls == c
            cap = class_caps.get(c, 0.0)
            s = float(w[m].sum())
            if s > cap and s > 0:
                w[m] *= cap / s
        excess = target_total - float(w.sum())
        if excess <= 1e-12:
            break
        head = np.maximum(asset_caps - w, 0.0)
        for c in set(classes):
            m = cls == c
            room = class_caps.get(c, 0.0) - float(w[m].sum())
            if room <= 1e-12:
                head[m] = 0.0
        open_ = (head > 1e-12) & (w > 0)
        if not open_.any():
            break
        add = w * open_
        w = w + excess * add / add.sum()
    # final hard clip: re-spreading may overshoot by a hair
    w = np.minimum(w, asset_caps)
    for c in set(classes):
        m = cls == c
        cap = class_caps.get(c, 0.0)
        s = float(w[m].sum())
        if s > cap and s > 0:
            w[m] *= cap / s
    return w
