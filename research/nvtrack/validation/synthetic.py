"""Synthetic markets for testing the tester (PLAN.md §7.7).

Returns follow GARCH(1,1) with Student-t shocks, so they have fat tails and volatility
clustering like real stock returns. Signals of known strength are injected by mixing the
standardised forward return with noise. A truncation check catches features that peek at
the future: a feature at time t must not change when data after t is removed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np


def garch_t_returns(
    n_periods: int,
    n_assets: int = 1,
    *,
    mean: float = 0.0004,
    daily_vol: float = 0.02,
    alpha: float = 0.08,
    beta: float = 0.90,
    nu: float = 5.0,
    seed: int = 0,
) -> np.ndarray:
    """An n_periods x n_assets matrix of GARCH(1,1) returns with unit-variance t(nu) shocks."""
    if not (alpha >= 0 and beta >= 0 and alpha + beta < 1):
        raise ValueError("need alpha, beta >= 0 and alpha + beta < 1")
    if nu <= 2:
        raise ValueError("nu must be > 2 for finite variance")
    rng = np.random.default_rng(seed)
    unconditional = daily_vol**2
    omega = unconditional * (1 - alpha - beta)
    shocks = rng.standard_t(nu, size=(n_periods, n_assets)) * np.sqrt((nu - 2) / nu)
    returns = np.empty((n_periods, n_assets))
    variance = np.full(n_assets, unconditional)
    for t in range(n_periods):
        innovation = np.sqrt(variance) * shocks[t]
        returns[t] = mean + innovation
        variance = omega + alpha * innovation**2 + beta * variance
    return returns


def forward_returns(returns: np.ndarray, horizon: int) -> np.ndarray:
    """Sum of the next ``horizon`` returns after each period (NaN where incomplete). Row t is
    the label for a decision taken at the end of period t."""
    r = np.asarray(returns, dtype="float64")
    out = np.full(r.shape, np.nan)
    totals = np.cumsum(np.concatenate([np.zeros((1, *r.shape[1:])), r]), axis=0)
    out[: r.shape[0] - horizon] = totals[horizon + 1 :] - totals[1 : r.shape[0] - horizon + 1]
    return out


def ar1_noise(shape: tuple[int, ...], persistence: float, seed: int = 0) -> np.ndarray:
    """Unit-variance Gaussian AR(1) noise along the first axis, started from its stationary
    distribution (persistence 0 gives independent draws)."""
    if not 0 <= persistence < 1:
        raise ValueError("persistence must be in [0, 1)")
    shocks = np.random.default_rng(seed).standard_normal(shape)
    if persistence == 0:
        return shocks
    out = np.empty_like(shocks)
    out[0] = shocks[0]
    scale = np.sqrt(1.0 - persistence**2)
    for t in range(1, shape[0]):
        out[t] = persistence * out[t - 1] + scale * shocks[t]
    return out


def inject_signal(
    target: np.ndarray, ic: float, seed: int = 0, *, persistence: float = 0.0
) -> np.ndarray:
    """A feature whose population correlation with ``target`` is ``ic``: the standardised
    target times ic plus independent unit-variance noise, AR(1) with the given persistence
    along the first axis (real features move slowly). NaNs in the target stay NaN."""
    if not -1 <= ic <= 1:
        raise ValueError("ic must be in [-1, 1]")
    y = np.asarray(target, dtype="float64")
    z = (y - np.nanmean(y, axis=0)) / np.nanstd(y, axis=0)
    noise = ar1_noise(y.shape, persistence, seed)
    return ic * z + np.sqrt(1 - ic**2) * noise


def trailing_mean(series: np.ndarray, window: int) -> np.ndarray:
    """Mean of the last ``window`` values up to and including t (uses no future data)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    x = np.asarray(series, dtype="float64")
    out = np.full(x.shape, np.nan)
    totals = np.cumsum(np.concatenate([[0.0], x]))
    out[window - 1 :] = (totals[window:] - totals[:-window]) / window
    return out


def centred_mean(series: np.ndarray, window: int) -> np.ndarray:
    """A deliberately leaky feature: a moving average centred on t, so it uses future data."""
    half = window // 2
    shifted = trailing_mean(series, window)
    out = np.full(shifted.shape, np.nan)
    out[: max(shifted.size - half, 0)] = shifted[half:]  # empty when the series is short
    return out


def truncation_mismatches(
    feature: Callable[[np.ndarray], np.ndarray],
    series: np.ndarray,
    check_points: Iterable[int],
    *,
    atol: float = 1e-12,
) -> list[int]:
    """Points t where ``feature`` computed on data up to t differs from the full-data value.
    Any mismatch means the feature uses information from after t."""
    x = np.asarray(series)
    full = feature(x)
    bad = []
    for t in check_points:
        partial = feature(x[: t + 1])
        same = np.isclose(partial[t], full[t], atol=atol, rtol=0.0) or (
            np.isnan(partial[t]) and np.isnan(full[t])
        )
        if not same:
            bad.append(int(t))
    return bad
