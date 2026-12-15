"""Probabilistic and deflated Sharpe ratios (Bailey and López de Prado, 2012 and 2014).

All Sharpe ratios here are per period, not annualised: convert with
``sr_annual / sqrt(periods_per_year)`` and ``var_annual / periods_per_year``. Kurtosis is the
non-excess (Pearson) kurtosis, 3 for a normal distribution.

Checked against the worked example in "The Deflated Sharpe Ratio" (2014): annual SR 2.5 over
T = 1250 daily returns (250 a year), skewness -3, kurtosis 10, variance of the trials' annual
Sharpe ratios 0.5. With N = 100 trials DSR = 0.9004 ("only a 90% chance"); with N = 46,
0.9505, as printed in the paper.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe_moments(returns: ArrayLike) -> tuple[float, float, float, int]:
    """(per-period Sharpe ratio, skewness, Pearson kurtosis, number of returns)."""
    r = np.asarray(returns, dtype="float64")
    if r.ndim != 1 or r.size < 3 or not np.isfinite(r).all():
        raise ValueError("returns must be one-dimensional, finite, with at least 3 values")
    sd = r.std(ddof=1)
    if sd == 0:
        raise ValueError("returns have zero variance")
    return (
        float(r.mean() / sd),
        float(stats.skew(r)),
        float(stats.kurtosis(r, fisher=False)),
        int(r.size),
    )


def probabilistic_sharpe_ratio(
    sharpe: float,
    n: int,
    *,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    benchmark: float = 0.0,
) -> float:
    """P(true Sharpe > ``benchmark``) given an estimate from ``n`` returns, allowing for
    non-normal returns."""
    if n < 2:
        raise ValueError("need at least 2 returns")
    denominator = 1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2
    if denominator <= 0:
        raise ValueError("skewness and kurtosis give a non-positive variance")
    z = (sharpe - benchmark) * np.sqrt(n - 1) / np.sqrt(denominator)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """Expected maximum of ``n_trials`` Sharpe estimates when every true Sharpe is zero:
    the bar the best trial must clear (false strategy theorem)."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if var_sharpe < 0:
        raise ValueError("var_sharpe must be >= 0")
    if n_trials == 1:
        return 0.0
    z = (1.0 - EULER_GAMMA) * stats.norm.ppf(1.0 - 1.0 / n_trials) + EULER_GAMMA * stats.norm.ppf(
        1.0 - 1.0 / (n_trials * np.e)
    )
    return float(np.sqrt(var_sharpe) * z)


def deflated_sharpe_ratio(
    sharpe: float,
    n: int,
    *,
    n_trials: int,
    var_sharpe: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """P(true Sharpe > 0) for the best of ``n_trials`` trials whose Sharpe estimates have
    variance ``var_sharpe``: the PSR against the expected maximum under the null."""
    threshold = expected_max_sharpe(n_trials, var_sharpe)
    return probabilistic_sharpe_ratio(sharpe, n, skew=skew, kurtosis=kurtosis, benchmark=threshold)


def deflated_sharpe_from_returns(returns: ArrayLike, *, n_trials: int, var_sharpe: float) -> float:
    """DSR of the selected strategy's per-period returns."""
    sharpe, skew, kurtosis, n = sharpe_moments(returns)
    return deflated_sharpe_ratio(
        sharpe, n, n_trials=n_trials, var_sharpe=var_sharpe, skew=skew, kurtosis=kurtosis
    )
