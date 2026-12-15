"""Stationary block bootstrap (Politis and Romano, 1994) over dates.

The statistic is computed from a resample of *date positions*, so for a panel every stock is
resampled on the same dates and cross-sectional correlation is preserved. Block lengths are
geometric with the given mean; ``optimal_block_size`` uses the Politis-White (2004) rule.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from arch.bootstrap import StationaryBootstrap, optimal_block_length
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    low: float
    high: float
    draws: np.ndarray
    block_size: float


def optimal_block_size(series: ArrayLike) -> float:
    """Politis-White optimal mean block length for the stationary bootstrap (at least 1)."""
    x = np.asarray(series, dtype="float64")
    if x.ndim != 1 or x.size < 10 or not np.isfinite(x).all():
        raise ValueError("series must be one-dimensional, finite, with at least 10 values")
    value = float(optimal_block_length(x)["stationary"].iloc[0])
    return max(1.0, value) if math.isfinite(value) else 1.0


def stationary_bootstrap(
    statistic: Callable[[np.ndarray], float],
    n_obs: int,
    *,
    block_size: float,
    reps: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile confidence interval for ``statistic(positions)``.

    ``statistic`` receives an integer array of date positions (with repeats) and returns a
    number; it is called once on ``arange(n_obs)`` for the point estimate.
    """
    if n_obs < 2:
        raise ValueError("need at least 2 observations")
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    positions = np.arange(n_obs)
    sampler = StationaryBootstrap(block_size, positions, seed=seed)
    draws = np.array([statistic(data[0][0]) for data in sampler.bootstrap(reps)], dtype=float)
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(float(statistic(positions)), float(low), float(high), draws, block_size)
