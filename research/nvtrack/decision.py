"""The decision layer of docs/PREREGISTRATION.md §6: forecasts to a weekly target exposure.

For each asset, on each forecast path (one CPCV path, or the walk-forward forecasts):

1. R_t = mean forecast / variance forecast of the 13-week excess return;
2. N_t = the median of R over this path's decisions so far (at least ``MIN_NORMAL`` of them);
3. q_t = min(1, max(0, R_t / N_t)) if N_t > 0, else 0;
4. the target is q_t rounded to the nearest 25% step;
5. the position moves only when the target differs from it at two consecutive decisions,
   and then to the latest target. Where a forecast is missing there is no position; the
   next stretch of forecasts starts at its first target.

Arrays are decisions x series (an asset on a path, or anything else that is decided
separately); every step is the same in backtests and live.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_NORMAL = 52  # decisions before the normal (and so the asset) counts
STEPS = 4  # 0, 25, 50, 75 and 100%


def ratio(mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Forecast excess return per unit of forecast variance; NaN where either is missing or
    the variance isn't positive."""
    mean = np.asarray(mean, dtype="float64")
    variance = np.asarray(variance, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = mean / variance
    out[~(np.isfinite(out) & (variance > 0))] = np.nan
    return out


def targets(ratios: np.ndarray, min_normal: int = MIN_NORMAL) -> np.ndarray:
    """Steps 2-4: each column's ratio over its running median, clipped and rounded."""
    r = np.asarray(ratios, dtype="float64")
    normal = pd.DataFrame(r).expanding(min_periods=min_normal).median().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(normal > 0, np.clip(r / normal, 0.0, 1.0), 0.0)
    q[~(np.isfinite(r) & np.isfinite(normal))] = np.nan
    return np.floor(STEPS * q + 0.5) / STEPS


def hysteresis(target: np.ndarray) -> np.ndarray:
    """Step 5, for each column over time."""
    target = np.asarray(target, dtype="float64")
    out = np.full(target.shape, np.nan)
    position = np.full(target.shape[1:], np.nan)
    previous = np.full(target.shape[1:], np.nan)
    for t in range(target.shape[0]):
        now = target[t]
        valid = np.isfinite(now)
        held = np.isfinite(position)
        fresh = valid & ~held
        with np.errstate(invalid="ignore"):
            move = valid & held & (now != position) & (previous != position)
        position = np.where(fresh | move, now, position)
        position = np.where(valid, position, np.nan)
        previous = np.where(valid, now, np.nan)
        out[t] = position
    return out


def exposures(mean: np.ndarray, variance: np.ndarray, min_normal: int = MIN_NORMAL) -> np.ndarray:
    """The full layer: positions (decisions x series) from mean and variance forecasts."""
    return hysteresis(targets(ratio(mean, variance), min_normal))
