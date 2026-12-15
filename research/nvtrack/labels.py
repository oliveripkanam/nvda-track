"""The labels of docs/PREREGISTRATION.md §3, for every decision of a weekly schedule.

Decision t trades at the close of ``schedule.starts[t]``; holding period k runs from trade k
to trade k+1. Each label covers the next ``HORIZON`` periods, so it ends at the close of
``schedule.ends[t + HORIZON - 1]``:

* ``y_ret``: the sum of the 13 weekly excess returns (asset minus T-bills), the excess
  return of a position rebalanced weekly;
* ``y_up``: 1 if the asset compounded to more than T-bills over those periods;
* ``y_rv``: the mean squared daily log return over the label's sessions;
* ``y_dd``: 1 if a daily close fell more than ``DRAWDOWN`` below its running peak, the peak
  starting at the trade's close.

A label is missing if any of its days is (or if the data end first). Compute labels on data
already cut at the end of the period being studied, so none reaches past it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nvtrack.schedule import Schedule, period_returns

HORIZON = 13
DRAWDOWN = 0.20


@dataclass(frozen=True)
class Labels:
    y_ret: pd.DataFrame  # decisions x assets
    y_up: pd.DataFrame
    y_rv: pd.DataFrame
    y_dd: pd.DataFrame
    label_end: pd.Series  # per decision: the close the label ends at (NaT past the data)


def _forward_sum(values: np.ndarray, horizon: int) -> np.ndarray:
    """Sum of rows t .. t + horizon - 1 for each t; NaN if any is missing or past the end."""
    n = values.shape[0]
    out = np.full(values.shape, np.nan)
    if n < horizon:
        return out
    valid = np.isfinite(values)
    zeros = np.zeros((1, *values.shape[1:]))
    total = np.concatenate([zeros, np.cumsum(np.where(valid, values, 0.0), axis=0)])
    count = np.concatenate([zeros, np.cumsum(valid, axis=0)])
    window_total = total[horizon:] - total[:-horizon]
    window_count = count[horizon:] - count[:-horizon]
    out[: n - horizon + 1] = np.where(window_count == horizon, window_total, np.nan)
    return out


def make_labels(
    daily: pd.DataFrame,
    risk_free: pd.Series,
    schedule: Schedule,
    *,
    horizon: int = HORIZON,
    drawdown: float = DRAWDOWN,
) -> Labels:
    """Labels for every decision of ``schedule`` (built on ``daily``'s sessions)."""
    decisions = schedule.decisions
    asset = period_returns(daily, schedule.starts, schedule.ends).to_numpy()
    bills = period_returns(
        risk_free.reindex(daily.index).to_frame("rf"), schedule.starts, schedule.ends
    )["rf"].to_numpy()
    excess = asset - bills[:, None]
    log_excess = np.log1p(asset) - np.log1p(bills)[:, None]
    y_ret = _forward_sum(excess, horizon)
    up = _forward_sum(log_excess, horizon)
    y_up = np.where(np.isfinite(up), (up > 0).astype("float64"), np.nan)

    n = len(decisions)
    end_dates = pd.Series(pd.NaT, index=decisions, dtype="datetime64[us]")
    last = np.arange(n) + horizon - 1
    inside = last < n
    end_dates.iloc[np.flatnonzero(inside)] = schedule.ends[last[inside]]

    log_daily = np.log1p(daily.to_numpy(dtype="float64"))
    first = daily.index.get_indexer(schedule.starts)  # the trade's close
    final = np.full(n, -1)
    final[inside] = daily.index.get_indexer(schedule.ends[last[inside]])
    threshold = -np.log1p(-drawdown)
    y_rv = np.full(asset.shape, np.nan)
    y_dd = np.full(asset.shape, np.nan)
    for t in np.flatnonzero(inside):
        window = log_daily[first[t] + 1 : final[t] + 1]  # sessions after the trade, to the end
        complete = np.isfinite(window).all(axis=0)
        if not complete.any():
            continue
        path = np.vstack([np.zeros(window.shape[1]), np.cumsum(window, axis=0)])
        fall = (np.maximum.accumulate(path, axis=0) - path).max(axis=0)
        y_rv[t] = np.where(complete, np.mean(window**2, axis=0), np.nan)
        y_dd[t] = np.where(complete, (fall > threshold).astype("float64"), np.nan)

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=decisions, columns=daily.columns)

    return Labels(frame(y_ret), frame(y_up), frame(y_rv), frame(y_dd), end_dates)
