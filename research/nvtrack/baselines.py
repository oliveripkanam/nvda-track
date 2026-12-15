"""The baseline rules of PLAN.md §6.3. None is fitted; each is fixed here before results.

Every rule turns one asset's daily total returns, up to and including a decision's session,
into a target exposure between 0 and 1. Nothing after the decision is used (the tests check
this by cutting the data off at each decision). Rules run on each unbroken stretch of an
asset's data separately and are scored only after ``WARMUP`` sessions of it.

* ``buy_and_hold``: always 1.
* ``sma_200``: 1 when the close is above its 200-session simple moving average, else 0.
* ``sma_10_months``: 1 when the close is above the average of the last 10 month-end closes
  before the decision's own month, else 0 (a weekly version of the 10-month rule).
* ``tsmom_12_1``: 1 when the return from 12 months (252 sessions) to 1 month (21 sessions)
  before the decision beat the T-bill return over the same window, else 0.
* ``trailing_stop_<x>``: starts invested; exits when the close is at least x below the
  highest close since it last entered, and re-enters when the close is at least x above the
  lowest close since it last exited. Checked at decisions only; highs and lows use every
  daily close in between.
* ``vol_target``: min(1, s* / s), where s is the annualised standard deviation of the last
  21 daily returns and s* the median of s over the asset's history so far.

Closes are total-return levels (dividends reinvested), which is what the data provide.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

WARMUP = 252  # sessions of an unbroken stretch every rule may use before it is scored
SESSIONS_PER_YEAR = 252

# rule(daily returns, daily risk-free returns, is-decision flags, session dates) -> exposure
# per session (only the values at decision sessions are used). Inputs hold no missing values.
Rule = Callable[[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex], np.ndarray]


def _level(returns: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 + returns)


def buy_and_hold(r: np.ndarray, rf: np.ndarray, decide: np.ndarray, days: pd.DatetimeIndex):
    return np.ones(r.size)


def sma_200(r: np.ndarray, rf: np.ndarray, decide: np.ndarray, days: pd.DatetimeIndex):
    level = pd.Series(_level(r))
    average = level.rolling(200, min_periods=200).mean().to_numpy()
    return np.where(np.isnan(average), np.nan, (level.to_numpy() > average).astype("float64"))


def sma_10_months(r: np.ndarray, rf: np.ndarray, decide: np.ndarray, days: pd.DatetimeIndex):
    level = pd.Series(_level(r), index=days)
    month = days.to_period("M")
    month_end = level.groupby(month).last()  # the last close in each month of the data
    # mean of the 10 month-ends before each month (the month itself isn't over yet)
    before = month_end.rolling(10, min_periods=10).mean().shift(1)
    average = before.reindex(month).to_numpy()
    return np.where(np.isnan(average), np.nan, (level.to_numpy() > average).astype("float64"))


def tsmom_12_1(r: np.ndarray, rf: np.ndarray, decide: np.ndarray, days: pd.DatetimeIndex):
    out = np.full(r.size, np.nan)
    if r.size <= 252:
        return out
    level, cash = _level(r), _level(rf)
    now = np.arange(252, r.size)
    asset = level[now - 21] / level[now - 252]
    bills = cash[now - 21] / cash[now - 252]
    out[now] = (asset > bills).astype("float64")
    return out


def vol_target(r: np.ndarray, rf: np.ndarray, decide: np.ndarray, days: pd.DatetimeIndex):
    vol = pd.Series(r).rolling(21, min_periods=21).std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR)
    typical = vol.expanding(min_periods=1).median()
    vol, typical = vol.to_numpy(), typical.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(vol > 0, typical / vol, 1.0)
    return np.where(np.isnan(vol), np.nan, np.minimum(1.0, ratio))


def trailing_stop(x: float) -> Rule:
    if not 0.0 < x < 1.0:
        raise ValueError("the stop distance must be between 0 and 1")

    def rule(r: np.ndarray, rf: np.ndarray, decide: np.ndarray, days: pd.DatetimeIndex):
        level = _level(r)
        out = np.full(r.size, np.nan)
        invested, extreme, previous = True, -np.inf, -1
        for i in np.flatnonzero(decide):
            window = level[previous + 1 : i + 1]  # every close since the last decision
            if invested:
                extreme = max(extreme, window.max())  # highest close since entering
                if level[i] <= (1.0 - x) * extreme:
                    invested, extreme = False, level[i]
            else:
                extreme = min(extreme, window.min())  # lowest close since exiting
                if level[i] >= (1.0 + x) * extreme:
                    invested, extreme = True, level[i]
            out[i] = 1.0 if invested else 0.0
            previous = i
        return out

    rule.__name__ = f"trailing_stop_{round(x * 100)}"
    return rule


RULES: dict[str, Rule] = {
    "buy_and_hold": buy_and_hold,
    "sma_200": sma_200,
    "sma_10_months": sma_10_months,
    "tsmom_12_1": tsmom_12_1,
    "trailing_stop_15": trailing_stop(0.15),
    "trailing_stop_25": trailing_stop(0.25),
    "trailing_stop_35": trailing_stop(0.35),
    "vol_target": vol_target,
}

# each rule's settings, as recorded in the trial registry
PARAMS: dict[str, dict[str, object]] = {
    "buy_and_hold": {},
    "sma_200": {"window_sessions": 200},
    "sma_10_months": {"months": 10},
    "tsmom_12_1": {"lookback_sessions": 252, "skip_sessions": 21},
    "trailing_stop_15": {"stop": 0.15},
    "trailing_stop_25": {"stop": 0.25},
    "trailing_stop_35": {"stop": 0.35},
    "vol_target": {"window_sessions": 21, "target": "expanding median"},
}

# rules whose exposure is always 0 or 1
LONG_OR_FLAT = (
    "sma_200",
    "sma_10_months",
    "tsmom_12_1",
    "trailing_stop_15",
    "trailing_stop_25",
    "trailing_stop_35",
)


def segments(valid: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) of each run of True values."""
    flags = np.concatenate([[False], np.asarray(valid, dtype=bool), [False]])
    edges = np.flatnonzero(flags[1:] != flags[:-1])
    return list(zip(edges[::2], edges[1::2], strict=True))


def exposures(
    rule: Rule,
    returns: pd.DataFrame,
    risk_free: pd.Series,
    decisions: pd.DatetimeIndex,
) -> pd.DataFrame:
    """The exposure each asset's rule decides at each decision date: NaN where the asset has
    no data, or has had fewer than ``WARMUP`` unbroken sessions by then."""
    out = pd.DataFrame(np.nan, index=pd.DatetimeIndex(decisions), columns=returns.columns)
    decide = returns.index.isin(decisions)
    cash = risk_free.reindex(returns.index).to_numpy(dtype="float64")
    for column in returns.columns:
        values = returns[column].to_numpy(dtype="float64")
        for start, stop in segments(np.isfinite(values)):
            if stop - start <= WARMUP:
                continue
            rf = cash[start:stop]
            if not np.isfinite(rf).all():
                raise ValueError(f"{column}: no risk-free rate for some sessions")
            days = returns.index[start:stop]
            decided = decide[start:stop]
            weights = rule(values[start:stop], rf, decided, days)
            scored = decided & (np.arange(stop - start) >= WARMUP)
            out.loc[days[scored], column] = weights[scored]
    return out
