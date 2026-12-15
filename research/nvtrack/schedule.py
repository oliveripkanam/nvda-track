"""Weekly decision schedule (PLAN.md §6.1).

A decision is made after the last session of each calendar week (Friday, or earlier in a
holiday week; before 1952 a Saturday session starts the next week), from data available by
then. Backtests trade at the close of the next session (``lag=1``); a stress test waits one
more session (``lag=2``).

Holding period k runs from the close of trade k to the close of trade k+1, so the periods tile
time with no gaps or overlaps. Between a decision and its trade the previous exposure is
still held, and that day belongs to the previous period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Schedule:
    decisions: pd.DatetimeIndex  # last session of the week: the rule decides after its close
    starts: pd.DatetimeIndex  # the trade, at this session's close; the period starts here
    ends: pd.DatetimeIndex  # the next trade; the period's return runs to this close
    lag: int

    def __len__(self) -> int:
        return len(self.decisions)


def _sessions(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    days = pd.DatetimeIndex(sessions)
    if not (days.is_unique and days.is_monotonic_increasing):
        raise ValueError("sessions must be unique and sorted")
    return days


def weekly_decisions(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last session of each week (weeks end on Friday). The final week counts only if
    the sessions run to its end, which they can't show: end the data on a week's last
    session."""
    days = _sessions(sessions)
    if len(days) == 0:
        return days
    week = days.to_period("W-FRI")
    last = np.append(week[1:] != week[:-1], True)
    return days[last]


def weekly_schedule(sessions: pd.DatetimeIndex, lag: int = 1) -> Schedule:
    """Decisions, trades and holding periods for the given sessions. A decision whose trade,
    or whose period end, would fall after the last session is dropped."""
    if lag < 1:
        raise ValueError("lag must be >= 1: a decision can't trade at the close it uses")
    days = _sessions(sessions)
    decided = days.get_indexer(weekly_decisions(days))
    trade = decided + lag
    keep = trade < len(days)
    decided, trade = decided[keep], trade[keep]
    return Schedule(
        decisions=days[decided[:-1]],
        starts=days[trade[:-1]],
        ends=days[trade[1:]],
        lag=lag,
    )


def period_returns(
    daily: pd.DataFrame, starts: pd.DatetimeIndex, ends: pd.DatetimeIndex
) -> pd.DataFrame:
    """Daily returns compounded over each period (start close, end close]; NaN where any of
    its days is missing. Rows follow ``starts``; every start and end must be a row of
    ``daily``."""
    frame = daily.to_frame() if isinstance(daily, pd.Series) else daily
    begin = frame.index.get_indexer(starts)
    finish = frame.index.get_indexer(ends)
    if (begin < 0).any() or (finish < 0).any():
        raise ValueError("every period start and end must be a session in the data")
    if (finish <= begin).any():
        raise ValueError("every period must end after it starts")
    values = frame.to_numpy(dtype="float64")
    valid = np.isfinite(values)
    log_level = np.cumsum(np.log1p(np.where(valid, values, 0.0)), axis=0)
    count = np.cumsum(valid, axis=0)
    compounded = np.expm1(log_level[finish] - log_level[begin])
    complete = (count[finish] - count[begin]) == (finish - begin)[:, None]
    return pd.DataFrame(
        np.where(complete, compounded, np.nan),
        index=pd.DatetimeIndex(starts),
        columns=frame.columns,
    )
