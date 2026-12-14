"""NYSE calendar and the time conventions used for point-in-time data.

Conventions
-----------
* ``available_at`` values are tz-aware UTC timestamps at microsecond resolution.
* Dates (sessions, observation dates, period ends) are tz-naive midnight timestamps.
* Wall-clock times in availability rules ("06:00 ET") are America/New_York, DST-aware.
* Decisions are taken at 18:00 New York time and may only use rows available by then.

Every function accepts a scalar date (returns a ``Timestamp``), a ``Series`` (returns a
``Series`` with the same index) or any other array-like (returns a ``DatetimeIndex``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import exchange_calendars as xcals
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

NY_TZ = "America/New_York"
UNIT = "us"
CALENDAR_START = "1990-01-02"
DECISION_HOUR_ET = 18
PRICE_DELAY_AFTER_CLOSE = pd.Timedelta(minutes=30)


@lru_cache(maxsize=1)
def nyse() -> xcals.ExchangeCalendar:
    """The NYSE (XNYS) calendar, from 1990 to about a year ahead."""
    return xcals.get_calendar("XNYS", start=CALENDAR_START)


@lru_cache(maxsize=1)
def _sessions() -> pd.DatetimeIndex:
    return nyse().sessions.as_unit(UNIT)


@lru_cache(maxsize=1)
def _closes_utc() -> pd.Series:
    closes = nyse().closes.copy()
    closes.index = closes.index.as_unit(UNIT)
    return closes.dt.tz_convert("UTC").dt.as_unit(UNIT)


@lru_cache(maxsize=1)
def _federal_holidays() -> np.ndarray:
    holidays = USFederalHolidayCalendar().holidays(start="1970-01-01", end="2100-12-31")
    return holidays.values.astype("datetime64[D]")


def _dates(values: Any) -> tuple[pd.DatetimeIndex, bool]:
    scalar = np.ndim(values) == 0
    index = pd.DatetimeIndex(pd.to_datetime([values] if scalar else values))
    if index.tz is not None:
        raise ValueError("expected tz-naive dates, got tz-aware timestamps")
    return index.normalize().as_unit(UNIT), scalar


def _wrap(result: pd.DatetimeIndex, original: Any, scalar: bool) -> Any:
    if scalar:
        return result[0]
    if isinstance(original, pd.Series):
        return pd.Series(result, index=original.index, name=original.name)
    return result


def _require_no_nat(index: pd.DatetimeIndex) -> None:
    if index.hasnans:
        raise ValueError("dates contain NaT")


def to_date(value: Any) -> pd.Timestamp:
    """Normalise one date-like value to a tz-naive midnight Timestamp."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(NY_TZ).tz_localize(None)
    return ts.normalize().as_unit(UNIT)


def ny_time(dates: Any, hour: int, minute: int = 0, second: int = 0) -> Any:
    """Combine date(s) with a New York wall-clock time; return UTC timestamp(s)."""
    index, scalar = _dates(dates)
    offset = pd.Timedelta(hours=hour, minutes=minute, seconds=second)
    local = (index + offset).tz_localize(NY_TZ)
    return _wrap(local.tz_convert("UTC").as_unit(UNIT), dates, scalar)


def decision_time(dates: Any) -> Any:
    """The moment a decision for the given session date is taken (18:00 New York)."""
    return ny_time(dates, DECISION_HOUR_ET)


def is_session(date: Any) -> bool:
    """True if the date is an NYSE trading session."""
    return bool(nyse().is_session(to_date(date)))


def nth_session_after(dates: Any, n: int) -> Any:
    """The n-th NYSE session strictly after each date (n >= 1)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    index, scalar = _dates(dates)
    _require_no_nat(index)
    sessions = _sessions()
    if len(index) and index.min() < sessions[0]:
        raise ValueError(f"date before calendar start {sessions[0].date()}")
    positions = sessions.searchsorted(index, side="right") + (n - 1)
    if len(positions) and positions.max() >= len(sessions):
        raise ValueError(f"date beyond calendar end {sessions[-1].date()}")
    return _wrap(sessions[positions], dates, scalar)


def session_on_or_before(dates: Any) -> Any:
    """The latest NYSE session on or before each date."""
    index, scalar = _dates(dates)
    _require_no_nat(index)
    sessions = _sessions()
    if len(index) and index.max() > sessions[-1]:
        raise ValueError(f"date beyond calendar end {sessions[-1].date()}")
    positions = sessions.searchsorted(index, side="right") - 1
    if len(positions) and positions.min() < 0:
        raise ValueError(f"date before calendar start {sessions[0].date()}")
    return _wrap(sessions[positions], dates, scalar)


def nth_federal_bday_after(dates: Any, n: int) -> Any:
    """The n-th US federal business day strictly after each date (n >= 1)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    index, scalar = _dates(dates)
    _require_no_nat(index)
    days = index.values.astype("datetime64[D]")
    # roll="backward" first moves a non-business day to the previous business day, so
    # offsetting by n then yields the n-th business day *after* the original date.
    shifted = np.busday_offset(days, n, roll="backward", holidays=_federal_holidays())
    result = pd.DatetimeIndex(shifted.astype(f"datetime64[{UNIT}]"))
    return _wrap(result, dates, scalar)


def session_close_utc(dates: Any) -> Any:
    """NYSE close time (UTC) for each session; handles half-days. Raises for non-sessions."""
    index, scalar = _dates(dates)
    closes = _closes_utc().reindex(index)
    missing = closes.isna().to_numpy()
    if missing.any():
        bad = [str(d)[:10] for d in index[missing][:5]]
        raise ValueError(f"not NYSE sessions: {bad}")
    return _wrap(pd.DatetimeIndex(closes.array), dates, scalar)


def price_available_at(dates: Any) -> Any:
    """When a daily bar for the session counts as public: close + 30 minutes."""
    closes = session_close_utc(dates)
    return closes + PRICE_DELAY_AFTER_CLOSE
