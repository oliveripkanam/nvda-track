import numpy as np
import pandas as pd
import pytest

from nvtrack.schedule import period_returns, weekly_decisions, weekly_schedule


def days(*dates: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(dates)))


def test_decisions_are_each_weeks_last_session():
    sessions = pd.bdate_range("2024-01-01", "2024-01-31")
    assert list(weekly_decisions(sessions)) == list(
        days("2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26", "2024-01-31")
    )
    # a holiday Friday moves the decision to Thursday
    holiday = sessions.drop(pd.Timestamp("2024-01-12"))
    assert pd.Timestamp("2024-01-11") in weekly_decisions(holiday)


def test_a_saturday_session_starts_the_next_week():
    sessions = days(
        "1926-07-06", "1926-07-07", "1926-07-08", "1926-07-09", "1926-07-10",
        "1926-07-12", "1926-07-13", "1926-07-14", "1926-07-15", "1926-07-16", "1926-07-17",
    )  # fmt: skip
    assert list(weekly_decisions(sessions)) == list(days("1926-07-09", "1926-07-16", "1926-07-17"))


def test_schedule_trades_after_the_decision_and_periods_tile():
    sessions = pd.bdate_range("2024-01-01", "2024-01-31")
    plan = weekly_schedule(sessions, lag=1)
    assert list(plan.decisions) == list(days("2024-01-05", "2024-01-12", "2024-01-19"))
    assert list(plan.starts) == list(days("2024-01-08", "2024-01-15", "2024-01-22"))
    assert list(plan.ends) == list(days("2024-01-15", "2024-01-22", "2024-01-29"))
    assert (plan.ends[:-1] == plan.starts[1:]).all()
    slow = weekly_schedule(sessions, lag=2)
    assert list(slow.starts) == list(days("2024-01-09", "2024-01-16", "2024-01-23"))
    with pytest.raises(ValueError, match="lag"):
        weekly_schedule(sessions, lag=0)
    with pytest.raises(ValueError, match="sorted"):
        weekly_schedule(sessions[::-1])


def test_period_returns_compound_after_the_start_close():
    sessions = pd.bdate_range("2024-01-01", periods=6)
    daily = pd.DataFrame(
        {"a": [0.5, 0.1, -0.1, 0.2, 0.0, 0.3], "b": [0.0, 0.1, np.nan, 0.1, 0.1, 0.1]},
        index=sessions,
    )
    out = period_returns(daily, sessions[[0, 3]], sessions[[3, 5]])
    # (start close, end close]: the start day's own return is excluded
    assert out.loc[sessions[0], "a"] == pytest.approx(1.1 * 0.9 * 1.2 - 1)
    assert out.loc[sessions[3], "a"] == pytest.approx(1.0 * 1.3 - 1)
    assert np.isnan(out.loc[sessions[0], "b"])  # a missing day inside the period
    assert out.loc[sessions[3], "b"] == pytest.approx(1.1 * 1.1 - 1)
    with pytest.raises(ValueError, match="session in the data"):
        period_returns(daily, days("2023-12-29"), sessions[[1]])
    with pytest.raises(ValueError, match="end after"):
        period_returns(daily, sessions[[2]], sessions[[2]])
