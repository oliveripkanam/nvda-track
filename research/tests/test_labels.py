import numpy as np
import pandas as pd
import pytest

from nvtrack import labels
from nvtrack.schedule import period_returns, weekly_schedule


@pytest.fixture(scope="module")
def market():
    days = pd.bdate_range("2010-01-04", periods=400).as_unit("us")
    rng = np.random.default_rng(3)
    daily = pd.DataFrame(
        {"a": rng.normal(0.0005, 0.01, len(days)), "b": rng.normal(0.0, 0.02, len(days))},
        index=days,
    )
    daily.iloc[200, 1] = np.nan  # one missing day in b
    rf = pd.Series(0.0001, index=days)
    return daily, rf, weekly_schedule(days)


def test_labels_match_their_definitions(market):
    daily, rf, schedule = market
    found = labels.make_labels(daily, rf, schedule)
    t = 10
    periods = range(t, t + labels.HORIZON)
    r = period_returns(daily, schedule.starts, schedule.ends).to_numpy()
    f = period_returns(rf.to_frame("rf"), schedule.starts, schedule.ends)["rf"].to_numpy()
    assert found.y_ret["a"].iloc[t] == pytest.approx(sum(r[k, 0] - f[k] for k in periods))
    up = np.prod([1 + r[k, 0] for k in periods]) > np.prod([1 + f[k] for k in periods])
    assert found.y_up["a"].iloc[t] == float(up)
    end = schedule.ends[t + labels.HORIZON - 1]
    assert found.label_end.iloc[t] == end
    window = np.log1p(daily["a"].loc[(daily.index > schedule.starts[t]) & (daily.index <= end)])
    assert found.y_rv["a"].iloc[t] == pytest.approx(np.mean(window**2))


def test_labels_are_missing_past_the_data_or_across_a_gap(market):
    daily, rf, schedule = market
    found = labels.make_labels(daily, rf, schedule)
    assert found.y_ret.iloc[-labels.HORIZON + 1 :].isna().all().all()
    assert found.label_end.iloc[-labels.HORIZON + 1 :].isna().all()
    assert found.label_end.iloc[-labels.HORIZON :].notna().iloc[0]
    gap_day = daily.index[200]
    touching = (schedule.starts < gap_day) & (
        found.label_end.fillna(daily.index[-1]).to_numpy() >= gap_day
    )
    assert found.y_ret["b"].loc[touching].isna().all()
    assert found.y_rv["b"].loc[touching].isna().all()
    assert found.y_ret["a"].loc[touching].notna().all()


def test_drawdown_label_starts_its_peak_at_the_trade():
    days = pd.bdate_range("2020-01-06", periods=120).as_unit("us")
    returns = np.zeros(len(days))
    schedule = weekly_schedule(days)
    start = days.get_loc(schedule.starts[0])
    returns[start + 3] = 0.10  # up 10% after the trade...
    returns[start + 10] = -0.25  # ...then down 25%: 17.5% below the trade, 25% below the peak
    daily = pd.DataFrame({"x": returns}, index=days)
    rf = pd.Series(0.0, index=days)
    found = labels.make_labels(daily, rf, schedule)
    assert found.y_dd["x"].iloc[0] == 1.0
    milder = labels.make_labels(daily * np.where(returns < 0, 0.7, 1.0)[:, None], rf, schedule)
    assert milder.y_dd["x"].iloc[0] == 0.0  # a 17.5% fall from the peak: not more than 20%
    before = labels.make_labels(daily.shift(-(start + 1)).fillna(0.0), rf, schedule)
    # the rise now comes before the trade, so the peak is the trade's close: a 25% fall
    assert before.y_dd["x"].iloc[0] == 1.0


def test_forward_sum_needs_every_period():
    values = np.array([[1.0], [2.0], [np.nan], [4.0], [5.0]])
    out = labels._forward_sum(values, 2)
    assert out[:, 0].tolist()[:1] == [3.0]
    assert np.isnan(out[1, 0]) and np.isnan(out[2, 0]) and out[3, 0] == 9.0 and np.isnan(out[4, 0])
