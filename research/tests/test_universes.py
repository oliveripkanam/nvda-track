import numpy as np
import pandas as pd
import pytest

from nvtrack import universes
from nvtrack.connectors import french

COLUMNS = ["Mkt-RF", "SMB", "HML", "RF"]


def factors(days: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(0.0, 0.01, (len(days), 4)), index=days, columns=COLUMNS)
    frame.index.name = "date"
    return frame


def write_store(root, *, u4_days: pd.DatetimeIndex | None = None) -> pd.DatetimeIndex:
    weekdays = pd.bdate_range("2019-01-01", "2019-06-28").as_unit("us")
    days = weekdays[weekdays != pd.Timestamp("2019-04-19")]  # US closed on Good Friday
    (root / "u1").mkdir(parents=True)
    industries = pd.DataFrame(0.001, index=days, columns=["Chips", "Food"])
    industries.index.name = "date"
    industries.to_parquet(root / "u1" / "french49_daily_value_weighted.parquet")
    months = pd.date_range("2019-01-01", "2019-05-01", freq="MS").as_unit("us")  # no June rate
    monthly = pd.DataFrame(0.002, index=months, columns=COLUMNS)
    monthly.index.name = "month"
    monthly.to_parquet(root / "u1" / "french_factors_monthly.parquet")
    factors(days, 1).to_parquet(root / "u1" / "french_factors_daily_us.parquet")
    (root / "u4").mkdir()
    u4_days = days if u4_days is None else u4_days
    for seed, region in enumerate((*universes.U4_REGIONS, universes.U4_CONTEXT), start=2):
        factors(u4_days, seed).to_parquet(root / "u4" / f"french_factors_daily_{region}.parquet")
    return days


def test_the_us_market_is_its_excess_return_plus_the_bill_rate(tmp_path):
    days = write_store(tmp_path)
    market = universes.u1_market(tmp_path)
    rf = universes.risk_free(tmp_path)
    assert market.index.equals(rf.index) and market.index.max() < pd.Timestamp("2019-06-01")
    us = pd.read_parquet(tmp_path / "u1" / "french_factors_daily_us.parquet")
    assert np.allclose(market, us["Mkt-RF"].reindex(rf.index) + rf)
    us.iloc[:-1].to_parquet(tmp_path / "u1" / "french_factors_daily_us.parquet")
    with pytest.raises(ValueError, match="different sessions"):
        universes.u1_market(tmp_path)
    assert len(days) > len(rf)


def test_u4_stays_locked_until_the_holdout_opens(tmp_path):
    write_store(tmp_path)
    with pytest.raises(universes.HoldoutLocked):
        universes.u4(tmp_path)


def test_u4_spreads_the_bill_rate_over_its_own_calendar(tmp_path):
    # Good Friday 2019, when the US was closed, is a session in the regional files
    u4_days = pd.bdate_range("2019-01-01", "2019-06-28").as_unit("us")
    us_days = write_store(tmp_path, u4_days=u4_days)
    assert len(u4_days) == len(us_days) + 1
    daily, rf, market = universes.u4(tmp_path, opened=True)
    assert pd.Timestamp("2019-04-19") in rf.index
    assert list(daily.columns) == list(universes.U4_REGIONS)
    monthly = pd.read_parquet(tmp_path / "u1" / "french_factors_monthly.parquet")["RF"]
    assert rf.equals(french.daily_risk_free(monthly, u4_days).dropna())
    april = rf.index.to_period("M") == pd.Period("2019-04")
    assert np.isclose(np.prod(1 + rf[april]), 1.002)  # one month's rate over its sessions
    europe = pd.read_parquet(tmp_path / "u4" / "french_factors_daily_europe.parquet")
    assert np.allclose(daily["europe"], europe["Mkt-RF"].reindex(rf.index) + rf)
    developed = pd.read_parquet(tmp_path / "u4" / "french_factors_daily_developed.parquet")
    assert np.allclose(market, developed["Mkt-RF"].reindex(rf.index) + rf)


def test_u4_regions_must_share_a_calendar(tmp_path):
    write_store(tmp_path)
    japan = tmp_path / "u4" / "french_factors_daily_japan.parquet"
    pd.read_parquet(japan).iloc[1:].to_parquet(japan)
    with pytest.raises(ValueError, match="share one calendar"):
        universes.u4(tmp_path, opened=True)
