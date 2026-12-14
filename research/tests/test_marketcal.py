import pandas as pd
import pytest

from nvtrack import marketcal as mc


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def test_half_day_bar_is_public_at_1330_new_york():
    # Day after Thanksgiving 2026: the NYSE closes at 13:00 ET (18:00 UTC).
    assert mc.price_available_at("2026-11-27") == utc("2026-11-27 18:30")


def test_regular_close_in_winter_and_summer():
    assert mc.session_close_utc("2026-12-14") == utc("2026-12-14 21:00")  # EST
    assert mc.session_close_utc("2026-07-01") == utc("2026-07-01 20:00")  # EDT


def test_close_of_a_non_session_raises():
    with pytest.raises(ValueError, match="not NYSE sessions"):
        mc.session_close_utc("2026-11-26")  # Thanksgiving


def test_new_york_wall_clock_follows_dst():
    assert mc.ny_time("2026-03-06", 18) == utc("2026-03-06 23:00")  # EST
    assert mc.ny_time("2026-03-09", 18) == utc("2026-03-09 22:00")  # EDT from 8 March
    assert mc.decision_time("2026-12-14") == utc("2026-12-14 23:00")
    assert mc.ny_time("2026-12-09", 23, 59, 59) == utc("2026-12-10 04:59:59")


def test_nth_session_after():
    assert mc.nth_session_after("2026-11-13", 7) == pd.Timestamp("2026-11-24")
    assert mc.nth_session_after("2026-11-30", 7) == pd.Timestamp("2026-12-09")
    assert mc.nth_session_after("2026-11-25", 1) == pd.Timestamp("2026-11-27")  # Thanksgiving
    assert mc.nth_session_after("2026-11-14", 1) == pd.Timestamp("2026-11-16")  # Saturday
    assert mc.nth_session_after("2026-04-02", 1) == pd.Timestamp("2026-04-06")  # Good Friday


def test_session_on_or_before():
    assert mc.session_on_or_before("2026-11-15") == pd.Timestamp("2026-11-13")
    assert mc.session_on_or_before("2026-11-13") == pd.Timestamp("2026-11-13")


@pytest.mark.parametrize(
    ("date", "expected", "skipped"),
    [
        ("2026-11-25", "2026-11-27", "Thanksgiving"),
        ("2026-11-10", "2026-11-12", "Veterans Day (NYSE open)"),
        ("2026-06-18", "2026-06-22", "Juneteenth"),
        ("2026-10-09", "2026-10-13", "Columbus Day (NYSE open)"),
        ("2026-11-14", "2026-11-16", "weekend"),
        ("2026-04-02", "2026-04-03", "nothing: Good Friday is a federal business day"),
    ],
)
def test_nth_federal_business_day_after(date, expected, skipped):
    assert mc.nth_federal_bday_after(date, 1) == pd.Timestamp(expected), skipped


def test_series_in_series_out_with_the_same_index():
    dates = pd.Series(pd.to_datetime(["2026-11-13", "2026-11-30"]), index=["a", "b"])
    out = mc.nth_session_after(dates, 7)
    assert isinstance(out, pd.Series)
    assert list(out.index) == ["a", "b"]
    assert list(out) == [pd.Timestamp("2026-11-24"), pd.Timestamp("2026-12-09")]
    available = mc.price_available_at(pd.Series(pd.to_datetime(["2026-11-27", "2026-12-14"])))
    assert str(available.dtype) == "datetime64[us, UTC]"


def test_rejects_timezone_aware_and_missing_dates():
    with pytest.raises(ValueError, match="tz-naive"):
        mc.nth_session_after(pd.Timestamp("2026-11-13", tz="UTC"), 1)
    with pytest.raises(ValueError, match="NaT"):
        mc.nth_session_after(pd.Series([pd.NaT, pd.Timestamp("2026-11-13")]), 1)
    with pytest.raises(ValueError, match="n must be"):
        mc.nth_session_after("2026-11-13", 0)


def test_dates_outside_the_calendar_raise():
    with pytest.raises(ValueError, match="calendar end"):
        mc.session_on_or_before("2100-01-04")
    with pytest.raises(ValueError, match="calendar start"):
        mc.nth_session_after("1980-01-02", 1)
