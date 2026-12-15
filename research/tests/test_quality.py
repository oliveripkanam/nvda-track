import numpy as np
import pandas as pd
import pytest

from nvtrack import ingest, quality
from nvtrack.connectors import fred
from nvtrack.marketcal import nyse
from nvtrack.pit import store

TODAY = pd.Timestamp("2026-12-15")
NOW = pd.Timestamp("2026-12-15 10:00", tz="UTC")


def bars_on(dates) -> pd.DataFrame:
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).as_unit("us")
    close = np.linspace(100.0, 110.0, len(dates))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1e6,
        }
    )


def december() -> pd.DatetimeIndex:
    return nyse().sessions_in_range("2026-12-01", "2026-12-14")


def test_clean_bars_pass():
    checks = quality.check_bars(bars_on(december()), TODAY)
    assert quality.failures(checks) == []
    assert checks["sessions_behind"] == 1  # today's bar isn't out yet


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        (lambda b: pd.concat([b, b.tail(1)]), "duplicates"),
        (lambda b: b.drop(index=3), "missing_sessions"),
        (lambda b: pd.concat([b, bars_on(["2026-12-13"])]).sort_values("date"), "non_sessions"),
        (lambda b: b.assign(high=b["close"] * 0.9), "ohlc_broken"),
        (lambda b: b.assign(low=0.0), "non_positive"),
    ],
)
def test_broken_bars_fail(change, failure):
    assert failure in quality.failures(quality.check_bars(change(bars_on(december())), TODAY))


def test_stale_bars_fail():
    old = nyse().sessions_in_range("2026-11-02", "2026-11-30")
    assert quality.failures(quality.check_bars(bars_on(old), TODAY)) == ["stale"]


def test_report_on_an_empty_store_lists_what_is_missing(tmp_path):
    report, failed = quality.build_report(tmp_path, now=NOW)
    assert "# Data coverage report" in report
    assert "fred: not downloaded" in failed
    assert "french: not downloaded" in failed
    assert any(f.startswith("finra: missing file for") for f in failed)


def test_report_on_a_complete_store_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "PRICE_SYMBOLS", ("NVDA",))
    monkeypatch.setattr(ingest, "FINRA_START", "2026-11-01")
    ingest.write_parquet(bars_on(december()), ingest.price_path(tmp_path, "NVDA"))
    rows = [
        {
            "entity": "FRED",
            "field": series_id,
            "period_start": pd.NaT,
            "period_end": pd.Timestamp("2026-12-11"),
            "value": 1.0,
            "available_at": NOW,
            "source": "fred",
            "source_ref": series_id,
        }
        for series_id, spec in fred.SERIES.items()
        if not spec.revised
    ]
    store.save(pd.DataFrame(rows), "fred", tmp_path)
    for date in ["2026-11-13", "2026-11-30"]:
        ingest.write_parquet(
            pd.DataFrame({"x": [1]}), ingest.raw_finra_path(tmp_path, pd.Timestamp(date))
        )
    panel = pd.DataFrame({"Chips": [0.01]}, index=pd.DatetimeIndex(["2026-10-30"], name="date"))
    ingest.write_parquet(
        panel, tmp_path / "u1" / "french49_daily_value_weighted.parquet", index=True
    )
    report, failed = quality.build_report(tmp_path, now=NOW)
    assert failed == []
    assert "All checks passed." in report
    assert "Raw files: 2 of 2 published settlement dates" in report
