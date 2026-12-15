import pandas as pd
import pytest

from nvtrack import config, ingest
from nvtrack.connectors import fred, yahoo
from nvtrack.pit import store

NOW = pd.Timestamp("2026-12-15 10:00", tz="UTC")


class FakeFred:
    def __init__(self, value: float = 20.0) -> None:
        self.value = value

    def fetch(self, series_id: str) -> pd.DataFrame:
        dates = pd.to_datetime(["2026-12-10", "2026-12-11"]).as_unit("us")
        return pd.DataFrame({"date": dates, "value": [self.value, self.value + 1]})


def short_interest_file(date: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["NVDA", "OTHER"],
            "short_interest": [100.0, 5.0],
            "avg_daily_volume": [50.0, 1.0],
            "days_to_cover": [2.0, 5.0],
            "settlement_date": pd.DatetimeIndex([date, date]).as_unit("us"),
        }
    )


class FakeFinra:
    def __init__(self, missing: set[str]) -> None:
        self.missing = missing
        self.calls: list[str] = []

    def fetch_short_interest(self, date: pd.Timestamp) -> pd.DataFrame | None:
        self.calls.append(date.date().isoformat())
        return None if date.date().isoformat() in self.missing else short_interest_file(date)


class FakeYahoo:
    def daily(self, symbol: str, start, now=None) -> yahoo.ChartData:
        dates = pd.to_datetime(["2026-12-11", "2026-12-14"]).as_unit("us")
        bars = pd.DataFrame(
            {"date": dates, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}
        )
        empty = pd.DataFrame({"date": pd.Series([], dtype="datetime64[us]")})
        return yahoo.ChartData(bars, empty.assign(amount=[]), empty.assign(numerator=[]))


def test_fred_ingest_is_idempotent(tmp_path):
    first = ingest.ingest_fred(tmp_path, FakeFred(), now=NOW)
    again = ingest.ingest_fred(tmp_path, FakeFred(), now=NOW)
    series = sum(not spec.revised for spec in fred.SERIES.values())
    assert first == again == {"series": series, "rows": 2 * series}


def test_fred_ingest_dates_a_changed_value_from_the_download(tmp_path):
    ingest.ingest_fred(tmp_path, FakeFred(20.0), now=NOW)
    later = NOW + pd.Timedelta(days=1)
    ingest.ingest_fred(tmp_path, FakeFred(30.0), now=later)
    vix = store.load("fred", tmp_path).query("field == 'VIXCLS'")
    assert sorted(vix["value"]) == [20.0, 21.0, 30.0, 31.0]
    # Before the second download, the first values stand (both days were public by NOW) ...
    assert sorted(store.as_of(vix, NOW)["value"]) == [20.0, 21.0]
    # ... and the changed values count only from when they were downloaded.
    assert sorted(store.as_of(vix, later)["value"]) == [30.0, 31.0]
    assert sorted(store.as_of(vix, later - pd.Timedelta(seconds=1))["value"]) == [20.0, 21.0]


def test_finra_ingest_reports_gaps_and_pending_files(tmp_path):
    client = FakeFinra(missing={"2026-10-30", "2026-12-15"})
    summary = ingest.ingest_finra(tmp_path, client, now=NOW, start="2026-10-01", symbols=["NVDA"])
    assert client.calls == ["2026-10-15", "2026-10-30", "2026-11-13", "2026-11-30", "2026-12-15"]
    assert summary["gaps"] == ["2026-10-30"]  # should have been published by now
    assert summary["pending"] == ["2026-12-15"]  # FINRA publishes it on 24 December
    assert summary["files"] == 3 and summary["rows"] == 9  # 3 files x 3 fields, NVDA only
    assert ingest.raw_finra_path(tmp_path, pd.Timestamp("2026-11-30")).exists()


def test_finra_ingest_reuses_old_cached_files(tmp_path):
    ingest.ingest_finra(tmp_path, FakeFinra(set()), now=NOW, start="2026-07-01")
    client = FakeFinra(set())
    ingest.ingest_finra(tmp_path, client, now=NOW, start="2026-07-01")
    # Files more than 90 days old come from the cache; recent ones are fetched again.
    assert client.calls == ["2026-09-30", "2026-10-15", "2026-10-30", "2026-11-13",
                            "2026-11-30", "2026-12-15"]  # fmt: skip


def test_prices_are_written_per_symbol(tmp_path):
    summary = ingest.ingest_prices(tmp_path, FakeYahoo(), now=NOW, symbols=["NVDA", "^VIX"])
    assert summary["NVDA"] == "2 bars 2026-12-11..2026-12-14"
    assert ingest.price_path(tmp_path, "^VIX").name == "_VIX.parquet"
    assert ingest.price_path(tmp_path, "^VIX").exists()


def test_main_skips_unconfigured_sources_and_fails_on_errors(tmp_path, monkeypatch):
    def needs_config(root):
        raise config.ConfigError("set it")

    def broken(root):
        raise RuntimeError("source down")

    monkeypatch.setattr(ingest, "SOURCES", {"a": needs_config, "b": broken, "c": lambda r: {}})
    assert ingest.main(["--data-dir", str(tmp_path), "a", "c"]) == 0
    assert ingest.main(["--data-dir", str(tmp_path), "b"]) == 1
    with pytest.raises(SystemExit):
        ingest.main(["--data-dir", str(tmp_path), "nope"])


def test_rebuild_removes_only_that_sources_datasets(tmp_path):
    ingest.ingest_fred(tmp_path, FakeFred(), now=NOW)
    ingest.ingest_finra(tmp_path, FakeFinra(set()), now=NOW, start="2026-11-01")
    ingest.rebuild(tmp_path, "fred")
    assert not store.dataset_path("fred", tmp_path).exists()
    assert store.dataset_path("finra_short_interest", tmp_path).exists()


class FakeFrench:
    def __init__(self) -> None:
        self.regions: list[str] = []

    def industries_49_daily(self) -> dict[str, pd.DataFrame]:
        days = pd.to_datetime(["1926-07-01", "1926-07-02"]).as_unit("us")
        frame = pd.DataFrame({"Agric": [0.01, 0.02], "Chips": [0.0, -0.01]}, index=days)
        return {"value_weighted": frame, "equal_weighted": frame}

    def factors_monthly(self) -> pd.DataFrame:
        months = pd.to_datetime(["1926-07-01"]).as_unit("us")
        return pd.DataFrame({"Mkt-RF": [0.03], "SMB": [0.0], "HML": [0.0], "RF": [0.002]}, months)

    def factors_daily(self, region: str) -> pd.DataFrame:
        self.regions.append(region)
        start = "1926-07-01" if region == "us" else "1990-07-02"
        days = pd.bdate_range(start, periods=3).as_unit("us")
        return pd.DataFrame({"Mkt-RF": 0.001, "SMB": 0.0, "HML": 0.0, "RF": 0.0001}, index=days)


def test_french_ingest_stores_the_us_daily_market_factor(tmp_path):
    summary = ingest.ingest_french(tmp_path, FakeFrench())
    assert summary["us_factor_days"] == "1926-07-01 to 1926-07-05"
    stored = pd.read_parquet(tmp_path / "u1" / "french_factors_daily_us.parquet")
    assert len(stored) == 3 and list(stored.columns) == ["Mkt-RF", "SMB", "HML", "RF"]


def test_markets_ingest_stores_each_region_and_reports_coverage_only(tmp_path):
    client = FakeFrench()
    summary = ingest.ingest_markets(tmp_path, client)
    assert client.regions == list(ingest.U4_REGIONS)
    assert summary["japan"] == "3 days 1990-07-02..1990-07-04"
    for region in ingest.U4_REGIONS:
        assert (tmp_path / "u4" / f"french_factors_daily_{region}.parquet").exists()
