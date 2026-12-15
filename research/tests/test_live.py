"""Smoke tests against the real sources. Opt-in: ``pytest -m live``.

They check that each source is reachable and still has the layout the parsers expect.
"""

import os

import pandas as pd
import pytest

from nvtrack import config, marketcal
from nvtrack.connectors import finra, fred, french, sec, yahoo

pytestmark = pytest.mark.live

NVDA_CIK = 1045810


def recent(days: int) -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=days)


@pytest.mark.parametrize("series_id", ["VIXCLS", "DGS10", "T10Y2Y", "BAA10Y"])
def test_fred_series_are_current(series_id):
    obs = fred.FredClient().fetch(series_id)
    assert obs["date"].max() >= recent(10)
    pit = fred.fred_to_pit(obs, series_id)
    assert (pit["available_at"] > pit["period_end"].dt.tz_localize("UTC")).all()


@pytest.mark.skipif(not os.environ.get(config.ENV_FRED_API_KEY), reason="no FRED API key set")
def test_fred_api_has_the_whole_series():
    client = fred.FredClient()
    assert client.route == "api"
    obs = client.fetch("VIXCLS")
    assert obs["date"].min() <= pd.Timestamp("1990-01-31")  # VIX starts in January 1990
    assert obs["date"].max() >= recent(10)


@pytest.mark.parametrize("date", ["2026-11-30", "2018-03-15"])
def test_finra_short_interest_includes_nvda(date):
    frame = finra.FinraClient().fetch_short_interest(date)
    assert frame is not None and len(frame) > 1000
    nvda = frame.loc[frame["symbol"] == "NVDA"]
    assert len(nvda) == 1 and nvda["short_interest"].iloc[0] > 0
    assert finra.FinraClient().fetch_short_interest("2026-11-29") is None  # not a settlement date


def test_french_49_industries_daily():
    sections = french.FrenchClient().industries_49_daily()
    vw = sections["value_weighted"]
    assert vw.index[0] == pd.Timestamp("1926-07-01")
    assert "Chips" in vw.columns and len(vw.columns) == 49
    assert vw.index[-1] >= recent(200)
    assert vw["Chips"].abs().max() < 1.0  # decimals, not percent


def test_french_monthly_factors():
    factors = french.FrenchClient().factors_monthly()
    assert factors.index[0] == pd.Timestamp("1926-07-01")
    assert factors.index[-1] >= recent(200)
    assert factors["RF"].between(-0.01, 0.02).all()  # monthly T-bill return, decimals


@pytest.mark.parametrize("region", ["us", "developed", "europe", "japan", "asia_pacific_ex_japan"])
def test_french_daily_market_factors(region):
    factors = french.FrenchClient().factors_daily(region)
    start = "1926-07-01" if region == "us" else "1990-07-02"
    assert factors.index[0] == pd.Timestamp(start)
    assert factors.index[-1] >= recent(200)
    assert factors["RF"].between(-0.001, 0.001).all()  # daily T-bill return, decimals


def test_yahoo_nvda_daily_bars():
    data = yahoo.YahooClient().daily("NVDA", recent(40))
    bars = data.bars
    assert len(bars) >= 15
    assert (bars["close"] > 0).all()
    assert bars["date"].map(marketcal.is_session).all()
    assert (bars["available_at"] <= pd.Timestamp.now(tz="UTC")).all()


@pytest.mark.skipif(
    not os.environ.get(config.ENV_SEC_USER_AGENT), reason="set NVTRACK_SEC_USER_AGENT"
)
def test_sec_filings_and_facts():
    client = sec.SecClient()
    filings = client.filings(NVDA_CIK)
    assert {"10-K", "10-Q", "8-K"} <= set(filings["form"])
    assert filings["available_at"].notna().all()
    facts = sec.parse_company_facts(client.company_facts(NVDA_CIK))
    pit = sec.facts_to_pit(facts, filings)
    assert len(pit) > 1000
    # Every fact's filing is in the index, so its real acceptance time is used.
    assert pit["source_ref"].isin(filings["accession"]).all()
    # Nothing is public before 06:00 New York time on the date it was filed.
    assert (pit["available_at"] >= marketcal.ny_time(pit["filed"], 6)).all()
    # Facts about periods ending after their filing exist (declared dividends, buyback
    # authorisations) but must stay rare; many would mean dates are being misread.
    ahead = pit["available_at"] < marketcal.ny_time(pit["period_end"], 0)
    assert ahead.mean() < 0.005
