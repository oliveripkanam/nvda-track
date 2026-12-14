"""FRED (Federal Reserve Bank of St. Louis) daily series, through the keyless CSV download.

FRED's CSV holds the *current* vintage of a series. That is only point-in-time safe for series
that aren't revised after publication (market prices and yields). Revised series are marked
``revised=True`` and refused here; they need ALFRED vintages instead.

Availability rule: the value for date d counts as public at 17:00 New York time on the n-th US
federal business day after d, with n set per series (``lag_bdays``) conservatively from FRED's
release timing (PLAN.md section 7).
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import pandas as pd

from nvtrack.config import user_agent
from nvtrack.http import HttpClient
from nvtrack.marketcal import UNIT, nth_federal_bday_after, ny_time
from nvtrack.pit.store import PointInTimeError, normalize

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
AVAILABLE_HOUR_ET = 17
_DATE_HEADERS = ("observation_date", "DATE")


@dataclass(frozen=True)
class FredSeries:
    series_id: str
    description: str
    lag_bdays: int | None
    revised: bool = False
    model_feature: bool = True


SERIES: dict[str, FredSeries] = {
    s.series_id: s
    for s in [
        FredSeries("VIXCLS", "CBOE Volatility Index (VIX), close", 1),
        FredSeries("VXNCLS", "CBOE Nasdaq-100 Volatility Index, close", 1),
        FredSeries("VXVCLS", "CBOE S&P 500 3-Month Volatility Index, close", 1),
        FredSeries("T10Y2Y", "10-year minus 2-year Treasury constant maturity, percent", 2),
        FredSeries("DGS10", "10-year Treasury constant maturity, percent", 2),
        FredSeries("DGS2", "2-year Treasury constant maturity, percent", 2),
        FredSeries("DTB3", "3-month Treasury bill, secondary market, percent", 2),
        FredSeries("BAA10Y", "Moody's Baa corporate yield minus 10-year Treasury, percent", 2),
        FredSeries("DEXUSUK", "US dollars per pound sterling", 6, model_feature=False),
        FredSeries("NFCI", "Chicago Fed National Financial Conditions Index", None, True),
        FredSeries("DTWEXBGS", "Nominal broad US dollar index", None, True),
    ]
}


def parse_fred_csv(text: str, series_id: str) -> pd.DataFrame:
    """Parse fredgraph.csv into (date, value), dropping missing values ('.' or blank)."""
    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    columns = [str(c).strip() for c in frame.columns]
    if len(columns) != 2 or columns[0] not in _DATE_HEADERS or columns[1] != series_id:
        raise ValueError(f"unexpected FRED CSV header for {series_id}: {columns}")
    raw = frame.iloc[:, 1].str.strip()
    value = pd.to_numeric(raw.where(~raw.isin(["", "."])), errors="raise").astype("float64")
    dates = pd.to_datetime(frame.iloc[:, 0].str.strip(), format="%Y-%m-%d").dt.as_unit(UNIT)
    out = pd.DataFrame({"date": dates, "value": value}).dropna(subset=["value"])
    out = out.drop_duplicates("date", keep="last").sort_values("date")
    return out.reset_index(drop=True)


def fred_to_pit(observations: pd.DataFrame, series_id: str) -> pd.DataFrame:
    """Point-in-time rows for a FRED series that has an availability rule in SERIES."""
    spec = SERIES.get(series_id)
    if spec is None:
        raise KeyError(f"{series_id} has no availability rule; add it to SERIES first")
    if spec.revised or spec.lag_bdays is None:
        raise PointInTimeError(
            f"{series_id} is revised after publication, so FRED's current vintage would leak "
            "later information. Use ALFRED vintages instead."
        )
    obs = observations.dropna(subset=["value"])
    available = ny_time(nth_federal_bday_after(obs["date"], spec.lag_bdays), AVAILABLE_HOUR_ET)
    pit = pd.DataFrame(
        {
            "entity": "FRED",
            "field": series_id,
            "period_start": pd.NaT,
            "period_end": obs["date"],
            "value": obs["value"],
            "available_at": available,
            "source": "fred",
            "source_ref": f"fredgraph.csv?id={series_id}",
        }
    )
    return normalize(pit)


class FredClient:
    def __init__(self, http: HttpClient | None = None) -> None:
        self.http = http or HttpClient(user_agent(), min_interval=0.5)

    def fetch(self, series_id: str) -> pd.DataFrame:
        response = self.http.get(FRED_CSV_URL, params={"id": series_id})
        return parse_fred_csv(response.text, series_id)
