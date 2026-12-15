"""FRED (Federal Reserve Bank of St. Louis) daily series.

Two routes serve the same data, each series' current vintage:

* the official API (``FRED_API_URL``), used when ``NVTRACK_FRED_API_KEY`` holds a free key
  (https://fredaccount.stlouisfed.org/apikeys). FRED's keyless download refuses GitHub's
  servers, so the cloud runs use this route. The key travels in the query string, as the API
  requires, so it is masked in every error and in urllib3's retry warnings;
* otherwise the keyless CSV download (``FRED_CSV_URL``).

Rows get the same ``source_ref`` from either route, so a store that mixes them still dates a
value FRED changed after publishing it from when it was first seen
(:func:`nvtrack.pit.store.stamp_silent_revisions`).

FRED's current vintage is only point-in-time safe for series that aren't revised after
publication (market prices and yields). Revised series are marked ``revised=True`` and refused
here; they need ALFRED vintages instead.

Availability rule: the value for date d counts as public at 17:00 New York time on the n-th US
federal business day after d, with n set per series (``lag_bdays``) conservatively from FRED's
release timing (PLAN.md section 7).

This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of
St. Louis.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from nvtrack.config import fred_api_key, user_agent
from nvtrack.http import HttpClient
from nvtrack.marketcal import UNIT, nth_federal_bday_after, ny_time
from nvtrack.pit.store import PointInTimeError, normalize

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
API_PAGE_LIMIT = 100_000  # the API's largest page
API_MIN_INTERVAL = 0.5  # seconds; the API allows up to 120 requests a minute
AVAILABLE_HOUR_ET = 17
MASK = "***"
_DATE_HEADERS = ("observation_date", "DATE")
_MISSING = ("", ".")
# urllib3 writes request URLs, query string included, into these loggers' records
_URL_LOGGERS = ("urllib3.connectionpool", "urllib3.util.retry")


class FredError(RuntimeError):
    """A FRED API request failed. The message never contains the key."""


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


def _observations(dates: pd.Series, raw: pd.Series) -> pd.DataFrame:
    """(date, value) from FRED's text columns, dropping missing values ('.' or blank)."""
    raw = raw.str.strip()
    value = pd.to_numeric(raw.where(~raw.isin(_MISSING)), errors="raise").astype("float64")
    parsed = pd.to_datetime(dates.str.strip(), format="%Y-%m-%d").dt.as_unit(UNIT)
    out = pd.DataFrame({"date": parsed, "value": value}).dropna(subset=["value"])
    out = out.drop_duplicates("date", keep="last").sort_values("date")
    return out.reset_index(drop=True)


def parse_fred_csv(text: str, series_id: str) -> pd.DataFrame:
    """Parse fredgraph.csv into (date, value), dropping missing values ('.' or blank)."""
    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    columns = [str(c).strip() for c in frame.columns]
    if len(columns) != 2 or columns[0] not in _DATE_HEADERS or columns[1] != series_id:
        raise ValueError(f"unexpected FRED CSV header for {series_id}: {columns}")
    return _observations(frame.iloc[:, 0], frame.iloc[:, 1])


def _is_observation(row: Any) -> bool:
    return (
        isinstance(row, dict)
        and isinstance(row.get("date"), str)
        and isinstance(row.get("value"), str)
    )


def parse_fred_api(observations: Any, series_id: str) -> pd.DataFrame:
    """Parse the API's JSON ``observations`` into (date, value), as :func:`parse_fred_csv`."""
    if not isinstance(observations, list) or not all(map(_is_observation, observations)):
        raise ValueError(f"unexpected FRED API observations for {series_id}")
    dates = pd.Series([row["date"] for row in observations], dtype=str)
    values = pd.Series([row["value"] for row in observations], dtype=str)
    return _observations(dates, values)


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
            # the same from both routes: the series as FRED publishes it (see the docstring)
            "source_ref": f"fredgraph.csv?id={series_id}",
        }
    )
    return normalize(pit)


def mask(text: str, secrets: Iterable[str | None]) -> str:
    """``text`` with every (non-empty) secret replaced by ``MASK``."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, MASK)
    return text


class _MaskSecrets(logging.Filter):
    """Replaces registered secrets in log records before any handler sees them."""

    def __init__(self) -> None:
        super().__init__()
        self.secrets: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        if self.secrets:
            message = record.getMessage()
            masked = mask(message, self.secrets)
            if masked != message:
                record.msg, record.args = masked, None
        return True


_MASK_FILTER = _MaskSecrets()


def mask_in_logs(secret: str) -> None:
    """Keep ``secret`` out of urllib3's log records (its retry warnings print request URLs)."""
    _MASK_FILTER.secrets.add(secret)
    for name in _URL_LOGGERS:
        logger = logging.getLogger(name)
        if _MASK_FILTER not in logger.filters:
            logger.addFilter(_MASK_FILTER)


class FredClient:
    """Downloads FRED series: through the API when a key is given or set in
    ``NVTRACK_FRED_API_KEY``, else through the keyless CSV."""

    def __init__(self, http: HttpClient | None = None, api_key: str | None = None) -> None:
        self.http = http or HttpClient(user_agent(), min_interval=API_MIN_INTERVAL)
        self.api_key = fred_api_key() if api_key is None else api_key
        if self.api_key:
            mask_in_logs(self.api_key)

    @property
    def route(self) -> str:
        return "api" if self.api_key else "csv"

    def fetch(self, series_id: str) -> pd.DataFrame:
        if self.api_key:
            return parse_fred_api(self._api_observations(series_id), series_id)
        response = self.http.get(FRED_CSV_URL, params={"id": series_id})
        return parse_fred_csv(response.text, series_id)

    def _api_observations(self, series_id: str) -> list:
        """Every observation of the series, page by page until the API's count is reached."""
        rows: list = []
        while True:
            page = self._api_page(series_id, offset=len(rows))
            found, count = page.get("observations"), page.get("count")
            if not isinstance(found, list) or type(count) is not int:
                raise FredError(f"unexpected FRED API response for {series_id}")
            rows.extend(found)
            if len(rows) >= count:
                break
            if not found:
                raise FredError(
                    f"the FRED API stopped at {len(rows)} of {count} observations of {series_id}"
                )
        if len(rows) != count:
            raise FredError(
                f"the FRED API returned {len(rows)} observations of {series_id}, not {count}"
            )
        return rows

    def _api_page(self, series_id: str, offset: int) -> dict:
        params = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": "json",
            "limit": API_PAGE_LIMIT,
            "offset": offset,
        }
        try:
            payload = self.http.get(FRED_API_URL, params=params).json()
        except (requests.RequestException, ValueError) as error:
            # from None: the original error's message holds the URL, and so the key
            raise FredError(self._describe(error, series_id)) from None
        if not isinstance(payload, dict):
            raise FredError(f"unexpected FRED API response for {series_id}")
        return payload

    def _describe(self, error: Exception, series_id: str) -> str:
        detail = f"{type(error).__name__}: {error}"
        response = getattr(error, "response", None)
        if response is not None:
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, dict) and body.get("error_message"):
                detail = f"HTTP {response.status_code}: {body['error_message']}"
        return mask(f"FRED API request for {series_id} failed ({detail})", {self.api_key})
