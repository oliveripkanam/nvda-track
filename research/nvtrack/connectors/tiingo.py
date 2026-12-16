"""Tiingo end-of-day prices (a free account): https://www.tiingo.com/documentation/end-of-day.

The token travels in the ``Authorization`` header as "Token <token>", one of the two ways the
documentation allows. It never goes in a URL, and no error message or log record contains it.

``close`` is the session's close as it traded; the adjusted columns aren't used, because the
daily job compares closes as traded across sources (:mod:`nvtrack.live.prices`). The
documentation says: "Most US Equity prices are available at 5:30 PM EST, however exchanges may
send corrections until 8 PM EST."
"""

from __future__ import annotations

import math
import re
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

from nvtrack.config import user_agent
from nvtrack.http import HttpClient, mask, mask_in_logs
from nvtrack.marketcal import UNIT, to_date

PRICES_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"
# a session date, alone or as midnight UTC (the documentation doesn't show the format)
_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})(T00:00:00(\.0+)?(Z|\+00:00)?)?")


class TiingoError(RuntimeError):
    """Tiingo failed or sent something unexpected. The message never contains the token."""


def parse_prices(payload: Any) -> pd.Series:
    """Closes as traded, by session date, from the prices endpoint's JSON list. A row without
    a positive close is skipped; anything else unexpected raises TiingoError."""
    if not isinstance(payload, list):
        raise TiingoError("Tiingo's prices response isn't a list")
    dates: list[str] = []
    closes: list[float] = []
    for row in payload:
        if not isinstance(row, dict):
            raise TiingoError("Tiingo's prices response has a row that isn't an object")
        match = _DATE.fullmatch(str(row.get("date")))
        if match is None:
            raise TiingoError("Tiingo's prices response has a date in an unexpected format")
        close = row.get("close")
        if close is None:
            continue
        if isinstance(close, bool) or not isinstance(close, int | float):
            raise TiingoError("Tiingo's prices response has a close that isn't a number")
        if not (math.isfinite(close) and close > 0):
            continue
        dates.append(match.group(1))
        closes.append(float(close))
    index = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y-%m-%d")).as_unit(UNIT)
    if not index.is_unique:
        raise TiingoError("Tiingo's prices response repeats a date")
    return pd.Series(closes, index=index, dtype="float64", name="close").sort_index()


class TiingoClient:
    def __init__(self, token: str, http: HttpClient | None = None) -> None:
        if not token:
            raise ValueError("a Tiingo token is required")
        self._token = token
        self.http = http or HttpClient(user_agent(), min_interval=1.0)
        mask_in_logs(token)

    def closes(self, ticker: str, start: Any) -> pd.Series:
        """Closes as traded from ``start`` to the latest session Tiingo has."""
        url = PRICES_URL.format(ticker=quote(ticker.lower(), safe=""))
        params = {"startDate": to_date(start).strftime("%Y-%m-%d")}
        headers = {"Authorization": f"Token {self._token}"}
        try:
            payload = self.http.get(url, params=params, headers=headers).json()
        except (requests.RequestException, ValueError) as error:
            raise TiingoError(self._describe(error)) from None
        return parse_prices(payload)

    def _describe(self, error: Exception) -> str:
        detail = f"{type(error).__name__}: {mask(str(error), {self._token})[:200]}"
        response = getattr(error, "response", None)
        if response is not None:
            detail = f"HTTP {response.status_code}"
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, dict) and isinstance(body.get("detail"), str):
                detail += f": {mask(body['detail'], {self._token})[:200]}"
        return mask(f"Tiingo request failed ({detail})", {self._token})
