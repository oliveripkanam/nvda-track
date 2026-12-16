"""Alpaca market data: daily bars (a free account): https://docs.alpaca.markets/reference/stockbars.

The keys travel in the ``APCA-API-KEY-ID`` and ``APCA-API-SECRET-KEY`` headers, never in a URL,
and no error message or log record contains them.

The request asks for unadjusted bars (``adjustment=raw``) from the consolidated tape
(``feed=sip``). The free plan may read SIP data once it is 15 minutes old, and with no ``end``
a request stops 15 minutes before the current time. A daily bar is "aggregated from trades",
dated by "the day (in New York)"; trades flagged as extended-hours update its volume only, so
its close is the session's last regular trade, not always the official closing price.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import requests

from nvtrack.config import user_agent
from nvtrack.http import HttpClient, mask, mask_in_logs
from nvtrack.marketcal import NY_TZ, UNIT, to_date

BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
PAGE_LIMIT = 10_000  # the largest page the endpoint allows
MAX_PAGES = 20


class AlpacaError(RuntimeError):
    """Alpaca failed or sent something unexpected. The message never contains the keys."""


def _session_date(stamp: Any) -> pd.Timestamp:
    """A daily bar's time is midnight in New York; anything else is unexpected."""
    try:
        moment = pd.Timestamp(stamp)
    except (TypeError, ValueError):
        raise AlpacaError("Alpaca sent a bar time in an unexpected format") from None
    if not isinstance(stamp, str) or moment.tzinfo is None:
        raise AlpacaError("Alpaca sent a bar time in an unexpected format")
    local = moment.tz_convert(NY_TZ)
    if local != local.normalize():
        raise AlpacaError("Alpaca sent a daily bar that doesn't start at midnight in New York")
    return local.tz_localize(None).as_unit(UNIT)


def parse_bars(payload: Any, symbol: str) -> tuple[pd.Series, str | None]:
    """Closes by session date from one page of the bars endpoint, and the next page's token.
    A bar without a positive close is skipped; anything else unexpected raises AlpacaError."""
    if not isinstance(payload, dict):
        raise AlpacaError("Alpaca's bars response isn't an object")
    bars = payload.get("bars") or {}
    if not isinstance(bars, dict):
        raise AlpacaError("Alpaca's bars response has no bars object")
    rows = bars.get(symbol) or []
    if not isinstance(rows, list):
        raise AlpacaError("Alpaca's bars response has no list of bars")
    dates: list[pd.Timestamp] = []
    closes: list[float] = []
    for row in rows:
        if not isinstance(row, dict):
            raise AlpacaError("Alpaca's bars response has a bar that isn't an object")
        close = row.get("c")
        if close is None:
            continue
        if isinstance(close, bool) or not isinstance(close, int | float):
            raise AlpacaError("Alpaca's bars response has a close that isn't a number")
        if not (math.isfinite(close) and close > 0):
            continue
        dates.append(_session_date(row.get("t")))
        closes.append(float(close))
    token = payload.get("next_page_token")
    if token is not None and not (isinstance(token, str) and token):
        raise AlpacaError("Alpaca's bars response has an unexpected next_page_token")
    index = pd.DatetimeIndex(dates, dtype=f"datetime64[{UNIT}]")
    return pd.Series(closes, index=index, dtype="float64", name="close"), token


class AlpacaClient:
    def __init__(self, key_id: str, secret_key: str, http: HttpClient | None = None) -> None:
        if not (key_id and secret_key):
            raise ValueError("an Alpaca key ID and secret key are required")
        self._keys = (key_id, secret_key)
        self.http = http or HttpClient(user_agent(), min_interval=0.5)
        mask_in_logs(key_id)
        mask_in_logs(secret_key)

    def closes(self, symbol: str, start: Any) -> pd.Series:
        """Closes from ``start`` to the latest session the free plan may read."""
        params: dict[str, Any] = {
            "symbols": symbol,
            "timeframe": "1Day",
            "start": to_date(start).strftime("%Y-%m-%d"),
            "adjustment": "raw",
            "feed": "sip",
            "limit": PAGE_LIMIT,
            "sort": "asc",
        }
        headers = {"APCA-API-KEY-ID": self._keys[0], "APCA-API-SECRET-KEY": self._keys[1]}
        pages: list[pd.Series] = []
        for _ in range(MAX_PAGES):
            try:
                payload = self.http.get(BARS_URL, params=params, headers=headers).json()
            except (requests.RequestException, ValueError) as error:
                raise AlpacaError(self._describe(error)) from None
            closes, token = parse_bars(payload, symbol)
            pages.append(closes)
            if token is None:
                break
            params["page_token"] = token
        else:
            raise AlpacaError(f"Alpaca's bars didn't end within {MAX_PAGES} pages")
        result = pd.concat(pages) if pages else pd.Series(dtype="float64")
        if not result.index.is_unique:
            raise AlpacaError("Alpaca's bars repeat a session")
        return result.sort_index().rename("close")

    def _describe(self, error: Exception) -> str:
        detail = f"{type(error).__name__}: {mask(str(error), self._keys)[:200]}"
        response = getattr(error, "response", None)
        if response is not None:
            detail = f"HTTP {response.status_code}"
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, dict) and isinstance(body.get("message"), str):
                detail += f": {mask(body['message'], self._keys)[:200]}"
        return mask(f"Alpaca request failed ({detail})", self._keys)
