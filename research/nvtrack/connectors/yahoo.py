"""Yahoo Finance chart API (v8): daily bars, dividends and splits for US-listed symbols.

Unofficial, free and keyless; it can change or throttle without notice, so a second price
source (Tiingo) is planned as a cross-check (PLAN.md section 4). ``close`` is split-adjusted;
``adjclose`` is also dividend-adjusted. Both are back-adjusted when downloaded, a known
rescaling that doesn't leak future returns. Bars are dated in New York time and count as
public 30 minutes after that session's close (13:30 ET on half-days).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple
from urllib.parse import quote

import pandas as pd

from nvtrack.config import user_agent
from nvtrack.http import HttpClient
from nvtrack.marketcal import NY_TZ, UNIT, price_available_at, to_date

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
BAR_COLUMNS = ("open", "high", "low", "close", "adjclose", "volume")


class YahooError(RuntimeError):
    """Yahoo returned an error or an unusable payload."""


class ChartData(NamedTuple):
    bars: pd.DataFrame
    dividends: pd.DataFrame
    splits: pd.DataFrame


def _local_dates(seconds: list[int], tz: str) -> pd.Series:
    stamps = pd.to_datetime(pd.Series(seconds, dtype="int64"), unit="s", utc=True)
    return stamps.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize().dt.as_unit(UNIT)


def _numbers(values: list[Any] | None, n: int, name: str) -> pd.Series:
    if values is None:
        values = [None] * n
    if len(values) != n:
        raise YahooError(f"{name} has {len(values)} values for {n} timestamps")
    return pd.to_numeric(pd.Series(values, dtype=object), errors="coerce").astype("float64")


def parse_chart(payload: Mapping[str, Any]) -> ChartData:
    """Parse a chart response. Raises YahooError for error payloads and non-US exchanges."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise YahooError(f"Yahoo chart error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise YahooError("Yahoo chart returned no result")
    result = results[0]
    tz = (result.get("meta") or {}).get("exchangeTimezoneName") or NY_TZ
    if tz != NY_TZ:
        raise YahooError(f"only New York-listed symbols are supported, got time zone {tz}")

    timestamps = list(result.get("timestamp") or [])
    n = len(timestamps)
    indicators = result.get("indicators") or {}
    quote_block = (indicators.get("quote") or [{}])[0] or {}
    adjclose_block = (indicators.get("adjclose") or [{}])[0] or {}
    bars = pd.DataFrame({"date": _local_dates(timestamps, tz)})
    for column in BAR_COLUMNS:
        source = adjclose_block if column == "adjclose" else quote_block
        bars[column] = _numbers(source.get(column), n, column)
    bars = bars.dropna(subset=["close"]).drop_duplicates("date", keep="last")
    bars = bars.sort_values("date").reset_index(drop=True)
    bars["available_at"] = price_available_at(bars["date"])

    events = result.get("events") or {}
    dividend_events = list((events.get("dividends") or {}).values())
    dividends = pd.DataFrame(
        {
            "date": _local_dates([int(e["date"]) for e in dividend_events], tz),
            "amount": pd.Series([float(e["amount"]) for e in dividend_events], dtype="float64"),
        }
    )
    split_events = list((events.get("splits") or {}).values())
    splits = pd.DataFrame(
        {
            "date": _local_dates([int(e["date"]) for e in split_events], tz),
            "numerator": pd.Series([float(e["numerator"]) for e in split_events], dtype="float64"),
            "denominator": pd.Series(
                [float(e["denominator"]) for e in split_events], dtype="float64"
            ),
        }
    )
    return ChartData(
        bars,
        dividends.sort_values("date").reset_index(drop=True),
        splits.sort_values("date").reset_index(drop=True),
    )


class YahooClient:
    def __init__(self, http: HttpClient | None = None) -> None:
        self.http = http or HttpClient(user_agent(), min_interval=1.0)

    def daily(self, symbol: str, start: Any, end: Any = None, *, now: Any = None) -> ChartData:
        """Daily bars from ``start`` to ``end`` (inclusive; default: today), keeping only bars
        that were already public at ``now`` (default: the current time)."""
        first = to_date(start)
        last = to_date(end) if end is not None else None
        moment = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
        if moment.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        period2 = (
            int((last + pd.Timedelta(days=1)).tz_localize("UTC").timestamp())
            if last is not None
            else int(moment.timestamp())
        )
        params = {
            "period1": int(first.tz_localize("UTC").timestamp()),
            "period2": period2,
            "interval": "1d",
            "events": "div,splits",
            "includeAdjustedClose": "true",
        }
        response = self.http.get(CHART_URL.format(symbol=quote(symbol, safe="")), params=params)
        data = parse_chart(response.json())
        bars = data.bars
        keep = (bars["available_at"] <= moment) & (bars["date"] >= first)
        if last is not None:
            keep &= bars["date"] <= last
        return ChartData(bars.loc[keep].reset_index(drop=True), data.dividends, data.splits)
