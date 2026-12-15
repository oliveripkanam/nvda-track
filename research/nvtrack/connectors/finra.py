"""FINRA equity short interest (twice a month), from FINRA's public CDN files, 2018 onward.

One pipe-delimited file per settlement date, covering exchange-listed and OTC securities:
``https://cdn.finra.org/equity/otcmarket/biweekly/shrtYYYYMMDD.csv``. Recent files quote
every field and older ones don't; the header is the same. A missing file returns HTTP 403.

Settlement dates are the 15th (or the previous settlement day) and the last settlement day of
each month. FINRA publishes on the 7th business day after the settlement date. That holds in
the 2026 schedule and in the archived 2018-2020 schedules, where the "exchange receipt date" is
always the 7th business day. The rule here takes the later of the 7th NYSE session and the 7th
US federal business day, at 23:59:59 New York time, so a value is first usable by the next
day's decision. It matches every archived date checked, except that it is one day late (safe)
when the NYSE closed for a day the federal calendar doesn't skip (e.g. 5 December 2018).

Caveats: FINRA floors ``daysToCoverQuantity`` at 1.00, so compute your own ratio from short
interest and average daily volume. Files on the CDN are the latest version and may include
corrections (``revisionFlag``) made after first publication. Symbols can change over time.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from nvtrack.config import user_agent
from nvtrack.http import HttpClient
from nvtrack.marketcal import (
    UNIT,
    nth_federal_bday_after,
    nth_session_after,
    ny_time,
    session_on_or_before,
    to_date,
)
from nvtrack.pit.store import REQUIRED_COLUMNS, normalize

SI_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{date:%Y%m%d}.csv"
PUBLICATION_LAG = 7
AVAILABLE_TIME_ET = (23, 59, 59)

RENAME = {
    "accountingYearMonthNumber": "accounting_date",
    "symbolCode": "symbol",
    "issueName": "issue_name",
    "issuerServicesGroupExchangeCode": "exchange_code",
    "marketClassCode": "market_class",
    "currentShortPositionQuantity": "short_interest",
    "previousShortPositionQuantity": "previous_short_interest",
    "stockSplitFlag": "stock_split_flag",
    "averageDailyVolumeQuantity": "avg_daily_volume",
    "daysToCoverQuantity": "days_to_cover",
    "revisionFlag": "revision_flag",
    "changePercent": "change_percent",
    "changePreviousNumber": "change_previous",
    "settlementDate": "settlement_date",
}
REQUIRED = (
    "symbolCode",
    "currentShortPositionQuantity",
    "averageDailyVolumeQuantity",
    "daysToCoverQuantity",
    "settlementDate",
)
NUMERIC = (
    "short_interest",
    "previous_short_interest",
    "avg_daily_volume",
    "days_to_cover",
    "change_percent",
    "change_previous",
)
PIT_FIELDS = ("short_interest", "avg_daily_volume", "days_to_cover")


def _unquote(values: pd.Series) -> pd.Series:
    unwrapped = values.str.replace(r'^"(.*)"$', r"\1", regex=True)
    return unwrapped.str.replace('""', '"', regex=False)


def parse_short_interest(text: str) -> pd.DataFrame:
    """Parse one short-interest file.

    Newer files quote every non-empty field. Older ones don't, and their issue names can hold
    literal quote characters (e.g. ``"ELEMENTS ""Dogs of the Dow""`` in the 2018-03-29 file).
    So quote characters are never special while splitting on ``|``; for quoted files they are
    stripped afterwards. Every line must have the header's number of fields, because pandas
    would otherwise pad short rows or shift columns on long ones without complaint.
    """
    text = text.lstrip("﻿")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty short-interest file")
    expected = lines[0].count("|")
    bad = [n for n, line in enumerate(lines[1:], start=2) if line.count("|") != expected]
    if bad:
        raise ValueError(f"short-interest rows with the wrong number of fields at lines {bad[:5]}")
    frame = pd.read_csv(
        io.StringIO("\n".join(lines)),
        sep="|",
        dtype=str,
        keep_default_na=False,
        quoting=csv.QUOTE_NONE,
        index_col=False,
    )
    if lines[0].startswith('"'):
        frame.columns = _unquote(pd.Series(frame.columns, dtype="str")).tolist()
        frame = frame.apply(_unquote)
    frame.columns = [str(c).strip() for c in frame.columns]
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"short-interest file is missing columns: {missing}")
    frame = frame.rename(columns=RENAME)
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    for column in NUMERIC:
        if column in frame.columns:
            raw = frame[column].where(frame[column] != "")
            strict = "raise" if column in PIT_FIELDS else "coerce"  # stored fields must parse
            frame[column] = pd.to_numeric(raw, errors=strict).astype("float64")
    frame["settlement_date"] = pd.to_datetime(
        frame["settlement_date"], format="%Y-%m-%d"
    ).dt.as_unit(UNIT)
    return frame


def settlement_date_candidates(start: Any, end: Any) -> list[pd.Timestamp]:
    """FINRA's settlement dates between ``start`` and ``end`` (inclusive): the 15th or the
    session before it, and the last session of each month."""
    first, last = to_date(start), to_date(end)
    dates: set[pd.Timestamp] = set()
    for month in pd.date_range(first.replace(day=1), last, freq="MS"):
        mid = session_on_or_before(month + pd.Timedelta(days=14))
        month_end = session_on_or_before(month + pd.offsets.MonthEnd(0))
        dates.update(d for d in (mid, month_end) if first <= d <= last)
    return sorted(dates)


def short_interest_available_at(settlement_dates: Any) -> Any:
    """When short interest for each settlement date counts as public (UTC)."""
    scalar = np.ndim(settlement_dates) == 0
    dates = pd.DatetimeIndex(pd.to_datetime([settlement_dates] if scalar else settlement_dates))
    nyse_day = pd.DatetimeIndex(nth_session_after(dates, PUBLICATION_LAG))
    federal_day = pd.DatetimeIndex(nth_federal_bday_after(dates, PUBLICATION_LAG))
    later = nyse_day.where(nyse_day >= federal_day, federal_day)
    result = ny_time(later, *AVAILABLE_TIME_ET)
    if scalar:
        return result[0]
    if isinstance(settlement_dates, pd.Series):
        return pd.Series(result, index=settlement_dates.index, name="available_at")
    return result


def short_interest_to_pit(
    frame: pd.DataFrame, symbols: Iterable[str] | None = None
) -> pd.DataFrame:
    """Point-in-time rows (one per symbol, settlement date and field in PIT_FIELDS)."""
    rows = frame if symbols is None else frame.loc[frame["symbol"].isin(list(symbols))]
    available = short_interest_available_at(rows["settlement_date"])
    reference = "shrt" + rows["settlement_date"].dt.strftime("%Y%m%d") + ".csv"
    parts = [
        pd.DataFrame(
            {
                "entity": rows["symbol"],
                "field": field,
                "period_start": pd.NaT,
                "period_end": rows["settlement_date"],
                "value": rows[field],
                "available_at": available,
                "source": "finra_short_interest",
                "source_ref": reference,
            }
        )
        for field in PIT_FIELDS
    ]
    pit = pd.concat(parts, ignore_index=True)[REQUIRED_COLUMNS]
    pit = pit.loc[np.isfinite(pit["value"].to_numpy(dtype="float64"))]
    return normalize(pit)


class FinraClient:
    def __init__(self, http: HttpClient | None = None) -> None:
        self.http = http or HttpClient(user_agent(), min_interval=0.5)

    def fetch_short_interest(self, settlement_date: Any) -> pd.DataFrame | None:
        """The file for one settlement date, or None if FINRA has none for that date."""
        date = to_date(settlement_date)
        response = self.http.get_or_none(SI_URL.format(date=date))
        if response is None:
            return None
        frame = parse_short_interest(response.content.decode("utf-8-sig", errors="replace"))
        if (frame["settlement_date"] != date).any():
            raise ValueError(f"file for {date.date()} contains other settlement dates")
        return frame
