"""Kenneth R. French Data Library: 49 industry portfolios, daily returns since July 1926; the
monthly Fama-French factors with the 1-month T-bill return; and daily market factors for the
US (since July 1926) and for developed-market regions (since July 1990, in US dollars).

Universe U1 in PLAN.md: a long, survivorship-free panel (it includes "Chips", semiconductors)
for testing timing rules far outside NVDA's own history. The daily US market factor is U1's
market context; the regional files make universe U4, the markets holdout of
docs/PREREGISTRATION.md. The files give returns in percent; they are converted to decimals
here, and -99.99 / -999 mark missing values.

The risk-free rate comes from the monthly file. The daily factors file spreads it over each
month's trading days but rounds the result to 0.01% a day, an error of up to about 1.3% a
year; ``daily_risk_free`` does the same spreading without the rounding.

The library rebuilds its portfolios from the latest CRSP data, so values can change slightly
between downloads. These are returns, not signals: a day's return is known at that day's close.
"""

from __future__ import annotations

import io
import zipfile

import pandas as pd

from nvtrack.config import user_agent
from nvtrack.http import HttpClient
from nvtrack.marketcal import UNIT

URL_49_INDUSTRIES_DAILY = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "49_Industry_Portfolios_daily_CSV.zip"
)
URL_FACTORS_MONTHLY = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
)
_FTP = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
# daily market-factor files: US (CRSP) and developed-market regions (Bloomberg)
DAILY_FACTOR_FILES = {
    "us": "F-F_Research_Data_Factors_daily_CSV.zip",
    "developed": "Developed_3_Factors_Daily_CSV.zip",
    "europe": "Europe_3_Factors_Daily_CSV.zip",
    "japan": "Japan_3_Factors_Daily_CSV.zip",
    "asia_pacific_ex_japan": "Asia_Pacific_ex_Japan_3_Factors_Daily_CSV.zip",
}
FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "RF"]
SECTION_TITLES = {
    "average value weighted returns": "value_weighted",
    "average equal weighted returns": "equal_weighted",
}
MISSING_CODES = (-99.99, -999.0)


def read_zip_text(content: bytes) -> str:
    """The text of the single CSV inside a French library zip."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in the zip, found {names}")
        return archive.read(names[0]).decode("latin-1")


def _is_date(cell: str) -> bool:
    return len(cell) == 8 and cell.isascii() and cell.isdigit()


def parse_daily_sections(text: str) -> dict[str, pd.DataFrame]:
    """Parse the daily file into {section: returns frame (decimal, NaN if missing)}."""
    lines = text.splitlines()
    sections: dict[str, pd.DataFrame] = {}
    i = 0
    while i < len(lines):
        title = lines[i].strip().lower()
        name = next((v for k, v in SECTION_TITLES.items() if title.startswith(k)), None)
        i += 1
        if name is None:
            continue
        if name in sections:
            raise ValueError(f"section {name!r} appears twice")
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines):
            raise ValueError(f"section {name!r} has no header")
        header = [h.strip() for h in lines[i].split(",")]
        if header[0] != "" or len(header) < 2:
            raise ValueError(f"unexpected header in section {name!r}: {lines[i]!r}")
        columns = header[1:]
        i += 1
        dates: list[str] = []
        rows: list[list[float]] = []
        while i < len(lines):
            cells = [c.strip() for c in lines[i].split(",")]
            if not _is_date(cells[0]):
                break
            if len(cells) != len(columns) + 1 or "" in cells:
                raise ValueError(f"malformed row in section {name!r}: {lines[i]!r}")
            dates.append(cells[0])
            rows.append([float(c) for c in cells[1:]])
            i += 1
        index = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d"), name="date")
        frame = pd.DataFrame(rows, index=index.as_unit(UNIT), columns=columns, dtype="float64")
        if not (frame.index.is_unique and frame.index.is_monotonic_increasing):
            raise ValueError(f"dates in section {name!r} are not strictly increasing")
        sections[name] = frame.mask(frame.isin(MISSING_CODES)) / 100.0
    if not sections:
        raise ValueError("no return sections found")
    return sections


def parse_monthly_factors(text: str) -> pd.DataFrame:
    """Parse the monthly factors file into decimals (Mkt-RF, SMB, HML, RF), indexed by the
    first day of each month. Only the first table is read; the annual one after it is not."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip().startswith(",")), None)
    if start is None:
        raise ValueError("no header row found")
    columns = [c.strip() for c in lines[start].split(",")][1:]
    if columns != FACTOR_COLUMNS:
        raise ValueError(f"unexpected factor columns: {columns}")
    months: list[str] = []
    rows: list[list[float]] = []
    for line in lines[start + 1 :]:
        cells = [c.strip() for c in line.split(",")]
        if not (len(cells[0]) == 6 and cells[0].isascii() and cells[0].isdigit()):
            break
        if len(cells) != len(columns) + 1 or "" in cells:
            raise ValueError(f"malformed factor row: {line!r}")
        months.append(cells[0])
        rows.append([float(c) for c in cells[1:]])
    if not months:
        raise ValueError("no monthly rows found")
    index = pd.DatetimeIndex(pd.to_datetime(months, format="%Y%m"), name="month").as_unit(UNIT)
    expected = pd.date_range(index[0], index[-1], freq="MS").as_unit(UNIT)
    if not index.equals(expected):
        raise ValueError("factor months are not consecutive")
    return pd.DataFrame(rows, index=index, columns=columns, dtype="float64") / 100.0


def parse_daily_factors(text: str) -> pd.DataFrame:
    """Parse a daily factors file into decimals (Mkt-RF, SMB, HML, RF) indexed by date, NaN
    where the library marks a value missing. Only the first table is read."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip().startswith(",")), None)
    if start is None:
        raise ValueError("no header row found")
    columns = [c.strip() for c in lines[start].split(",")][1:]
    if columns != FACTOR_COLUMNS:
        raise ValueError(f"unexpected factor columns: {columns}")
    dates: list[str] = []
    rows: list[list[float]] = []
    for line in lines[start + 1 :]:
        cells = [c.strip() for c in line.split(",")]
        if not _is_date(cells[0]):
            break
        if len(cells) != len(columns) + 1 or "" in cells:
            raise ValueError(f"malformed factor row: {line!r}")
        dates.append(cells[0])
        rows.append([float(c) for c in cells[1:]])
    if not dates:
        raise ValueError("no daily rows found")
    index = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d"), name="date").as_unit(UNIT)
    if not (index.is_unique and index.is_monotonic_increasing):
        raise ValueError("factor dates are not strictly increasing")
    frame = pd.DataFrame(rows, index=index, columns=columns, dtype="float64")
    return frame.mask(frame.isin(MISSING_CODES)) / 100.0


def daily_risk_free(monthly_rf: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """Each month's T-bill return spread evenly, with compounding, over that month's sessions:
    (1 + rf) ** (1 / sessions in the month) - 1. ``sessions`` must hold every session of each
    month it touches (the industry file's dates do); a month with no rate gives NaN."""
    days = pd.DatetimeIndex(sessions)
    if not (days.is_unique and days.is_monotonic_increasing):
        raise ValueError("sessions must be unique and sorted")
    month = days.to_period("M").to_timestamp().as_unit(UNIT)
    per_month = pd.Series(1, index=days).groupby(month).transform("size").to_numpy()
    rate = monthly_rf.reindex(month).to_numpy()
    return pd.Series((1.0 + rate) ** (1.0 / per_month) - 1.0, index=days, name="rf")


class FrenchClient:
    def __init__(self, http: HttpClient | None = None) -> None:
        self.http = http or HttpClient(user_agent(), min_interval=1.0, timeout=120.0)

    def industries_49_daily(self) -> dict[str, pd.DataFrame]:
        response = self.http.get(URL_49_INDUSTRIES_DAILY)
        return parse_daily_sections(read_zip_text(response.content))

    def factors_monthly(self) -> pd.DataFrame:
        response = self.http.get(URL_FACTORS_MONTHLY)
        return parse_monthly_factors(read_zip_text(response.content))

    def factors_daily(self, region: str) -> pd.DataFrame:
        """One of ``DAILY_FACTOR_FILES``: "us", "developed", "europe", "japan" or
        "asia_pacific_ex_japan"."""
        if region not in DAILY_FACTOR_FILES:
            raise ValueError(f"unknown region {region!r}")
        response = self.http.get(_FTP + DAILY_FACTOR_FILES[region])
        return parse_daily_factors(read_zip_text(response.content))
