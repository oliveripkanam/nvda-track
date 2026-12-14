"""Kenneth R. French Data Library: 49 industry portfolios, daily returns since July 1926.

Universe U1 in PLAN.md: a long, survivorship-free panel (it includes "Chips", semiconductors)
for testing timing rules far outside NVDA's own history. The file gives returns in percent;
they are converted to decimals here, and -99.99 / -999 mark missing values.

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


class FrenchClient:
    def __init__(self, http: HttpClient | None = None) -> None:
        self.http = http or HttpClient(user_agent(), min_interval=1.0, timeout=120.0)

    def industries_49_daily(self) -> dict[str, pd.DataFrame]:
        response = self.http.get(URL_49_INDUSTRIES_DAILY)
        return parse_daily_sections(read_zip_text(response.content))
