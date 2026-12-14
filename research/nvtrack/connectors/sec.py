"""SEC EDGAR: XBRL company facts and the filing index, with point-in-time availability.

Endpoints (free, no key; the SEC asks for a declared User-Agent and at most 10 requests/s):

* ``/submissions/CIK##########.json``: the filing index. ``filings.recent`` holds the latest
  filings in columnar form; older ones are in extra pages listed in ``filings.files``, which
  use the same columnar layout at their top level.
* ``/api/xbrl/companyfacts/CIK##########.json``: every XBRL fact the company has filed, each
  with the accession number and filing date of the filing that reported it.

Availability rule (PLAN.md section 7)
-------------------------------------
``acceptanceDateTime`` is UTC (checked against EDGAR's index pages, which show the same
instant in Eastern time). A filing counts as public at the later of its acceptance time and
06:00 New York time on its filing date. Filings accepted after EDGAR's 17:30 cut-off carry the
next business day's filing date, so the rule moves them to that morning. Old filings carry a
midnight placeholder instead of a real acceptance time; those, and filings with no acceptance
time, count as public at 22:00 New York time on the filing date, when EDGAR stops accepting.
Decisions are taken at 18:00, so the exact time within that evening doesn't matter.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from nvtrack.config import sec_user_agent
from nvtrack.http import HttpClient
from nvtrack.marketcal import NY_TZ, UNIT, ny_time
from nvtrack.pit.store import KEY, REQUIRED_COLUMNS, normalize

DATA_BASE = "https://data.sec.gov"
MIN_INTERVAL = 0.2  # seconds between requests: 5 per second, half the SEC's limit
EARLIEST_HOUR_ET = 6  # EDGAR starts accepting filings at 06:00 ET
FALLBACK_HOUR_ET = 22  # ... and stops at 22:00 ET

EVENT_FORMS = frozenset({"8-K", "8-K/A", "NT 10-Q", "NT 10-K", "10-Q", "10-Q/A", "10-K", "10-K/A"})
ITEM_FORMS = frozenset({"8-K", "8-K/A"})

FILING_COLUMNS = {
    "accessionNumber": "accession",
    "form": "form",
    "filingDate": "filing_date",
    "reportDate": "report_date",
    "acceptanceDateTime": "acceptance_utc",
    "items": "items",
    "primaryDocument": "primary_document",
}
FACT_COLUMNS = [
    "cik",
    "taxonomy",
    "concept",
    "unit",
    "start",
    "end",
    "value",
    "fy",
    "fp",
    "form",
    "accession",
    "filed",
    "frame",
]
_PAGE_NAME = re.compile(r"^CIK\d{10}-submissions-\d{3}\.json$")


def cik10(cik: int | str) -> str:
    """Zero-padded 10-digit CIK, e.g. 1045810 -> '0001045810'."""
    text = str(cik).strip().upper().removeprefix("CIK")
    if not (text.isascii() and text.isdigit()) or len(text) > 10:
        raise ValueError(f"invalid CIK: {cik!r}")
    return text.zfill(10)


def filing_available_at(filing_date: Any, acceptance_utc: Any) -> Any:
    """When filings count as public (UTC). Takes two scalars or two aligned Series."""
    scalar = np.ndim(filing_date) == 0
    dates = pd.Series([filing_date] if scalar else filing_date)
    accepted = pd.Series([acceptance_utc] if scalar else acceptance_utc, index=dates.index)
    accepted = pd.to_datetime(accepted, utc=True).dt.as_unit(UNIT)
    morning = ny_time(dates, EARLIEST_HOUR_ET)
    fallback = ny_time(dates, FALLBACK_HOUR_ET)
    local = accepted.dt.tz_convert(NY_TZ)
    placeholder = (local - local.dt.normalize()) == pd.Timedelta(0)
    unknown = accepted.isna() | placeholder
    result = accepted.where(accepted > morning, morning)
    result = result.where(~unknown, fallback).rename("available_at")
    return result.iloc[0] if scalar else result


def _filing_block(block: Mapping[str, Any]) -> pd.DataFrame:
    n = len(block.get("accessionNumber") or [])
    data: dict[str, list[Any]] = {}
    for source, column in FILING_COLUMNS.items():
        values = block.get(source)
        if values is None:
            values = [""] * n
        if len(values) != n:
            raise ValueError(f"submissions column {source!r} has {len(values)} rows, not {n}")
        data[column] = list(values)
    return pd.DataFrame(data)


def parse_filings(
    main: Mapping[str, Any], extra_pages: Iterable[Mapping[str, Any]] = ()
) -> pd.DataFrame:
    """The filing index as one frame, one row per accession number, oldest first."""
    recent = (main.get("filings") or {}).get("recent") or {}
    frame = pd.concat([_filing_block(block) for block in [recent, *extra_pages]], ignore_index=True)
    for column in ("accession", "form", "items", "primary_document"):
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame["filing_date"] = pd.to_datetime(frame["filing_date"], format="%Y-%m-%d").dt.as_unit(UNIT)
    frame["report_date"] = pd.to_datetime(
        frame["report_date"], format="%Y-%m-%d", errors="coerce"
    ).dt.as_unit(UNIT)
    frame["acceptance_utc"] = pd.to_datetime(
        frame["acceptance_utc"], utc=True, format="ISO8601", errors="coerce"
    ).dt.as_unit(UNIT)
    frame = frame.loc[frame["accession"] != ""]
    frame = frame.drop_duplicates(subset="accession", keep="first").reset_index(drop=True)
    frame["available_at"] = filing_available_at(frame["filing_date"], frame["acceptance_utc"])
    return frame.sort_values(["available_at", "accession"]).reset_index(drop=True)


def parse_company_facts(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Flatten a companyfacts payload: one row per reported fact."""
    cik = int(payload["cik"])
    rows = []
    for taxonomy, concepts in (payload.get("facts") or {}).items():
        for concept, body in concepts.items():
            for unit, observations in (body.get("units") or {}).items():
                for obs in observations:
                    rows.append(
                        (
                            cik,
                            taxonomy,
                            concept,
                            unit,
                            obs.get("start"),
                            obs.get("end"),
                            obs.get("val"),
                            obs.get("fy"),
                            obs.get("fp"),
                            obs.get("form"),
                            obs.get("accn"),
                            obs.get("filed"),
                            obs.get("frame"),
                        )
                    )
    frame = pd.DataFrame(rows, columns=FACT_COLUMNS)
    frame["cik"] = frame["cik"].astype("int64")
    for column in ("start", "end", "filed"):
        frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d").dt.as_unit(UNIT)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce").astype("float64")
    frame["fy"] = pd.to_numeric(frame["fy"], errors="coerce").astype("Int64")
    for column in ("taxonomy", "concept", "unit", "fp", "form", "accession", "frame"):
        frame[column] = frame[column].astype("str")
    return frame


def facts_to_pit(facts: pd.DataFrame, filings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Company facts as point-in-time rows.

    A fact becomes public with the filing that reported it: its time is looked up by
    accession number in the filing index when one is given, otherwise 22:00 New York time on
    the filing date. A value re-reported in a later filing is a later revision of the same key.

    A few facts describe periods that end after the filing (e.g. a dividend declared for the
    next quarter, a buyback authorisation), so ``period_end`` can be later than
    ``available_at``. That is not a leak: the value was in the filing when it was published.
    """
    usable = facts.loc[facts["end"].notna() & facts["value"].notna() & facts["filed"].notna()]
    available = ny_time(usable["filed"], FALLBACK_HOUR_ET)
    if filings is not None and len(filings):
        lookup = filings.drop_duplicates("accession").set_index("accession")["available_at"]
        known = usable["accession"].map(lookup)
        available = known.where(known.notna(), available)
    pit = pd.DataFrame(
        {
            "entity": usable["cik"].map(lambda c: f"CIK{cik10(c)}"),
            "field": usable["taxonomy"] + ":" + usable["concept"] + "[" + usable["unit"] + "]",
            "period_start": usable["start"],
            "period_end": usable["end"],
            "value": usable["value"],
            "available_at": available,
            "source": "sec_companyfacts",
            "source_ref": usable["accession"],
            "fy": usable["fy"],
            "fp": usable["fp"],
            "form": usable["form"],
            "frame": usable["frame"],
            "filed": usable["filed"],
        }
    )
    pit = normalize(pit)
    pit = pit.drop_duplicates(subset=[*KEY, "available_at", "source_ref", "value"])
    return pit.sort_values(["available_at", *KEY]).reset_index(drop=True)


def filings_to_events(filings: pd.DataFrame, cik: int | str) -> pd.DataFrame:
    """Event counts per filing date, as point-in-time rows.

    Fields are ``sec:<form>`` for each form in ``EVENT_FORMS``, plus ``sec:<form>:item:<n>``
    for each 8-K item. The value is the running count of such filings that day, in order of
    availability, so a snapshot taken mid-day counts only what had been filed by then.
    """
    entity = f"CIK{cik10(cik)}"
    rows = []
    for record in filings.loc[filings["form"].isin(EVENT_FORMS)].itertuples(index=False):
        fields = [f"sec:{record.form}"]
        if record.form in ITEM_FORMS and isinstance(record.items, str):
            items = (item.strip() for item in record.items.split(","))
            fields += [f"sec:{record.form}:item:{item}" for item in items if item]
        for field in dict.fromkeys(fields):
            rows.append((entity, field, record.filing_date, record.available_at, record.accession))
    events = pd.DataFrame(
        rows, columns=["entity", "field", "period_end", "available_at", "source_ref"]
    )
    events = events.sort_values(["field", "period_end", "available_at", "source_ref"])
    events["value"] = events.groupby(["field", "period_end"]).cumcount() + 1
    events["period_start"] = pd.NaT
    events["source"] = "sec_submissions"
    events = normalize(events[REQUIRED_COLUMNS])
    return events.sort_values(["available_at", "field"]).reset_index(drop=True)


class SecClient:
    """Fetches EDGAR JSON. Needs NVTRACK_SEC_USER_AGENT ("name email") unless given one."""

    def __init__(self, user_agent: str | None = None, http: HttpClient | None = None) -> None:
        self.http = http or HttpClient(user_agent or sec_user_agent(), min_interval=MIN_INTERVAL)

    def _json(self, path: str) -> dict[str, Any]:
        return self.http.get(f"{DATA_BASE}{path}").json()

    def company_facts(self, cik: int | str) -> dict[str, Any]:
        return self._json(f"/api/xbrl/companyfacts/CIK{cik10(cik)}.json")

    def submissions(self, cik: int | str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The main submissions document and its extra pages of older filings."""
        main = self._json(f"/submissions/CIK{cik10(cik)}.json")
        pages = []
        for entry in (main.get("filings") or {}).get("files") or []:
            name = str(entry.get("name", ""))
            if not _PAGE_NAME.match(name):
                raise ValueError(f"unexpected submissions page name: {name!r}")
            pages.append(self._json(f"/submissions/{name}"))
        return main, pages

    def filings(self, cik: int | str) -> pd.DataFrame:
        main, pages = self.submissions(cik)
        return parse_filings(main, pages)
