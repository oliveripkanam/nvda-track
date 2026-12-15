"""Download every connected source into the local data store (``NVTRACK_DATA_DIR``, default
``./data``, which is gitignored).

    python -m nvtrack.ingest                  # all sources
    python -m nvtrack.ingest fred prices      # some of them
    python -m nvtrack.ingest --rebuild fred   # drop stored rows first (after a rule change)

Where things go (under the data directory):

* ``pit/<dataset>.parquet``: point-in-time rows (fred, finra_short_interest, sec_facts,
  sec_events). Re-running is safe: unchanged rows aren't duplicated, and a value a source
  changes after publishing is dated from when it was first seen (``pit.store.upsert``).
* ``prices/yahoo/<symbol>.parquet``: daily bars, replaced on each run because the provider
  back-adjusts history for splits and dividends.
* ``u1/french49_daily_<weighting>.parquet``: the Ken French 49-industry panel,
  ``u1/french_factors_monthly.parquet``: the monthly factors with the T-bill return, and
  ``u1/french_factors_daily_us.parquet``: the daily US market factor (U1's market context).
* ``u4/french_factors_daily_<region>.parquet``: daily market factors of the developed
  markets and three regions, universe U4. U4 is a holdout (docs/PREREGISTRATION.md): this
  only stores it; ``nvtrack.universes`` refuses to read it until the holdout is opened.
* ``raw/finra/shrtYYYYMMDD.parquet`` and ``raw/sec/``: parsed source files, kept so universes
  can be built later without downloading everything again.

Availability rules are applied when rows are first stored. After changing a rule, rebuild the
affected dataset with ``--rebuild``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from nvtrack import config
from nvtrack.connectors import finra, fred, french, sec, yahoo
from nvtrack.marketcal import NY_TZ, to_date
from nvtrack.pit import store

log = logging.getLogger("nvtrack.ingest")

NVDA_CIK = 1045810
PRICE_SYMBOLS = ("NVDA", "SMH", "SOXX", "QQQ", "SPY")
PRICE_START = "1990-01-02"
FINRA_START = "2018-01-01"
FINRA_REFRESH_DAYS = 90  # re-download recent files to pick up FINRA's corrections
SHORT_INTEREST_SYMBOLS = ("NVDA", "AMD", "AVGO", "INTC", "MU", "QCOM", "TSM", "SMH", "SOXX")
PIT_DATASETS = {
    "fred": ("fred",),
    "finra": ("finra_short_interest",),
    "sec": ("sec_facts", "sec_events"),
}


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def today_new_york(now: pd.Timestamp) -> pd.Timestamp:
    return to_date(now.tz_convert(NY_TZ))


def write_parquet(frame: pd.DataFrame, path: Path, *, index: bool = False) -> Path:
    """Write atomically: a crash mid-write never leaves a truncated file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=index)
    os.replace(tmp, path)
    return path


def ingest_fred(root: Path, client: Any = None, *, now: pd.Timestamp | None = None) -> dict:
    """Every FRED series that has an availability rule (revised series are skipped)."""
    client = client or fred.FredClient()
    seen = now or now_utc()
    frames = [
        fred.fred_to_pit(client.fetch(series_id), series_id)
        for series_id, spec in fred.SERIES.items()
        if not spec.revised
    ]
    stored = store.upsert(pd.concat(frames, ignore_index=True), "fred", root, seen_at=seen)
    return {"series": len(frames), "rows": len(stored)}


def raw_finra_path(root: Path, date: pd.Timestamp) -> Path:
    return Path(root) / "raw" / "finra" / f"shrt{date:%Y%m%d}.parquet"


def ingest_finra(
    root: Path,
    client: Any = None,
    *,
    now: pd.Timestamp | None = None,
    start: Any = FINRA_START,
    symbols: Sequence[str] = SHORT_INTEREST_SYMBOLS,
) -> dict:
    """Short-interest files since ``start``; raw files are cached, recent ones re-downloaded."""
    client = client or finra.FinraClient()
    seen = now or now_utc()
    today = today_new_york(seen)
    frames, gaps, pending, downloaded = [], [], [], 0
    for date in finra.settlement_date_candidates(start, today):
        path = raw_finra_path(root, date)
        cached = path.exists()
        frame = None
        if not cached or (today - date).days <= FINRA_REFRESH_DAYS:
            frame = client.fetch_short_interest(date)
            if frame is not None:
                write_parquet(frame, path)
                downloaded += 1
        if frame is None and cached:
            frame = pd.read_parquet(path)
        if frame is None:
            if finra.short_interest_available_at(date) <= seen:
                gaps.append(date.date().isoformat())  # should have been published by now
            else:
                pending.append(date.date().isoformat())  # not published yet
            continue
        frames.append(frame.loc[frame["symbol"].isin(list(symbols))])
    if not frames:
        raise RuntimeError("no short-interest files found")
    pit = finra.short_interest_to_pit(pd.concat(frames, ignore_index=True))
    stored = store.upsert(pit, "finra_short_interest", root, seen_at=seen)
    return {
        "files": len(frames),
        "downloaded": downloaded,
        "gaps": gaps,
        "pending": pending,
        "rows": len(stored),
    }


def ingest_french(root: Path, client: Any = None, **_: Any) -> dict:
    client = client or french.FrenchClient()
    sections = client.industries_49_daily()
    for weighting, frame in sections.items():
        write_parquet(frame, Path(root) / "u1" / f"french49_daily_{weighting}.parquet", index=True)
    factors = client.factors_monthly()
    write_parquet(factors, Path(root) / "u1" / "french_factors_monthly.parquet", index=True)
    daily = client.factors_daily("us")
    write_parquet(daily, Path(root) / "u1" / "french_factors_daily_us.parquet", index=True)
    panel = sections["value_weighted"]
    return {
        "industries": panel.shape[1],
        "days": panel.shape[0],
        "first": panel.index[0].date().isoformat(),
        "last": panel.index[-1].date().isoformat(),
        "factor_months": f"{factors.index[0]:%Y-%m} to {factors.index[-1]:%Y-%m}",
        "us_factor_days": f"{daily.index[0].date()} to {daily.index[-1].date()}",
    }


U4_REGIONS = ("developed", "europe", "japan", "asia_pacific_ex_japan")


def ingest_markets(root: Path, client: Any = None, **_: Any) -> dict:
    """The developed-market daily factor files (universe U4). Reports coverage only: U4 is
    a holdout, so nothing here looks at its returns."""
    client = client or french.FrenchClient()
    summary = {}
    for region in U4_REGIONS:
        frame = client.factors_daily(region)
        write_parquet(
            frame, Path(root) / "u4" / f"french_factors_daily_{region}.parquet", index=True
        )
        summary[region] = f"{len(frame)} days {frame.index[0].date()}..{frame.index[-1].date()}"
    return summary


def price_path(root: Path, symbol: str, kind: str = "bars") -> Path:
    safe = "".join(c if c.isalnum() else "_" for c in symbol.upper())
    suffix = "" if kind == "bars" else f"_{kind}"
    return Path(root) / "prices" / "yahoo" / f"{safe}{suffix}.parquet"


def ingest_prices(
    root: Path,
    client: Any = None,
    *,
    now: pd.Timestamp | None = None,
    symbols: Sequence[str] = PRICE_SYMBOLS,
) -> dict:
    client = client or yahoo.YahooClient()
    seen = now or now_utc()
    summary = {}
    for symbol in symbols:
        data = client.daily(symbol, PRICE_START, now=seen)
        if data.bars.empty:
            raise RuntimeError(f"no price bars for {symbol}")
        write_parquet(data.bars, price_path(root, symbol))
        write_parquet(data.dividends, price_path(root, symbol, "dividends"))
        write_parquet(data.splits, price_path(root, symbol, "splits"))
        first, last = data.bars["date"].iloc[[0, -1]]
        summary[symbol] = f"{len(data.bars)} bars {first.date()}..{last.date()}"
    return summary


def ingest_sec(
    root: Path, client: Any = None, *, now: pd.Timestamp | None = None, cik: int = NVDA_CIK
) -> dict:
    """NVDA's filing index, XBRL facts and filing events. Needs NVTRACK_SEC_USER_AGENT."""
    client = client or sec.SecClient()
    seen = now or now_utc()
    filings = client.filings(cik)
    write_parquet(filings, Path(root) / "raw" / "sec" / f"CIK{sec.cik10(cik)}_filings.parquet")
    facts = sec.parse_company_facts(client.company_facts(cik))
    stored_facts = store.upsert(sec.facts_to_pit(facts, filings), "sec_facts", root, seen_at=seen)
    events = sec.filings_to_events(filings, cik)
    stored_events = store.upsert(events, "sec_events", root, seen_at=seen)
    return {
        "filings": len(filings),
        "fact_rows": len(stored_facts),
        "event_rows": len(stored_events),
    }


SOURCES: dict[str, Callable[..., dict]] = {
    "fred": ingest_fred,
    "finra": ingest_finra,
    "french": ingest_french,
    "markets": ingest_markets,
    "prices": ingest_prices,
    "sec": ingest_sec,
}


def rebuild(root: Path, source: str) -> None:
    """Delete a source's point-in-time datasets so the next ingest recomputes every row."""
    for name in PIT_DATASETS.get(source, ()):
        path = store.dataset_path(name, root)
        if path.exists():
            path.unlink()
            log.info("removed %s", path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nvtrack.ingest", description="Download data into the local store."
    )
    parser.add_argument("sources", nargs="*", help=f"any of: {', '.join(SOURCES)} (default: all)")
    parser.add_argument("--data-dir", type=Path, help="default: NVTRACK_DATA_DIR or ./data")
    parser.add_argument(
        "--rebuild", action="store_true", help="drop the sources' stored rows first"
    )
    args = parser.parse_args(argv)
    unknown = sorted(set(args.sources) - set(SOURCES))
    if unknown:
        parser.error(f"unknown sources: {', '.join(unknown)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = args.data_dir or config.data_dir()
    failed, skipped = [], []
    for name in args.sources or list(SOURCES):
        try:
            if args.rebuild:
                rebuild(root, name)
            log.info("%s: %s", name, SOURCES[name](root))
        except config.ConfigError as exc:
            log.warning("%s skipped: %s", name, exc)
            skipped.append(name)
        except Exception:
            log.exception("%s failed", name)
            failed.append(name)
    if skipped:
        log.warning("skipped: %s", ", ".join(skipped))
    if failed:
        log.error("failed: %s", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
