"""Data-quality checks and the coverage report for the local data store.

    python -m nvtrack.quality      # prints the report, writes <data>/reports/coverage.md

Exit code 1 if any check fails: duplicate or non-session price dates, missing sessions, broken
OHLC bars, non-positive prices, stale series, or FINRA files missing after their publication
date. Large one-day moves are listed for review but don't fail the check.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nvtrack import config, ingest
from nvtrack.connectors import finra, fred
from nvtrack.marketcal import nyse
from nvtrack.pit import store

OHLC_TOLERANCE = 1e-4  # relative; providers round adjusted prices
BIG_MOVE = 0.35  # |log return| worth a manual look
STALE_SESSIONS = 5  # prices: allowed sessions between the last bar and today
STALE_DAYS_FRED = 14  # DEXUSUK is released weekly


def check_bars(bars: pd.DataFrame, today: pd.Timestamp) -> dict[str, Any]:
    """Problems in one daily bar series. Keys ending in '!' are failures."""
    dates = pd.DatetimeIndex(bars["date"])
    sessions = nyse().sessions_in_range(dates.min(), dates.max())
    open_, high, low, close = (bars[c].to_numpy() for c in ("open", "high", "low", "close"))
    top = np.maximum(open_, close) * (1 - OHLC_TOLERANCE)
    bottom = np.minimum(open_, close) * (1 + OHLC_TOLERANCE)
    moves = np.abs(np.diff(np.log(close)))
    big = dates[1:][moves > BIG_MOVE]
    last_session = nyse().date_to_session(today, direction="previous")
    behind = len(nyse().sessions_in_range(dates.max(), last_session)) - 1
    return {
        "bars": len(bars),
        "first": dates.min().date().isoformat(),
        "last": dates.max().date().isoformat(),
        "duplicates!": int(dates.duplicated().sum()),
        "non_sessions!": int((~dates.isin(sessions)).sum()),
        "missing_sessions!": int((~sessions.isin(dates)).sum()),
        "ohlc_broken!": int(((high < top) | (low > bottom) | (high < low)).sum()),
        "non_positive!": int(((bars[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum()),
        "missing_ohlc": int(bars[["open", "high", "low"]].isna().any(axis=1).sum()),
        "sessions_behind": behind,
        "stale!": int(behind > STALE_SESSIONS),
        "big_moves": [d.date().isoformat() for d in big],
    }


def failures(checks: dict[str, Any]) -> list[str]:
    return [k.rstrip("!") for k, v in checks.items() if k.endswith("!") and v]


def summarize_series(pit: pd.DataFrame) -> pd.DataFrame:
    """One row per (entity, field): observations, first and last period, last availability."""
    grouped = pit.groupby(["entity", "field"], sort=True)
    return pd.DataFrame(
        {
            "rows": grouped.size(),
            "first": grouped["period_end"].min().dt.date,
            "last": grouped["period_end"].max().dt.date,
            "last_available": grouped["available_at"].max().dt.strftime("%Y-%m-%d %H:%M UTC"),
        }
    ).reset_index()


def _table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "---|" * len(frame.columns)
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def _load(name: str, root: Path) -> pd.DataFrame | None:
    return store.load(name, root) if store.dataset_path(name, root).exists() else None


def build_report(root: Path, now: pd.Timestamp | None = None) -> tuple[str, list[str]]:
    """The coverage report as markdown, and the list of failed checks."""
    now = now or ingest.now_utc()
    today = ingest.today_new_york(now)
    lines = [f"# Data coverage report\n\nGenerated {now:%Y-%m-%d %H:%M} UTC.\n"]
    failed: list[str] = []

    lines.append("## Prices (Yahoo)\n")
    rows = []
    for symbol in ingest.PRICE_SYMBOLS:
        path = ingest.price_path(root, symbol)
        if not path.exists():
            failed.append(f"prices {symbol}: not downloaded")
            continue
        checks = check_bars(pd.read_parquet(path), today)
        failed += [f"prices {symbol}: {name}" for name in failures(checks)]
        big = checks.pop("big_moves")
        rows.append({"symbol": symbol, **checks, "big_moves": ", ".join(big) or "-"})
    if rows:
        lines.append(_table(pd.DataFrame(rows)) + "\n")

    lines.append("## FRED\n")
    fred_pit = _load("fred", root)
    if fred_pit is None:
        failed.append("fred: not downloaded")
    else:
        summary = summarize_series(fred_pit)
        lines.append(_table(summary) + "\n")
        for row in summary.itertuples(index=False):
            if (today - pd.Timestamp(row.last)).days > STALE_DAYS_FRED:
                failed.append(f"fred {row.field}: stale (last {row.last})")
        expected = {s for s, spec in fred.SERIES.items() if not spec.revised}
        failed += [f"fred {s}: missing" for s in sorted(expected - set(summary["field"]))]

    lines.append("## FINRA short interest\n")
    expected_dates = finra.settlement_date_candidates(ingest.FINRA_START, today)
    published = [d for d in expected_dates if finra.short_interest_available_at(d) <= now]
    have = [d for d in published if ingest.raw_finra_path(root, d).exists()]
    gaps = [d.date().isoformat() for d in published if d not in set(have)]
    lines.append(
        f"Raw files: {len(have)} of {len(published)} published settlement dates since "
        f"{ingest.FINRA_START}. Gaps: {', '.join(gaps) or 'none'}.\n"
    )
    failed += [f"finra: missing file for {d}" for d in gaps]
    finra_pit = _load("finra_short_interest", root)
    if finra_pit is not None:
        short = finra_pit.loc[finra_pit["field"] == "short_interest"]
        lines.append(_table(summarize_series(short)) + "\n")

    lines.append("## SEC (NVDA)\n")
    facts, events = _load("sec_facts", root), _load("sec_events", root)
    if facts is None or events is None:
        lines.append("Not downloaded (needs NVTRACK_SEC_USER_AGENT).\n")
    else:
        ahead = facts["available_at"] < facts["period_end"].dt.tz_localize("UTC")
        lines.append(
            f"Facts: {len(facts)} rows, {facts['field'].nunique()} fields, periods "
            f"{facts['period_end'].min().date()} to {facts['period_end'].max().date()}; "
            f"{int(ahead.sum())} rows describe a period ending after their filing.\n\n"
            f"Events: {len(events)} rows; latest {events['period_end'].max().date()}.\n"
        )

    lines.append("## Ken French 49 industries (U1)\n")
    panel_path = Path(root) / "u1" / "french49_daily_value_weighted.parquet"
    if not panel_path.exists():
        failed.append("french: not downloaded")
    else:
        panel = pd.read_parquet(panel_path)
        missing = panel.isna().mean().sort_values(ascending=False)
        lines.append(
            f"{panel.shape[0]} days x {panel.shape[1]} industries, "
            f"{panel.index[0].date()} to {panel.index[-1].date()}. "
            f"Most missing: {missing.index[0]} ({missing.iloc[0]:.1%}).\n"
        )

    lines.append("## Result\n")
    lines.append("All checks passed.\n" if not failed else "\n".join(f"- {f}" for f in failed))
    return "\n".join(lines), failed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nvtrack.quality")
    parser.add_argument("--data-dir", type=Path, help="default: NVTRACK_DATA_DIR or ./data")
    args = parser.parse_args(argv)
    root = args.data_dir or config.data_dir()
    report, failed = build_report(root)
    path = Path(root) / "reports" / "coverage.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWritten to {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
