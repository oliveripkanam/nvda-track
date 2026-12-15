"""Point-in-time (PIT) storage: every value carries the moment it became public.

Long format, one row per (entity, field, period, revision):

=============  =======================  ===========================================
column         dtype                    meaning
=============  =======================  ===========================================
entity         str                      e.g. "CIK0001045810", "NVDA", "FRED"
field          str                      e.g. "us-gaap:Revenues[USD]", "short_interest", "VIXCLS"
period_start   datetime64[us]           start of the period covered (NaT for points)
period_end     datetime64[us]           end of the period / observation date
value          float64                  finite number
available_at   datetime64[us, UTC]      first moment the value was public
source         str                      e.g. "sec_companyfacts"
source_ref     str                      e.g. accession number or file name
=============  =======================  ===========================================

Extra columns are allowed and carried through. A later row with the same key and a later
``available_at`` is a revision: :func:`as_of` returns, for each key, the newest revision that
was public at the query time, and never anything published after it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nvtrack.config import data_dir
from nvtrack.marketcal import UNIT

KEY = ["entity", "field", "period_start", "period_end"]
REQUIRED_COLUMNS = [
    "entity",
    "field",
    "period_start",
    "period_end",
    "value",
    "available_at",
    "source",
    "source_ref",
]
_ORDER = [*KEY, "available_at", "source_ref", "value"]
_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


class PointInTimeError(ValueError):
    """Using this data would leak information that was not public at the time."""


def empty() -> pd.DataFrame:
    """An empty, correctly typed PIT frame."""
    return normalize(pd.DataFrame({column: [] for column in REQUIRED_COLUMNS}))


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a PIT frame and coerce it to the canonical dtypes (returns a copy)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"PIT frame is missing columns: {missing}")
    out = df.copy()
    for column in ("entity", "field", "source", "source_ref"):
        if out[column].isna().any():
            raise ValueError(f"column {column!r} has missing values")
        out[column] = out[column].astype(str)
    for column in ("period_start", "period_end"):
        dates = pd.to_datetime(out[column])
        if dates.dt.tz is not None:
            raise ValueError(f"{column} must hold tz-naive dates")
        out[column] = dates.dt.as_unit(UNIT)
    if out["period_end"].isna().any():
        raise ValueError("period_end has missing values")
    available = pd.to_datetime(out["available_at"])
    if len(available) and available.dt.tz is None:
        raise ValueError("available_at must be timezone-aware (UTC)")
    if available.isna().any():
        raise ValueError("available_at has missing values")
    if available.dt.tz is None:  # only reachable for an empty frame
        available = available.dt.tz_localize("UTC")
    out["available_at"] = available.dt.tz_convert("UTC").dt.as_unit(UNIT)
    out["value"] = pd.to_numeric(out["value"], errors="raise").astype("float64")
    if not np.isfinite(out["value"].to_numpy()).all():
        raise ValueError("value must be finite (drop missing observations before storing)")
    return out.reset_index(drop=True)


def _utc(when: Any) -> pd.Timestamp:
    ts = pd.Timestamp(when)
    if ts.tzinfo is None:
        raise ValueError("query time must be timezone-aware, e.g. decision_time(date)")
    return ts.tz_convert("UTC")


def as_of(df: pd.DataFrame, when: Any) -> pd.DataFrame:
    """Everything public at ``when``: for each key, the newest revision available then."""
    t = _utc(when)
    visible = df.loc[df["available_at"] <= t]
    if visible.empty:
        return visible.reset_index(drop=True)
    ordered = visible.sort_values(_ORDER)
    return ordered.drop_duplicates(subset=KEY, keep="last").reset_index(drop=True)


def latest(df: pd.DataFrame, when: Any) -> pd.DataFrame:
    """For each (entity, field), the most recent period that was public at ``when``."""
    snapshot = as_of(df, when)
    if snapshot.empty:
        return snapshot
    ordered = snapshot.sort_values(
        ["entity", "field", "period_end", "period_start", "available_at"]
    )
    return ordered.drop_duplicates(subset=["entity", "field"], keep="last").reset_index(drop=True)


def dataset_path(name: str, root: str | Path | None = None) -> Path:
    """Location of a stored dataset: <data dir>/pit/<name>.parquet."""
    if not _NAME_RE.match(name):
        raise ValueError(f"invalid dataset name: {name!r}")
    base = Path(root) if root is not None else data_dir()
    return base / "pit" / f"{name}.parquet"


def save(df: pd.DataFrame, name: str, root: str | Path | None = None) -> Path:
    """Validate and write a dataset atomically (write to a temp file, then replace)."""
    frame = normalize(df)
    path = dataset_path(name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def load(name: str, root: str | Path | None = None) -> pd.DataFrame:
    """Read a stored dataset. Raises FileNotFoundError if it doesn't exist."""
    path = dataset_path(name, root)
    if not path.exists():
        raise FileNotFoundError(path)
    return normalize(pd.read_parquet(path))


def stamp_silent_revisions(stored: pd.DataFrame, new: pd.DataFrame, seen_at: Any) -> pd.DataFrame:
    """Prepare a fresh download for merging, so a quietly changed value can't leak backwards.

    Sources are re-downloaded in full, and each row's ``available_at`` comes from a rule (for
    example, the acceptance time of the filing that reported it). If a source later changes a
    value it had already published under the same ``source_ref``, the rule would date the new
    value back to the original publication. Such rows get ``available_at = max(rule, seen_at)``.

    Rows whose value equals the latest stored value for the same key and ``source_ref`` are
    dropped as already stored. Rows for a key and ``source_ref`` never stored keep their rule
    time: a first download is assumed to show the value as first published. Several values
    for one key and ``source_ref`` in a single download are reduced to the largest, which is
    also the one ``as_of`` would pick.
    """
    seen = _utc(seen_at)
    fresh = normalize(new)
    group = [*KEY, "source_ref"]
    fresh = fresh.sort_values([*group, "value"]).drop_duplicates(subset=group, keep="last")
    if stored.empty or fresh.empty:
        return fresh.reset_index(drop=True)
    previous = (
        stored.sort_values([*group, "available_at", "value"])
        .drop_duplicates(subset=group, keep="last")[[*group, "value"]]
        .rename(columns={"value": "_stored"})
    )
    merged = fresh.merge(previous, on=group, how="left", validate="one_to_one")
    known = merged["_stored"].notna()
    same = known & (merged["value"] == merged["_stored"])
    changed = known & ~same
    merged["available_at"] = merged["available_at"].where(
        ~changed | (merged["available_at"] >= seen), seen
    )
    return normalize(merged.loc[~same].drop(columns="_stored"))


def upsert(
    df: pd.DataFrame,
    name: str,
    root: str | Path | None = None,
    *,
    seen_at: Any = None,
) -> pd.DataFrame:
    """Merge new rows into a stored dataset; identical rows are kept once. Idempotent.

    Pass ``seen_at`` (the download time) when ``df`` is a fresh full download, so that values
    the source changed after publishing are dated from when they were first seen
    (see :func:`stamp_silent_revisions`).
    """
    path = dataset_path(name, root)
    stored = load(name, root) if path.exists() else empty()
    new = normalize(df) if seen_at is None else stamp_silent_revisions(stored, df, seen_at)
    combined = pd.concat([stored, new], ignore_index=True) if len(stored) else new
    combined = combined.drop_duplicates(subset=_ORDER, keep="first")
    combined = combined.sort_values(_ORDER).reset_index(drop=True)
    save(combined, name, root)
    return combined
