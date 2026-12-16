"""The weekly ledger (PLAN.md §7.8, docs/PREREGISTRATION.md §10) in "no validated edge" mode.

Each week the job records what the site showed at the decision after the week's last close:
the drawdown model's probability and the risk numbers, under the configuration ``CONFIG``.
This mode has no target or position. The database numbers each entry and chains it to the one
before (the migration's trigger); the job can only add entries, one per decision.

* ``inputs_sha256`` is the SHA-256 of the canonical JSON of what made the probability: the
  decision's session, the model's version and the raw features (also in ``details``).
* A run records every decision of the last ``BACKFILL`` weeks that the current model covers
  and that has no entry, so a week the job missed is filled in later; ``recorded_at`` says
  when. The very first entry is only the latest decision, and nothing before it is added.
* **The anchor.** After each run the job checks the whole chain (``ledger_check``) and writes
  its length and head to a file, which the workflow commits to the repository's ``ledger``
  branch. If a later run finds the database's chain broken, shorter than the anchor, or with
  another entry at the anchor's position, the database's copy was rewritten, and the job
  stops with an error.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from nvtrack.live.risk import Forecast, Risk
from nvtrack.marketcal import to_date

CONFIG = "no-edge"
BACKFILL = 8
GENESIS = "0" * 64
_HASH = re.compile(r"[0-9a-f]{64}")


class LedgerBroken(RuntimeError):
    """The database's ledger doesn't match its own chain or the anchor."""


def _is_hash(value: Any) -> bool:
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def canonical(value: Any) -> str:
    """JSON with sorted keys and no spaces: the same value always gives the same text."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_record(
    decisions: Iterable[pd.Timestamp],
    recorded: Iterable[pd.Timestamp],
    *,
    empty: bool,
) -> list[pd.Timestamp]:
    """Which ``decisions`` to record: those after the first entry that have none, or only the
    latest when the ledger is ``empty``. ``decisions`` are those of the last ``BACKFILL``
    weeks that the job can forecast."""
    candidates = sorted({to_date(t) for t in decisions})
    done = {to_date(t) for t in recorded}
    if empty or not done:
        return candidates[-1:]
    return [t for t in candidates if t > min(done) and t not in done]


def entry(forecast: Forecast, risk: Risk | None) -> dict[str, Any]:
    """The row for one weekly decision. A feature the model couldn't compute (it counts as
    the training mean) is null."""
    features = {k: (v if math.isfinite(v) else None) for k, v in forecast.features.items()}
    inputs = {
        "decided_on": forecast.decided_on.strftime("%Y-%m-%d"),
        "model_version": forecast.model_version,
        "features": features,
    }
    details: dict[str, Any] = {
        "p_dd": forecast.probability,
        "features": features,
        "refit": forecast.refit,
        "valid_until": forecast.valid_until.strftime("%Y-%m-%d"),
        "reference_difference": forecast.reference_difference,
    }
    if risk is not None:
        details["risk"] = risk.to_json()
    return {
        "decided_on": inputs["decided_on"],
        "config": CONFIG,
        "model_version": forecast.model_version,
        "target_pct": None,
        "position_pct": None,
        "inputs_sha256": sha256(canonical(inputs)),
        "details": details,
    }


# --- the anchor ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Anchor:
    """The chain's length and the hash of its last entry. The file changes only when the
    ledger grows, so the branch's history shows when each entry was anchored."""

    entries: int
    head: str

    def to_json(self) -> dict[str, Any]:
        return {"entries": self.entries, "head": self.head}


def read_anchor(path: Path) -> Anchor | None:
    """The anchor in ``path``; None if the file doesn't exist or is empty."""
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise LedgerBroken(f"{path} isn't a ledger anchor") from None
    entries = data.get("entries") if isinstance(data, dict) else None
    head = data.get("head") if isinstance(data, dict) else None
    if type(entries) is not int or entries < 0 or not _is_hash(head):
        raise LedgerBroken(f"{path} isn't a ledger anchor")
    return Anchor(entries, head)


def write_anchor(path: Path, anchor: Anchor) -> None:
    text = json.dumps(anchor.to_json(), indent=2, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def check(result: Any, anchor: Anchor | None, hash_at: Mapping[int, str]) -> Anchor:
    """The chain as ``ledger_check`` found it, checked against the previous anchor.
    ``hash_at`` maps the anchor's position to the hash the database has there."""
    rows = result if isinstance(result, list) else [result]
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise LedgerBroken("ledger_check sent something unexpected")
    found = rows[0]
    entries, intact, head = found.get("entries"), found.get("intact"), found.get("head")
    if type(entries) is not int or not _is_hash(head):
        raise LedgerBroken("ledger_check sent something unexpected")
    if intact is not True:
        raise LedgerBroken(f"the ledger's chain breaks after entry {entries}")
    if anchor is not None:
        if entries < anchor.entries:
            raise LedgerBroken(
                f"the ledger has {entries} entries, fewer than the {anchor.entries} anchored"
            )
        if anchor.entries > 0 and hash_at.get(anchor.entries) != anchor.head:
            raise LedgerBroken(f"entry {anchor.entries} isn't the one anchored")
    return Anchor(entries, head)
