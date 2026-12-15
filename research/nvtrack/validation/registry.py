"""Trial registry: an append-only, hash-chained log of every configuration ever evaluated.

The deflated Sharpe ratio needs the number of trials behind a result. Each evaluation is
recorded as one JSON line with the hash of the previous line, so deleting or editing a past
trial breaks the chain and ``verify`` fails. The file lives in the public repository, so its
git history also timestamps every trial.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

GENESIS = "0" * 64


class RegistryError(RuntimeError):
    """The registry file has been altered or is malformed."""


def _plain(value: Any) -> Any:
    """JSON fallback for numpy scalars and arrays."""
    if isinstance(value, np.generic | np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON-serialisable")


def _canonical(entry: Mapping[str, Any]) -> str:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_plain)


def _digest(entry: Mapping[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


class TrialRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        try:
            return [json.loads(line) for line in lines if line.strip()]
        except json.JSONDecodeError as exc:
            raise RegistryError(f"malformed registry line: {exc}") from exc

    def verify(self, entries: list[dict[str, Any]] | None = None) -> int:
        """Check the chain; return the number of entries. Raises RegistryError if broken."""
        entries = self.entries() if entries is None else entries
        previous = GENESIS
        for number, entry in enumerate(entries, start=1):
            if entry.get("id") != number:
                raise RegistryError(f"entry {number} has id {entry.get('id')!r}")
            if entry.get("prev_hash") != previous:
                raise RegistryError(f"entry {number} does not follow entry {number - 1}")
            if entry.get("hash") != _digest(entry):
                raise RegistryError(f"entry {number} was modified after it was recorded")
            previous = entry["hash"]
        return len(entries)

    def record(
        self,
        *,
        family: str,
        name: str,
        params: Mapping[str, Any],
        universe: str,
        split: str,
        metrics: Mapping[str, Any] | None = None,
        note: str = "",
        now: pd.Timestamp | None = None,
    ) -> dict[str, Any]:
        """Append one trial and return it as stored. Parameters and metrics must be
        JSON-serialisable (numpy numbers are converted) and finite."""
        entries = self.entries()
        self.verify(entries)
        moment = now if now is not None else pd.Timestamp.now(tz="UTC")
        if moment.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        entry: dict[str, Any] = {
            "id": len(entries) + 1,
            "recorded_at": moment.tz_convert("UTC").isoformat(),
            "family": family,
            "name": name,
            "params": dict(params),
            "universe": universe,
            "split": split,
            "metrics": dict(metrics or {}),
            "note": note,
            "prev_hash": entries[-1]["hash"] if entries else GENESIS,
        }
        entry["hash"] = _digest(entry)
        line = _canonical(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
        return json.loads(line)

    def find(
        self,
        *,
        family: str,
        name: str,
        params: Mapping[str, Any],
        universe: str,
        split: str,
    ) -> dict[str, Any] | None:
        """The first recorded trial with exactly these settings, or None. Parameters are
        compared as they are stored (JSON), so numpy numbers match plain ones."""
        wanted = json.loads(_canonical(dict(params)))
        key = (family, name, universe, split)
        for entry in self.entries():
            stored = (entry["family"], entry["name"], entry["universe"], entry["split"])
            if stored == key and entry["params"] == wanted:
                return entry
        return None

    def count(self, *, family: str | None = None, universe: str | None = None) -> int:
        """Number of recorded trials, optionally within one family or universe."""
        return sum(
            1
            for e in self.entries()
            if (family is None or e["family"] == family)
            and (universe is None or e["universe"] == universe)
        )
