"""Digests of the local data store, so that a later run can show it used the same data.

    python -m nvtrack.snapshot --key nvtrack-data-123 --out docs/results/data_snapshot.json
    python -m nvtrack.snapshot --check docs/results/data_snapshot.json

The development run records the SHA-256 of every file it downloaded, and the name of the
cache that keeps those files for the holdout run (docs/PREREGISTRATION.md §2.2: a rerun must
reproduce the same numbers). Only digests and sizes are written, never data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from nvtrack import config


def digests(root: str | Path) -> dict[str, dict[str, object]]:
    """SHA-256 and size of every file under ``root``, by path relative to it."""
    base = Path(root)
    out: dict[str, dict[str, object]] = {}
    for path in sorted(p for p in base.rglob("*") if p.is_file()):
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        out[path.relative_to(base).as_posix()] = {
            "sha256": digest,
            "bytes": path.stat().st_size,
        }
    return out


Digests = dict[str, dict[str, object]]


def differences(recorded: Digests, found: Digests) -> tuple[list[str], list[str], list[str]]:
    """Files missing, added or changed since ``recorded``."""
    missing = sorted(set(recorded) - set(found))
    added = sorted(set(found) - set(recorded))
    changed = sorted(
        name
        for name in set(recorded) & set(found)
        if recorded[name]["sha256"] != found[name]["sha256"]
    )
    return missing, added, changed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, help="default: NVTRACK_DATA_DIR or ./data")
    parser.add_argument("--key", default="", help="the cache that keeps these files")
    parser.add_argument("--out", type=Path, help="write the digests to this file")
    parser.add_argument("--check", type=Path, help="compare the data with these digests")
    args = parser.parse_args(argv)
    root = args.data_dir or config.data_dir()
    found = digests(root)
    if not found:
        print(f"no files under {root}", file=sys.stderr)
        return 1
    if args.check:
        recorded = json.loads(args.check.read_text(encoding="utf-8"))["files"]
        missing, added, changed = differences(recorded, found)
        for label, names in (("missing", missing), ("added", added), ("changed", changed)):
            for name in names:
                print(f"{label}: {name}", file=sys.stderr)
        if missing or added or changed:
            return 1
        print(f"{len(found)} files match {args.check}")
        return 0
    text = json.dumps({"cache_key": args.key, "files": found}, indent=1, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
