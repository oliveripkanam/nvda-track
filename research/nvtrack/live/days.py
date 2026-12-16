"""Days in the daily job's messages, written as the website writes them (``formatDay`` in
web/src/format.ts): "Fri 4 Dec 2026", not "Fri 04 Dec 2026". The site shows the job's
status message and alerts as they are, beside its own dates."""

from __future__ import annotations

from datetime import date


def written(day: date, *, weekday: bool = False) -> str:
    """``day`` as "4 Dec 2026", or with ``weekday`` as "Fri 4 Dec 2026"."""
    text = f"{day.day} {day:%b %Y}"
    return f"{day:%a} {text}" if weekday else text
