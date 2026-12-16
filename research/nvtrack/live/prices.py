"""NVDA's closes from every configured source, and the checks that decide which are published
(PLAN.md §8).

Every close here is the close as traded that day. Tiingo and Alpaca report those directly;
Yahoo reports closes adjusted for later splits, and its own split list turns them back.

* **Agreement.** A session is published only when at least two sources have it and their
  closes agree within ``TOLERANCE`` (largest over smallest, minus one). With three sources the
  largest agreeing group wins; the published close is that group's first source in
  ``SOURCES`` order.
* **Big moves.** A move over ``BIG_MOVE`` from the previous published close, after splits, is
  published only if two sources agree on it. Within the last ``RECENT`` sessions a big move
  that a split would explain (a ratio within ``SPLIT_LIKE`` of 1:k or k:1 for k in
  ``SPLIT_RATIOS``) is held back, along with every later session, until a split is recorded or
  the move is accepted by hand (``--accept-move``). Otherwise a split that no source has
  recorded yet would look like a crash and set off your stop losses.
* **Corrections.** Within the last ``RECENT`` sessions a published close follows the sources
  (Tiingo takes corrections until 20:00 New York time). An older close changes only if the
  sources now disagree with it by more than ``TOLERANCE``, and that raises a data alert.
* **Lateness.** A missing close is reported once ``STALE_AFTER`` has passed since it became
  public. The job runs about 1¼ and 3¾ hours after that in winter (an hour later in
  summer), so only the second run reports it.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nvtrack.live.days import written
from nvtrack.marketcal import UNIT, nyse, price_available_at, to_date

TICKER = "NVDA"
FIRST_SESSION = pd.Timestamp("1999-01-22")  # NVDA's first session
ALPACA_START = pd.Timestamp("2016-01-01")  # before Alpaca's SIP history begins
SOURCES = ("tiingo", "yahoo", "alpaca")  # the published close comes from the first that agrees
TOLERANCE = 0.005
BIG_MOVE = 0.20
SPLIT_RATIOS = (1.5, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0)
SPLIT_LIKE = 0.02
RECENT = 10
SAME = 1e-6  # closes closer than this, relatively, are the same number
STALE_AFTER = pd.Timedelta(minutes=195)


@dataclass(frozen=True)
class Fetched:
    """What the sources sent: closes as traded by session, and Yahoo's extras."""

    closes: dict[str, pd.Series]
    splits: pd.Series | None = None  # Yahoo's: ex-date -> shares after per share before
    adjclose: pd.Series | None = None  # Yahoo's close adjusted for splits and dividends
    failures: dict[str, str] = field(default_factory=dict)  # source -> what went wrong


@dataclass(frozen=True)
class Notice:
    """Something a person should hear about. ``key`` makes it a one-off alert."""

    key: str
    text: str


@dataclass(frozen=True)
class Plan:
    """The published closes after this run, and why any session is missing or held."""

    closes: pd.DataFrame  # session -> close_usd, sources (tuple), others (tuple)
    as_of: pd.Timestamp | None  # the latest published session
    expected: pd.Timestamp  # the latest session the sources should have by now
    held: dict[pd.Timestamp, str]  # session -> why it was held back
    missing: dict[pd.Timestamp, str]  # recent sessions that couldn't be published, and why
    notices: list[Notice]

    @property
    def stale(self) -> bool:
        return self.as_of is None or self.as_of < self.expected


# --- sessions --------------------------------------------------------------------------------


def sessions_through(last: pd.Timestamp, first: pd.Timestamp = FIRST_SESSION) -> pd.DatetimeIndex:
    days = nyse().sessions.as_unit(UNIT)
    return days[(days >= first) & (days <= last)]


def expected_session(now: pd.Timestamp) -> pd.Timestamp:
    """The latest session whose close counts as public at ``now`` (its close + 30 minutes)."""
    days = sessions_through(to_date(now))
    if len(days) == 0:
        raise ValueError("no NYSE session yet")
    available = price_available_at(days[-2:]) <= now
    return days[-1] if available[-1] else days[-2]


def recent_sessions(expected: pd.Timestamp) -> pd.DatetimeIndex:
    return sessions_through(expected)[-RECENT:]


# --- splits ----------------------------------------------------------------------------------


def yahoo_splits(frame: pd.DataFrame) -> pd.Series:
    """Yahoo's split events as ex-date -> ratio (shares after per share before)."""
    ratio = frame["numerator"].to_numpy(dtype="float64") / frame["denominator"].to_numpy(
        dtype="float64"
    )
    index = pd.DatetimeIndex(frame["date"]).as_unit(UNIT)
    splits = pd.Series(ratio, index=index, name="ratio", dtype="float64")
    if not (np.isfinite(ratio).all() and (ratio > 0).all()):
        raise ValueError("Yahoo sent a split with an unusable ratio")
    if not splits.index.is_unique:
        raise ValueError("Yahoo sent two splits on one day")
    return splits.sort_index()


def splits_after(splits: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """For each date, the product of the ratios of the splits after it."""
    ordered = splits.sort_index()
    ratios = ordered.to_numpy(dtype="float64")
    # suffix[i] is the product of ratios[i:], so the splits after a date start at
    # searchsorted(..., side="right")
    suffix = np.append(np.cumprod(ratios[::-1])[::-1], 1.0)
    positions = ordered.index.searchsorted(pd.DatetimeIndex(dates), side="right")
    return suffix[positions]


def splits_between(splits: pd.Series, after: pd.Timestamp, through: pd.Timestamp) -> float:
    """The product of the ratios of the splits with after < ex-date <= through."""
    chosen = splits[(splits.index > after) & (splits.index <= through)]
    return float(np.prod(chosen.to_numpy(dtype="float64"))) if len(chosen) else 1.0


def as_traded(adjusted: pd.Series, splits: pd.Series) -> pd.Series:
    """Closes adjusted for later splits, turned back into closes as traded."""
    return adjusted * splits_after(splits, pd.DatetimeIndex(adjusted.index))


def adjusted(closes: pd.Series, splits: pd.Series) -> pd.Series:
    """Closes as traded, in today's shares: each divided by the ratios of the splits after it."""
    return closes.astype("float64") / splits_after(splits, pd.DatetimeIndex(closes.index))


def merge_splits(published: pd.Series, known: pd.Series | None) -> pd.Series:
    """The splits to use: the database's list, with Yahoo's ratio wherever Yahoo lists a
    split (``known``; None when Yahoo failed). A split Yahoo stops listing is kept."""
    merged = published if known is None else known.combine_first(published)
    index = pd.DatetimeIndex(merged.index).as_unit(UNIT)
    return pd.Series(merged.to_numpy(dtype="float64"), index=index, name="ratio").sort_index()


# --- fetching --------------------------------------------------------------------------------


def _keep_public(closes: pd.Series, now: pd.Timestamp) -> pd.Series:
    """Sessions only, each public by ``now``, rounded to the micro-dollar."""
    closes = closes.dropna()
    closes = closes[closes > 0]
    days = nyse().sessions.as_unit(UNIT)
    closes = closes[pd.DatetimeIndex(closes.index).isin(days)]
    if len(closes):
        closes = closes[price_available_at(pd.DatetimeIndex(closes.index)) <= now]
    return closes.round(6).astype("float64")


def fetch(
    fetchers: Mapping[str, Callable[[], object]],
    now: pd.Timestamp,
) -> Fetched:
    """Call each configured source; one that fails is recorded and the others go on.

    ``fetchers`` maps a source name to a function returning a ``pd.Series`` of closes as
    traded, except for ``yahoo``, whose function returns its ``ChartData``.
    """
    closes: dict[str, pd.Series] = {}
    failures: dict[str, str] = {}
    splits = adjclose = None
    for name in SOURCES:
        if name not in fetchers:
            continue
        try:
            result = fetchers[name]()
            if name == "yahoo":
                bars = result.bars  # type: ignore[attr-defined]
                found = yahoo_splits(result.splits)  # type: ignore[attr-defined]
                index = pd.DatetimeIndex(bars["date"]).as_unit(UNIT)
                adjusted = pd.Series(bars["close"].to_numpy(dtype="float64"), index=index)
                total = pd.Series(bars["adjclose"].to_numpy(dtype="float64"), index=index)
                closes[name] = _keep_public(as_traded(adjusted, found), now)
                adjclose = total.loc[closes[name].index]
                splits = found
            else:
                closes[name] = _keep_public(result, now)  # type: ignore[arg-type]
        except Exception as error:  # a failing source must not stop the others
            failures[name] = f"{type(error).__name__}: {error}"[:300]
    return Fetched(closes, splits, adjclose, failures)


# --- agreement -------------------------------------------------------------------------------


def agree(values: Mapping[str, float]) -> tuple[float, tuple[str, ...]] | None:
    """The close of the largest group of at least two sources whose closes agree within
    TOLERANCE, ties going to the group that comes first in SOURCES order."""
    names = [name for name in SOURCES if name in values and math.isfinite(values[name])]
    for size in range(len(names), 1, -1):
        for group in itertools.combinations(names, size):
            closes = [values[name] for name in group]
            if max(closes) / min(closes) - 1.0 <= TOLERANCE:
                return values[group[0]], group
    return None


def spread(values: Mapping[str, float]) -> float:
    closes = [v for v in values.values() if math.isfinite(v)]
    return max(closes) / min(closes) - 1.0 if len(closes) > 1 else 0.0


def split_like(move: float) -> bool:
    """True if a k:1 or 1:k split (k in SPLIT_RATIOS) would explain the move."""
    ratio = 1.0 + move
    return any(
        abs(ratio * k - 1.0) <= SPLIT_LIKE or abs(ratio / k - 1.0) <= SPLIT_LIKE
        for k in SPLIT_RATIOS
    )


def _day(t: pd.Timestamp) -> str:
    return written(t, weekday=True)


def _names(sources: Iterable[str]) -> str:
    names = [s.capitalize() for s in sources]
    return " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + " and " + names[-1]


def _same(a: tuple[float, tuple[str, ...]], b: tuple[float, tuple[str, ...]]) -> bool:
    return abs(a[0] / b[0] - 1.0) <= SAME and a[1] == b[1]


def plan(
    fetched: Fetched,
    published: pd.DataFrame,
    splits: pd.Series,
    now: pd.Timestamp,
    accepted_moves: Iterable[pd.Timestamp] = (),
) -> Plan:
    """Decide the published closes after this run.

    ``published`` holds the closes already published (session -> close_usd, sources) and
    ``splits`` every split known (ex-date -> ratio). Published sessions are never removed.
    """
    expected = expected_session(now)
    recent = recent_sessions(expected)
    accepted = {to_date(t) for t in accepted_moves}
    by_session: dict[pd.Timestamp, dict[str, float]] = {}
    for name, series in fetched.closes.items():
        for t, value in series.items():
            by_session.setdefault(pd.Timestamp(t), {})[name] = float(value)
    old = {
        pd.Timestamp(t): (float(row.close_usd), tuple(row.sources))
        for t, row in published.iterrows()
    }

    rows: dict[pd.Timestamp, tuple[float, tuple[str, ...], tuple[str, ...]]] = {}
    held: dict[pd.Timestamp, str] = {}
    missing: dict[pd.Timestamp, str] = {}
    notices: list[Notice] = []
    previous: tuple[pd.Timestamp, float] | None = None
    blocked: str | None = None  # why every new session from a held one on waits

    for t in sorted(set(by_session) | set(old) | set(recent)):
        if t > expected:
            continue
        values = by_session.get(t, {})
        found = agree(values)
        is_recent = t >= recent[0]
        others = () if found is None else tuple(n for n in values if n not in found[1])
        if t in old:
            close, sources = old[t]
            if found is not None and is_recent and not _same(found, old[t]):
                close, sources = found  # a correction, or another pair of sources agreeing
            elif found is not None and not is_recent and abs(found[0] / close - 1) > TOLERANCE:
                notices.append(
                    Notice(
                        f"data:changed:{t:%Y-%m-%d}",
                        f"The sources now give NVDA's close on {_day(t)} as "
                        f"{found[0]:.4f} ({_names(found[1])}), not the published {close:.4f}. "
                        "The published close was replaced.",
                    )
                )
                close, sources = found
            rows[t] = (close, sources, others)
            previous = (t, close)
            continue
        if found is None:
            if is_recent:
                if not values:
                    missing[t] = "no source has it yet"
                elif len(values) == 1:
                    missing[t] = f"only {_names(values)} has it"
                else:
                    missing[t] = (
                        f"the sources disagree by {spread(values):.2%} "
                        f"({_names(values)}), more than {TOLERANCE:.1%}"
                    )
            continue
        close, sources = found
        if blocked is not None:
            held[t] = blocked
            continue
        if previous is not None and is_recent and t not in accepted:
            move = close * splits_between(splits, previous[0], t) / previous[1] - 1.0
            if abs(move) > BIG_MOVE and split_like(move):
                blocked = (
                    f"NVDA's close on {_day(t)} is {move:+.1%} from the previous published "
                    "close, about what a share split would do, but no split explains it. "
                    "Waiting for the split to be recorded"
                )
                held[t] = blocked
                continue
        rows[t] = (close, sources, others)
        previous = (t, close)

    order = sorted(rows)
    frame = pd.DataFrame(
        {
            "close_usd": [rows[t][0] for t in order],
            "sources": [rows[t][1] for t in order],
            "others": [rows[t][2] for t in order],
        },
        index=pd.DatetimeIndex(order, dtype=f"datetime64[{UNIT}]"),
    )
    as_of = frame.index[-1] if len(frame) else None
    waiting = {**missing, **held}
    if expected in waiting and now >= price_available_at(expected) + STALE_AFTER:
        notices.append(
            Notice(
                f"data:stale:{expected:%Y-%m-%d}",
                f"NVDA's close on {_day(expected)} isn't confirmed yet: {waiting[expected]}. "
                "Nothing new is published until it is.",
            )
        )
    if as_of is not None and as_of == expected and frame["others"].iloc[-1]:
        notices.append(
            Notice(
                f"data:disagree:{as_of:%Y-%m-%d}",
                f"{_names(frame['others'].iloc[-1])} disagreed with "
                f"{_names(frame['sources'].iloc[-1])} on NVDA's close on {_day(as_of)}; "
                "the close they agree on was published.",
            )
        )
    return Plan(frame, as_of, expected, held, missing, notices)
