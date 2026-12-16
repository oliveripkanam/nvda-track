"""Your own rules on each lot (PLAN.md §6.4), and the market events the daily job reports.

Rules are yours, not the model's: a stop loss and a take-profit level, both relative to your
buy price, and a trailing stop relative to the highest close since you bought (or the buy
price, if higher). They are checked on closing prices only. A rule is crossed when it holds at
a close but didn't at the close before. Crossings at closes from before you entered the lot
are not alerted, so neither is a rule that already held then; the website shows it.

Shares and prices are as you bought them. A split since then turns each share you bought into
``ratio`` shares, so the lot's value per share as bought is the close times the product of
those ratios. Messages give prices in today's shares. Sold lots are left alone.

Events are about NVDA itself: a daily move beyond ``SIGMAS`` times the typical daily move of
the previous ``VOL_SESSIONS`` sessions (the root mean square of their log returns), a fall
from the highest close of the past year past one of ``DRAWDOWN_LEVELS`` (once in any
``QUIET`` sessions), and a new split.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from nvtrack.live.days import written
from nvtrack.live.prices import Notice, adjusted, splits_after
from nvtrack.marketcal import session_close_utc, to_date

RULES = {
    "stop_loss": "stop loss",
    "trailing_stop": "trailing stop",
    "take_profit": "take-profit level",
}
ACCOUNTS = {"taxable": "taxable account", "isa": "ISA", "pension": "pension"}
SIGMAS = 3.0
VOL_SESSIONS = 63
YEAR_SESSIONS = 252
DRAWDOWN_LEVELS = (0.20, 0.30, 0.40, 0.50)
QUIET = 21  # sessions in which a fall past the same level isn't reported again
NOT_A_SIGNAL = "This is information, not a signal: no buy-or-sell rule passed the tests."
# the lot columns the daily job reads
LOT_COLUMNS = (
    "id",
    "account",
    "bought_on",
    "shares",
    "price_usd",
    "stop_loss_pct",
    "trailing_stop_pct",
    "take_profit_pct",
    "sold_on",
    "created_at",
)


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError(f"expected a time with its UTC offset, got {value!r}")
    return stamp.tz_convert("UTC")


def _day(t: pd.Timestamp) -> str:
    return written(t, weekday=True)


def _shares(x: float) -> str:
    """A number of shares: up to six decimals, without trailing zeros."""
    return f"{x:,.6f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class Lot:
    id: int
    account: str
    bought_on: pd.Timestamp
    shares: float  # as bought
    price_usd: float  # per share as bought
    stop_loss_pct: float | None
    trailing_stop_pct: float | None
    take_profit_pct: float | None
    sold_on: pd.Timestamp | None
    created_at: pd.Timestamp  # when you entered it (UTC)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Lot:
        """A lot as the database's REST API returns it (the columns in ``LOT_COLUMNS``)."""
        sold_on = row.get("sold_on")
        return cls(
            id=int(row["id"]),
            account=str(row["account"]),
            bought_on=to_date(row["bought_on"]),
            shares=float(row["shares"]),
            price_usd=float(row["price_usd"]),
            stop_loss_pct=_number(row.get("stop_loss_pct")),
            trailing_stop_pct=_number(row.get("trailing_stop_pct")),
            take_profit_pct=_number(row.get("take_profit_pct")),
            sold_on=None if sold_on is None else to_date(sold_on),
            created_at=_utc(row["created_at"]),
        )

    @property
    def open(self) -> bool:
        return self.sold_on is None


def split_factor(splits: pd.Series, bought_on: pd.Timestamp, dates: pd.DatetimeIndex) -> np.ndarray:
    """For each date on or after ``bought_on``, how many shares each share bought then had
    become: the product of the ratios of the splits after ``bought_on``, up to the date."""
    after_buying = splits_after(splits, pd.DatetimeIndex([bought_on]))[0]
    return after_buying / splits_after(splits, pd.DatetimeIndex(dates))


def lot_path(lot: Lot, closes: pd.Series, splits: pd.Series) -> pd.DataFrame:
    """From the day the lot was bought, at each published close: the close as traded
    (``close``), the shares each share bought had become (``factor``) and the value per
    share as bought (``value``)."""
    held = closes[closes.index >= lot.bought_on].astype("float64")
    factor = split_factor(splits, lot.bought_on, pd.DatetimeIndex(held.index))
    return pd.DataFrame({"close": held, "factor": factor, "value": held * factor})


@dataclass(frozen=True)
class RuleState:
    reference: pd.Series  # the price the percentage is taken from, per share as bought
    level: pd.Series  # the rule's price, per share as bought
    holds: pd.Series  # whether the close is at the level or past it


def rule_states(lot: Lot, value: pd.Series) -> dict[str, RuleState]:
    """Each rule the lot has, at every close of its path (``lot_path(...)["value"]``)."""
    buy = pd.Series(lot.price_usd, index=value.index, dtype="float64")
    states = {}
    if lot.stop_loss_pct is not None:
        level = buy * (1 - lot.stop_loss_pct / 100)
        states["stop_loss"] = RuleState(buy, level, value <= level)
    if lot.trailing_stop_pct is not None:
        peak = np.maximum(value.cummax(), buy)
        level = peak * (1 - lot.trailing_stop_pct / 100)
        states["trailing_stop"] = RuleState(peak, level, value <= level)
    if lot.take_profit_pct is not None:
        level = buy * (1 + lot.take_profit_pct / 100)
        states["take_profit"] = RuleState(buy, level, value >= level)
    return states


@dataclass(frozen=True)
class Crossing:
    lot: Lot
    rule: str
    session: pd.Timestamp
    close_usd: float  # as traded
    factor: float  # the shares each share bought had become by then
    level: float  # per share as bought
    reference: float  # per share as bought

    @property
    def key(self) -> str:
        return f"rule:{self.lot.id}:{self.rule}:{self.session:%Y-%m-%d}"

    def text(self) -> str:
        lot, factor, name = self.lot, self.factor, RULES[self.rule]
        if self.rule == "stop_loss":
            how = f"{lot.stop_loss_pct:g}% below your buy price"
        elif self.rule == "take_profit":
            how = f"{lot.take_profit_pct:g}% above your buy price"
        elif math.isclose(self.reference, lot.price_usd, rel_tol=1e-12):
            how = f"{lot.trailing_stop_pct:g}% below your buy price, which no close has beaten"
        else:
            how = (
                f"{lot.trailing_stop_pct:g}% below ${self.reference / factor:,.2f}, "
                "the highest close since you bought"
            )
        bought = (
            f"Lot {lot.id}: {_shares(lot.shares)} shares bought {written(lot.bought_on)} at "
            f"${lot.price_usd:,.2f}, {ACCOUNTS.get(lot.account, lot.account)}"
        )
        if not math.isclose(factor, 1.0, rel_tol=1e-12):
            bought += (
                f"; after splits that's {_shares(lot.shares * factor)} shares at "
                f"${lot.price_usd / factor:,.2f}"
            )
        return (
            f"NVDA: the {name} on your lot {lot.id} was crossed at the close on "
            f"{_day(self.session)}.\n"
            f"Close: ${self.close_usd:,.2f}. {name.capitalize()}: "
            f"${self.level / factor:,.2f}, {how}.\n"
            f"{bought}.\n"
            "This is your own rule, not a model signal."
        )


def crossings(
    lots: Iterable[Lot],
    closes: pd.Series,
    splits: pd.Series,
    sessions: Iterable[pd.Timestamp],
) -> list[Crossing]:
    """Every rule crossed at one of ``sessions`` on an open lot, at a close that came after
    you entered the lot. ``closes`` are the published closes as traded, in session order."""
    sessions = [to_date(t) for t in sessions]
    found = []
    for lot in lots:
        if not lot.open:
            continue
        path = lot_path(lot, closes, splits)
        if path.empty:
            continue
        closed_at = pd.DatetimeIndex(session_close_utc(pd.DatetimeIndex(path.index)))
        entered = pd.Series(closed_at > lot.created_at, index=path.index)
        for rule, state in rule_states(lot, path["value"]).items():
            before = state.holds.shift(1, fill_value=False).astype(bool)
            crossed = state.holds & ~before & entered
            for t in sessions:
                if t in crossed.index and bool(crossed.loc[t]):
                    found.append(
                        Crossing(
                            lot=lot,
                            rule=rule,
                            session=t,
                            close_usd=float(path.at[t, "close"]),
                            factor=float(path.at[t, "factor"]),
                            level=float(state.level.loc[t]),
                            reference=float(state.reference.loc[t]),
                        )
                    )
    return found


# --- events ------------------------------------------------------------------------------------


def events(closes: pd.Series, splits: pd.Series, sessions: Iterable[pd.Timestamp]) -> list[Notice]:
    """Big daily moves and falls from the year's high, at those of ``sessions`` that are
    published. ``closes`` are every published close as traded, in session order."""
    level = adjusted(closes, splits)
    moves = np.log(level).diff()
    typical = np.sqrt((moves**2).rolling(VOL_SESSIONS, min_periods=VOL_SESSIONS).mean().shift(1))
    fall = level / level.rolling(YEAR_SESSIONS, min_periods=1).max() - 1.0
    notices = []
    for t in (to_date(t) for t in sessions):
        if t not in level.index:
            continue
        i = level.index.get_loc(t)
        if i == 0:
            continue
        move, usual = float(moves.iloc[i]), float(typical.iloc[i])
        if math.isfinite(usual) and usual > 0 and abs(move) > SIGMAS * usual:
            change = math.expm1(move)
            notices.append(
                Notice(
                    f"event:move:{t:%Y-%m-%d}",
                    f"NVDA {'rose' if change > 0 else 'fell'} {abs(change):.1%} on {_day(t)}, "
                    f"{abs(move) / usual:.1f} times its typical daily move over the previous "
                    f"{VOL_SESSIONS} sessions. {NOT_A_SIGNAL}",
                )
            )
        now = float(fall.iloc[i])
        before = float(fall.iloc[max(0, i - QUIET) : i].min())
        for cut in DRAWDOWN_LEVELS:
            if now <= -cut < before:
                notices.append(
                    Notice(
                        f"event:fall-{round(cut * 100)}:{t:%Y-%m-%d}",
                        f"NVDA closed {abs(now):.1%} below its highest close of the past year "
                        f"on {_day(t)}, past {cut:.0%}. {NOT_A_SIGNAL}",
                    )
                )
    return notices


def split_notices(known: pd.Series, published: pd.Series, since: pd.Timestamp) -> list[Notice]:
    """What changed between Yahoo's split list (``known``) and the database's (``published``).
    A new split before ``since`` is history being loaded, not news."""
    notices = []
    for date, ratio in known.sort_index().items():
        t = to_date(date)
        if t not in published.index:
            if t >= since:
                notices.append(
                    Notice(
                        f"event:split:{t:%Y-%m-%d}",
                        f"NVDA split {float(ratio):g}-for-1 on {_day(t)}. Your lots' shares and "
                        "prices are adjusted for it automatically.",
                    )
                )
        elif not math.isclose(float(published.loc[t]), float(ratio), rel_tol=1e-12):
            notices.append(
                Notice(
                    f"data:split-changed:{t:%Y-%m-%d}",
                    f"Yahoo now gives NVDA's split on {_day(t)} as {float(ratio):g}-for-1, not "
                    f"{float(published.loc[t]):g}-for-1. The new ratio is used.",
                )
            )
    for t in published.index.difference(known.index):
        notices.append(
            Notice(
                f"data:split-gone:{to_date(t):%Y-%m-%d}",
                f"Yahoo no longer lists NVDA's split on {_day(to_date(t))}; it is kept.",
            )
        )
    return notices
