import math

import numpy as np
import pandas as pd
import pytest

from nvtrack.connectors.yahoo import ChartData
from nvtrack.live import prices
from nvtrack.marketcal import UNIT

ALL = ("tiingo", "yahoo", "alpaca")
NO_SPLITS = pd.Series([], index=pd.DatetimeIndex([], dtype=f"datetime64[{UNIT}]"), dtype="float64")
NOTHING = pd.DataFrame(
    {"close_usd": pd.Series([], dtype="float64"), "sources": pd.Series([], dtype=object)},
    index=pd.DatetimeIndex([], dtype=f"datetime64[{UNIT}]"),
)


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text).as_unit(UNIT)


def dates(*texts: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(list(texts)).as_unit(UNIT)


def sessions(last: str, n: int) -> pd.DatetimeIndex:
    """The ``n`` NYSE sessions up to ``last``."""
    return prices.sessions_through(day(last))[-n:]


def flat(index: pd.DatetimeIndex, value: float) -> pd.Series:
    return pd.Series(np.full(len(index), value), index=index)


def published(closes: pd.Series, sources: tuple[str, ...] = ALL) -> pd.DataFrame:
    return pd.DataFrame(
        {"close_usd": closes.to_numpy(), "sources": [sources] * len(closes)}, index=closes.index
    )


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2026-12-15 21:29", "2026-12-14"),  # 16:29 in New York: the close isn't public yet
        ("2026-12-15 21:30", "2026-12-15"),  # 30 minutes after the close
        ("2026-12-19 12:00", "2026-12-18"),  # a Saturday
        ("2026-11-27 18:29", "2026-11-25"),  # the day after Thanksgiving closes at 13:00
        ("2026-11-27 18:30", "2026-11-27"),
    ],
)
def test_the_expected_session_is_the_latest_public_close(now, expected):
    assert prices.expected_session(utc(now)) == day(expected)


def test_splits_turn_closes_as_traded_into_today_s_shares_and_back():
    splits = pd.Series([4.0, 10.0], index=dates("2021-07-20", "2024-06-10"))
    when = dates("2021-07-19", "2021-07-20", "2024-06-07", "2024-06-10")
    assert prices.splits_after(splits, when).tolist() == [40.0, 10.0, 10.0, 1.0]
    assert prices.splits_between(splits, day("2021-07-19"), day("2024-06-10")) == 40.0
    assert prices.splits_between(splits, day("2021-07-20"), day("2024-06-07")) == 1.0
    traded = pd.Series([800.0, 200.0, 1200.0, 121.0], index=when)
    assert prices.adjusted(traded, splits).tolist() == [20.0, 20.0, 120.0, 121.0]
    assert prices.as_traded(prices.adjusted(traded, splits), splits).tolist() == traded.tolist()


def test_yahoo_s_ratios_win_and_a_split_it_drops_is_kept():
    database = pd.Series([2.0, 2.0], index=dates("2000-06-27", "2021-07-20"))
    yahoo = pd.Series([4.0, 10.0], index=dates("2021-07-20", "2024-06-10"))
    merged = prices.merge_splits(database, yahoo)
    assert list(merged.index) == list(dates("2000-06-27", "2021-07-20", "2024-06-10"))
    assert merged.tolist() == [2.0, 4.0, 10.0]
    assert prices.merge_splits(database, None).tolist() == [2.0, 2.0]


def test_the_largest_group_of_agreeing_sources_wins():
    assert prices.agree({"tiingo": 100.0, "yahoo": 100.2, "alpaca": 100.4}) == (100.0, ALL)
    split = {"tiingo": 100.0, "yahoo": 101.0, "alpaca": 101.2}
    assert prices.agree(split) == (101.0, ("yahoo", "alpaca"))
    assert prices.agree({"alpaca": 100.0, "tiingo": 100.1}) == (100.1, ("tiingo", "alpaca"))
    assert prices.agree({"tiingo": 100.0, "yahoo": 110.0}) is None
    assert prices.agree({"tiingo": 100.0}) is None
    assert prices.agree({"tiingo": 100.0, "yahoo": math.nan}) is None


@pytest.mark.parametrize(
    ("move", "like"),
    [
        (-0.5, True),  # 2 for 1
        (-0.75, True),  # 4 for 1
        (-0.9, True),  # 10 for 1
        (-1 / 3, True),  # 3 for 2
        (1.0, True),  # 1 for 2
        (-0.505, True),
        (-0.25, False),
        (-0.45, False),
        (0.25, False),
    ],
)
def test_moves_a_split_would_explain(move, like):
    assert prices.split_like(move) is like


def test_fetch_turns_yahoo_back_into_closes_as_traded_and_survives_a_failed_source():
    index = sessions("2026-12-15", 5)  # 9 to 15 Dec
    level = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=index)
    splits = pd.Series([2.0], index=dates("2026-12-11"))
    traded = prices.as_traded(level, splits)
    bars = pd.DataFrame(
        {"date": index, "close": level.to_numpy(), "adjclose": level.to_numpy() * 0.99}
    )
    split_events = pd.DataFrame(
        {"date": dates("2026-12-11"), "numerator": [2.0], "denominator": [1.0]}
    )

    def broken() -> pd.Series:
        raise RuntimeError("down")

    fetched = prices.fetch(
        {
            "yahoo": lambda: ChartData(bars, pd.DataFrame(), split_events),
            "tiingo": lambda: traded,
            "alpaca": broken,
        },
        utc("2026-12-15 21:00"),  # 16:00 in New York: the 15th's close isn't public yet
    )
    assert fetched.closes["yahoo"].tolist() == [200.0, 202.0, 102.0, 103.0]
    assert fetched.closes["tiingo"].tolist() == [200.0, 202.0, 102.0, 103.0]
    assert fetched.splits.tolist() == [2.0]
    assert fetched.adjclose.to_numpy() == pytest.approx([99.0, 99.99, 100.98, 101.97])
    assert fetched.failures == {"alpaca": "RuntimeError: down"}


def test_a_close_is_published_when_two_sources_agree():
    index = sessions("2026-12-15", 30)
    closes = flat(index, 100.0)
    fetched = prices.Fetched({"tiingo": closes, "yahoo": closes * 1.001, "alpaca": closes})
    plan = prices.plan(fetched, NOTHING, NO_SPLITS, utc("2026-12-15 23:00"))
    assert plan.as_of == day("2026-12-15") and not plan.stale
    assert len(plan.closes) == 30 and plan.closes["sources"].iloc[-1] == ALL
    assert plan.closes["close_usd"].iloc[-1] == 100.0
    assert plan.notices == [] and plan.held == {} and plan.missing == {}


def test_a_close_without_two_agreeing_sources_waits_and_is_reported_late():
    index = sessions("2026-12-15", 30)
    closes = flat(index, 100.0)
    tiingo = closes.copy()
    tiingo.iloc[-1] = 101.0
    fetched = prices.Fetched({"tiingo": tiingo, "yahoo": closes})
    early = prices.plan(fetched, NOTHING, NO_SPLITS, utc("2026-12-15 23:00"))
    assert early.as_of == day("2026-12-14") and early.stale
    assert "disagree by 1.00% (Tiingo and Yahoo)" in early.missing[day("2026-12-15")]
    assert early.notices == []  # the second evening run reports it
    late = prices.plan(fetched, NOTHING, NO_SPLITS, utc("2026-12-16 01:00"))
    assert [n.key for n in late.notices] == ["data:stale:2026-12-15"]


def test_a_move_a_split_would_explain_waits_for_the_split():
    index = sessions("2026-12-15", 30)
    level = flat(index, 100.0)
    halved = level.where(index < day("2026-12-11"), 50.0)
    fetched = prices.Fetched({"tiingo": halved, "yahoo": halved})
    before = published(level[index < day("2026-12-11")], ("tiingo", "yahoo"))
    now = utc("2026-12-16 01:00")
    held = prices.plan(fetched, before, NO_SPLITS, now)
    assert held.as_of == day("2026-12-10")
    assert sorted(held.held) == list(dates("2026-12-11", "2026-12-14", "2026-12-15"))
    assert [n.key for n in held.notices] == ["data:stale:2026-12-15"]
    assert "share split" in held.notices[0].text
    split = pd.Series([2.0], index=dates("2026-12-11"))
    recorded = prices.plan(fetched, before, split, now)
    assert recorded.as_of == day("2026-12-15") and recorded.held == {}
    accepted = prices.plan(fetched, before, NO_SPLITS, now, [day("2026-12-11")])
    assert accepted.as_of == day("2026-12-15") and accepted.held == {}


def test_recent_closes_follow_corrections_and_older_ones_only_big_changes():
    index = sessions("2026-12-15", 40)
    old_far, old_near = index[5], index[6]  # well before the last 10 sessions
    now_values = flat(index, 100.0)
    now_values[day("2026-12-15")] = 100.3  # recent: a correction within the tolerance
    now_values[old_far] = 101.0  # older, 1% away: replaced, with a notice
    now_values[old_near] = 100.3  # older, 0.3% away: kept
    fetched = prices.Fetched({name: now_values for name in ALL})
    plan = prices.plan(fetched, published(flat(index, 100.0)), NO_SPLITS, utc("2026-12-15 23:00"))
    got = plan.closes["close_usd"]
    assert got[day("2026-12-15")] == 100.3
    assert got[old_far] == 101.0 and got[old_near] == 100.0
    assert [n.key for n in plan.notices] == [f"data:changed:{old_far:%Y-%m-%d}"]


def test_a_source_that_disagrees_on_the_latest_close_is_reported():
    index = sessions("2026-12-15", 30)
    closes = flat(index, 100.0)
    alpaca = closes.copy()
    alpaca.iloc[-1] = 102.0
    fetched = prices.Fetched({"tiingo": closes, "yahoo": closes, "alpaca": alpaca})
    plan = prices.plan(fetched, NOTHING, NO_SPLITS, utc("2026-12-15 23:00"))
    assert plan.closes["sources"].iloc[-1] == ("tiingo", "yahoo")
    assert plan.closes["others"].iloc[-1] == ("alpaca",)
    assert [n.key for n in plan.notices] == ["data:disagree:2026-12-15"]
