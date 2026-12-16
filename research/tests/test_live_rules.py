import numpy as np
import pandas as pd
import pytest

from nvtrack.live import prices, rules
from nvtrack.marketcal import UNIT

DAYS = prices.sessions_through(pd.Timestamp("2026-12-15"))[-20:]  # 17 Nov to 15 Dec 2026
UP_AND_DOWN = [100, 105, 110, 115, 121, 118, 112, 104, 102, 95, 89, 92, 88]
RECOVERY = [90.5, 91, 91.5, 92, 92.5, 93, 93.5]
VALUES = pd.Series(UP_AND_DOWN + RECOVERY, index=DAYS, dtype="float64")
NO_SPLITS = pd.Series([], index=pd.DatetimeIndex([], dtype=f"datetime64[{UNIT}]"), dtype="float64")
SPLIT = pd.Series([2.0], index=DAYS[10:11])  # 2-for-1 from Wed 2 Dec 2026


def lot(**changes) -> rules.Lot:
    row = {
        "id": 1,
        "account": "taxable",
        "bought_on": "2026-11-17",
        "shares": 10,
        "price_usd": 100,
        "stop_loss_pct": 10,
        "trailing_stop_pct": 15,
        "take_profit_pct": 20,
        "sold_on": None,
        "created_at": "2026-11-17T15:00:00+00:00",  # before that day's close
        **changes,
    }
    return rules.Lot.from_row(row)


def key(rule: str, session: int, lot_id: int = 1) -> str:
    return f"rule:{lot_id}:{rule}:{DAYS[session]:%Y-%m-%d}"


def keys(found: list[rules.Crossing]) -> list[str]:
    return [c.key for c in found]


def test_the_test_sessions():
    assert DAYS[0] == pd.Timestamp("2026-11-17") and DAYS[-1] == pd.Timestamp("2026-12-15")
    assert pd.Timestamp("2026-11-26") not in DAYS  # Thanksgiving


def test_a_lot_reads_the_database_s_row():
    found = lot(id=7, account="isa", shares="10.5", trailing_stop_pct=None, sold_on="2026-12-10")
    assert found.id == 7 and found.account == "isa" and found.shares == 10.5
    assert found.bought_on == pd.Timestamp("2026-11-17") and found.price_usd == 100.0
    assert (found.stop_loss_pct, found.trailing_stop_pct, found.take_profit_pct) == (10, None, 20)
    assert found.sold_on == pd.Timestamp("2026-12-10") and not found.open
    assert found.created_at == pd.Timestamp("2026-11-17T15:00:00", tz="UTC")
    with pytest.raises(ValueError, match="UTC offset"):
        lot(created_at="2026-11-17T15:00:00")


def test_each_rule_is_alerted_once_when_a_close_crosses_it():
    found = rules.crossings([lot()], VALUES, NO_SPLITS, DAYS)
    assert keys(found) == [
        key("stop_loss", 10),
        key("stop_loss", 12),
        key("trailing_stop", 8),
        key("take_profit", 4),
    ]
    take_profit = found[3]
    assert (take_profit.close_usd, take_profit.factor) == (121.0, 1.0)
    assert take_profit.level == pytest.approx(120.0) and take_profit.reference == 100.0
    trailing = found[2]
    assert trailing.level == pytest.approx(121 * 0.85) and trailing.reference == 121.0


def test_closes_from_before_you_entered_the_lot_are_not_alerted():
    entered = lot(created_at="2026-12-01T22:00:00+00:00")  # after the close on 1 Dec
    found = rules.crossings([entered], VALUES, NO_SPLITS, DAYS)
    assert keys(found) == [key("stop_loss", 10), key("stop_loss", 12)]


def test_only_open_lots_and_the_sessions_asked_about_are_checked():
    assert rules.crossings([lot(sold_on="2026-12-10")], VALUES, NO_SPLITS, DAYS) == []
    assert rules.crossings([lot(bought_on="2026-12-16")], VALUES, NO_SPLITS, DAYS) == []
    no_rules = lot(stop_loss_pct=None, trailing_stop_pct=None, take_profit_pct=None)
    assert rules.crossings([no_rules], VALUES, NO_SPLITS, DAYS) == []
    recent = rules.crossings([lot()], VALUES, NO_SPLITS, DAYS[10:])
    assert keys(recent) == [key("stop_loss", 10), key("stop_loss", 12)]


def test_the_messages_give_your_rule_and_the_prices():
    found = rules.crossings([lot()], VALUES, NO_SPLITS, DAYS)
    assert found[2].text() == (
        "NVDA: the trailing stop on your lot 1 was crossed at the close on Mon 30 Nov 2026.\n"
        "Close: $102.00. Trailing stop: $102.85, 15% below $121.00, the highest close since "
        "you bought.\n"
        "Lot 1: 10 shares bought 17 Nov 2026 at $100.00, taxable account.\n"
        "This is your own rule, not a model signal."
    )
    assert found[3].text() == (
        "NVDA: the take-profit level on your lot 1 was crossed at the close on Mon 23 Nov 2026.\n"
        "Close: $121.00. Take-profit level: $120.00, 20% above your buy price.\n"
        "Lot 1: 10 shares bought 17 Nov 2026 at $100.00, taxable account.\n"
        "This is your own rule, not a model signal."
    )


def test_a_trailing_stop_no_close_has_raised_counts_from_the_buy_price():
    late = lot(
        id=2,
        account="isa",
        bought_on="2026-12-04",
        shares="2.5",
        stop_loss_pct=None,
        take_profit_pct=None,
        trailing_stop_pct=10,
        created_at="2026-12-04T15:00:00+00:00",
    )
    found = rules.crossings([late], VALUES, NO_SPLITS, DAYS)
    assert keys(found) == [key("trailing_stop", 12, lot_id=2)]
    assert found[0].text() == (
        "NVDA: the trailing stop on your lot 2 was crossed at the close on Fri 4 Dec 2026.\n"
        "Close: $88.00. Trailing stop: $90.00, 10% below your buy price, which no close has "
        "beaten.\n"
        "Lot 2: 2.5 shares bought 4 Dec 2026 at $100.00, ISA.\n"
        "This is your own rule, not a model signal."
    )


def test_a_split_changes_only_how_the_prices_are_shown():
    traded = prices.as_traded(VALUES / 2.0, SPLIT)  # 2-for-1: the closes halve from 2 Dec
    assert traded.iloc[9] == 95.0 and traded.iloc[10] == 44.5
    path = rules.lot_path(lot(), traded, SPLIT)
    assert path["factor"].tolist() == [1.0] * 10 + [2.0] * 10
    assert path["value"].tolist() == VALUES.tolist()
    found = rules.crossings([lot()], traded, SPLIT, DAYS)
    assert keys(found) == keys(rules.crossings([lot()], VALUES, NO_SPLITS, DAYS))
    assert found[0].text() == (
        "NVDA: the stop loss on your lot 1 was crossed at the close on Wed 2 Dec 2026.\n"
        "Close: $44.50. Stop loss: $45.00, 10% below your buy price.\n"
        "Lot 1: 10 shares bought 17 Nov 2026 at $100.00, taxable account; after splits that's "
        "20 shares at $50.00.\n"
        "This is your own rule, not a model signal."
    )


@pytest.mark.parametrize(
    ("shares", "text"),
    [(3.0, "3"), (2.5, "2.5"), (1234.5, "1,234.5"), (0.000001, "0.000001"), (100.0, "100")],
)
def test_shares_are_shown_without_trailing_zeros(shares, text):
    assert rules._shares(shares) == text


# --- events ------------------------------------------------------------------------------------


def zigzag(n: int) -> pd.Series:
    """``n`` closes moving 1% up and down in turn, ending at 100."""
    moves = np.where(np.arange(n - 1) % 2 == 0, 0.01, -0.01)
    level = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(moves)]))
    days = prices.sessions_through(pd.Timestamp("2026-12-14"))[-n:]
    return pd.Series(level / level[-1] * 100.0, index=days)


def test_a_move_beyond_three_typical_moves_is_reported():
    closes = pd.concat([zigzag(99), pd.Series([92.0], index=DAYS[-1:])])
    found = rules.events(closes, NO_SPLITS, closes.index)
    assert [n.key for n in found] == ["event:move:2026-12-15"]
    assert found[0].text == (
        "NVDA fell 8.0% on Tue 15 Dec 2026, 8.3 times its typical daily move over the previous "
        f"63 sessions. {rules.NOT_A_SIGNAL}"
    )
    risen = pd.concat([zigzag(99), pd.Series([112.0], index=DAYS[-1:])])
    assert rules.events(risen, NO_SPLITS, DAYS[-1:])[0].text.startswith("NVDA rose 12.0% on")


def test_a_split_is_not_a_move():
    closes = pd.concat([zigzag(99), pd.Series([92.0], index=DAYS[-1:])])
    split = pd.Series([10.0], index=closes.index[80:81])
    traded = prices.as_traded(closes, split)
    assert traded.iloc[79] == pytest.approx(10 * closes.iloc[79])
    assert [n.key for n in rules.events(traded, split, traded.index)] == ["event:move:2026-12-15"]


def test_moves_need_a_quarter_of_history_and_some_movement():
    # a flat price has a typical move of 0, so no move is reported, however big
    flat = pd.Series(100.0, index=prices.sessions_through(pd.Timestamp("2026-12-15"))[-100:])
    flat.iloc[-1] = 45.0
    falls = [f"event:fall-{cut}:2026-12-15" for cut in (20, 30, 40, 50)]
    assert [n.key for n in rules.events(flat, NO_SPLITS, flat.index)] == falls
    # 39 moves are too few to say what a typical one is
    short = zigzag(40)
    short.iloc[-1] = 79.0
    found = [n.key for n in rules.events(short, NO_SPLITS, short.index)]
    assert found == [f"event:fall-20:{short.index[-1]:%Y-%m-%d}"]


def test_a_fall_from_the_year_s_high_is_reported_once_in_21_sessions():
    days = prices.sessions_through(pd.Timestamp("2026-12-15"))[-240:]
    level = np.full(240, 100.0)
    level[200:] = 85.0
    level[[200, 210, 236]] = 79.0
    closes = pd.Series(level, index=days)
    found = rules.events(closes, NO_SPLITS, days)
    assert [n.key for n in found] == [
        f"event:fall-20:{days[200]:%Y-%m-%d}",
        f"event:fall-20:{days[236]:%Y-%m-%d}",
    ]
    assert days[200] == pd.Timestamp("2026-10-20")  # 39 sessions before 15 Dec, not counting 26 Nov
    assert found[0].text == (
        "NVDA closed 21.0% below its highest close of the past year on "
        f"Tue 20 Oct 2026, past 20%. {rules.NOT_A_SIGNAL}"
    )
    assert rules.events(closes, NO_SPLITS, days[236:237]) == found[1:]
    assert rules.events(closes, NO_SPLITS, [pd.Timestamp("2026-12-19")]) == []


# --- splits --------------------------------------------------------------------------------------


def splits(*pairs: tuple[str, float]) -> pd.Series:
    index = pd.DatetimeIndex([d for d, _ in pairs], dtype=f"datetime64[{UNIT}]")
    return pd.Series([r for _, r in pairs], index=index, dtype="float64")


def test_a_new_split_is_news_and_history_isn_t():
    known = splits(("2021-07-20", 4.0), ("2024-06-10", 10.0), ("2026-12-14", 2.0))
    found = rules.split_notices(known, splits(("2021-07-20", 4.0)), DAYS[10])
    assert [(n.key, n.text) for n in found] == [
        (
            "event:split:2026-12-14",
            "NVDA split 2-for-1 on Mon 14 Dec 2026. Your lots' shares and prices are adjusted "
            "for it automatically.",
        )
    ]
    assert rules.split_notices(known, splits(), DAYS[-1]) == []


def test_a_changed_or_dropped_split_is_reported():
    known = splits(("2024-06-10", 10.0))
    published = splits(("2000-06-27", 2.0), ("2024-06-10", 4.0))
    found = rules.split_notices(known, published, DAYS[10])
    assert [n.key for n in found] == ["data:split-changed:2024-06-10", "data:split-gone:2000-06-27"]
    assert "as 10-for-1, not 4-for-1" in found[0].text
