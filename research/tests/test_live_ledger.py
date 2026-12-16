import hashlib
import json
import math

import pandas as pd
import pytest

from nvtrack.live import ledger
from nvtrack.live.ledger import GENESIS, Anchor, LedgerBroken
from nvtrack.live.risk import Forecast, Risk

H1, H2, H3 = "1" * 64, "2" * 64, "3" * 64
DECISIONS = pd.to_datetime(
    ["2026-10-23", "2026-10-30", "2026-11-06", "2026-11-13", "2026-11-20", "2026-11-27"]
)
FORECAST = Forecast(
    decided_on=pd.Timestamp("2026-12-11"),
    probability=0.25,
    features={"mom_1m": 0.125, "vol_level": math.nan},
    model_version="y_dd-r97-0123456789ab",
    refit=97,
    valid_until=pd.Timestamp("2027-01-08"),
    reference_difference=2.5e-12,
)
RISK = Risk(
    session=pd.Timestamp("2026-12-11"),
    close_usd=175.5,
    volatility=0.5,
    from_high=-0.125,
    high_usd=200.0,
    high_on=pd.Timestamp("2026-10-29"),
)


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


def test_canonical_json_sorts_keys_and_refuses_nan():
    assert ledger.canonical({"b": 1, "a": [1.5, None, "é"]}) == '{"a":[1.5,null,"é"],"b":1}'
    with pytest.raises(ValueError):
        ledger.canonical({"p": math.nan})


def test_the_first_entry_is_only_the_latest_decision():
    assert ledger.to_record(DECISIONS, [], empty=True) == [day("2026-11-27")]
    assert ledger.to_record([], [], empty=True) == []


def test_later_runs_fill_the_weeks_missed_since_the_first_entry():
    recorded = ["2026-11-06", "2026-11-20"]
    missed = [day("2026-11-13"), day("2026-11-27")]
    assert ledger.to_record(DECISIONS, recorded, empty=False) == missed
    assert ledger.to_record(DECISIONS, [*recorded, *missed], empty=False) == []


def test_decisions_are_taken_once_each_in_order():
    shuffled = [DECISIONS[3], DECISIONS[5], DECISIONS[3], DECISIONS[4]]
    assert ledger.to_record(shuffled, ["2026-11-06"], empty=False) == list(DECISIONS[3:])


def test_without_an_entry_to_follow_only_the_latest_week_is_recorded():
    assert ledger.to_record(DECISIONS, [], empty=False) == [day("2026-11-27")]


def test_an_entry_hashes_what_made_the_forecast():
    row = ledger.entry(FORECAST, None)
    features = {"mom_1m": 0.125, "vol_level": None}
    text = (
        '{"decided_on":"2026-12-11","features":{"mom_1m":0.125,"vol_level":null},'
        '"model_version":"y_dd-r97-0123456789ab"}'
    )
    assert row == {
        "decided_on": "2026-12-11",
        "config": "no-edge",
        "model_version": "y_dd-r97-0123456789ab",
        "target_pct": None,
        "position_pct": None,
        "inputs_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "details": {
            "p_dd": 0.25,
            "features": features,
            "refit": 97,
            "valid_until": "2027-01-08",
            "reference_difference": 2.5e-12,
        },
    }
    # anyone can recompute the hash from the entry itself
    inputs = {k: row[k] for k in ("decided_on", "model_version")}
    inputs["features"] = row["details"]["features"]
    assert ledger.sha256(ledger.canonical(inputs)) == row["inputs_sha256"]
    json.dumps(row, allow_nan=False)  # the database's JSON has no NaN


def test_an_entry_carries_the_risk_numbers_at_the_decision():
    row = ledger.entry(FORECAST, RISK)
    assert row["details"]["risk"] == {
        "session": "2026-12-11",
        "close_usd": 175.5,
        "volatility": 0.5,
        "from_high": -0.125,
        "high_usd": 200.0,
        "high_on": "2026-10-29",
    }
    assert row["inputs_sha256"] == ledger.entry(FORECAST, None)["inputs_sha256"]


def test_the_anchor_survives_a_round_trip(tmp_path):
    path = tmp_path / "anchor.json"
    ledger.write_anchor(path, Anchor(3, H3))
    assert path.read_bytes() == b'{\n  "entries": 3,\n  "head": "' + H3.encode() + b'"\n}\n'
    assert ledger.read_anchor(path) == Anchor(3, H3)


def test_no_anchor_yet(tmp_path):
    assert ledger.read_anchor(tmp_path / "missing.json") is None
    (tmp_path / "empty.json").write_text("\n", encoding="utf-8")
    assert ledger.read_anchor(tmp_path / "empty.json") is None


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        '{"entries": "3", "head": "' + H3 + '"}',
        '{"entries": true, "head": "' + H3 + '"}',
        '{"entries": -1, "head": "' + H3 + '"}',
        '{"entries": 3, "head": "' + H3.upper().replace("3", "A") + '"}',
        '{"entries": 3}',
    ],
)
def test_a_damaged_anchor_stops_the_job(tmp_path, text):
    path = tmp_path / "anchor.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(LedgerBroken):
        ledger.read_anchor(path)


def found(entries: int, head: str, intact: bool = True) -> list[dict]:
    """``ledger_check``'s answer, as PostgREST sends a function's table."""
    return [{"entries": entries, "intact": intact, "head": head}]


def test_the_first_check_anchors_the_chain():
    assert ledger.check(found(0, GENESIS), None, {}) == Anchor(0, GENESIS)
    assert ledger.check(found(2, H2)[0], None, {}) == Anchor(2, H2)


def test_a_grown_chain_with_the_anchored_entry_in_place_passes():
    assert ledger.check(found(3, H3), Anchor(2, H2), {2: H2}) == Anchor(3, H3)
    assert ledger.check(found(2, H2), Anchor(2, H2), {2: H2}) == Anchor(2, H2)
    assert ledger.check(found(1, H1), Anchor(0, GENESIS), {}) == Anchor(1, H1)


def test_a_broken_chain_stops_the_job():
    with pytest.raises(LedgerBroken, match="breaks after entry 1"):
        ledger.check(found(1, H1, intact=False), None, {})


def test_a_shorter_chain_stops_the_job():
    with pytest.raises(LedgerBroken, match="fewer than the 3 anchored"):
        ledger.check(found(2, H2), Anchor(3, H3), {})


@pytest.mark.parametrize("hash_at", [{2: H1}, {}])
def test_a_rewritten_entry_stops_the_job(hash_at):
    with pytest.raises(LedgerBroken, match="isn't the one anchored"):
        ledger.check(found(3, H3), Anchor(2, H2), hash_at)


@pytest.mark.parametrize(
    "result",
    [
        [],
        None,
        [*found(1, H1), *found(2, H2)],
        found(True, H1),
        [{"entries": "1", "intact": True, "head": H1}],
        found(1, "not a hash"),
    ],
)
def test_an_unexpected_answer_stops_the_job(result):
    with pytest.raises(LedgerBroken, match="unexpected"):
        ledger.check(result, None, {})
