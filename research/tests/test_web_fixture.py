"""The website (web/src/market.ts) and the daily job must give every rule the same level, or
the site would show a rule as crossed when no alert came. Both check the cases in
web/tests/fixtures/rules.json: this test the daily job's side, web/tests/market.test.ts the
site's."""

import json
from pathlib import Path

import pandas as pd
import pytest

from nvtrack.live import rules
from nvtrack.live.prices import adjusted
from nvtrack.marketcal import UNIT

FIXTURE = Path(__file__).resolve().parents[2] / "web" / "tests" / "fixtures" / "rules.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))


def closes() -> pd.Series:
    days = [day for day, _ in CASES["closes"]]
    values = [float(value) for _, value in CASES["closes"]]
    return pd.Series(values, index=pd.DatetimeIndex(days).as_unit(UNIT), dtype="float64")


def splits() -> pd.Series:
    rows = CASES["splits"]
    index = pd.DatetimeIndex([r["ex_date"] for r in rows]).as_unit(UNIT)
    return pd.Series([float(r["ratio"]) for r in rows], index=index, dtype="float64")


def test_closes_are_adjusted_alike():
    assert adjusted(closes(), splits()).to_numpy() == pytest.approx(CASES["adjusted"], rel=1e-12)


@pytest.mark.parametrize("case", CASES["lots"], ids=lambda c: f"lot {c['lot']['id']}")
def test_rules_are_checked_alike(case):
    row = {
        **case["lot"],
        "account": "taxable",
        "sold_on": None,
        "created_at": "2024-01-01T00:00:00+00:00",
    }
    lot = rules.Lot.from_row(row)
    path = rules.lot_path(lot, closes(), splits())
    expected = case["expected"]
    if expected is None:
        assert path.empty
        return
    assert path["factor"].iloc[-1] == pytest.approx(expected["factor"], rel=1e-12)
    assert path["value"].iloc[-1] == pytest.approx(expected["value"], rel=1e-12)
    assert max(path["value"].max(), lot.price_usd) == pytest.approx(expected["peak"], rel=1e-12)
    states = rules.rule_states(lot, path["value"])
    assert sorted(states) == sorted(expected["rules"])
    for name, state in states.items():
        want = expected["rules"][name]
        assert state.level.iloc[-1] == pytest.approx(want["level"], rel=1e-12)
        assert bool(state.holds.iloc[-1]) is want["holds"]
