import dataclasses
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nvtrack.features import DISPLAY_FEATURES, P_FEATURES
from nvtrack.live import prices, risk
from nvtrack.live.model import DisplayModel, ModelRefused
from nvtrack.marketcal import UNIT
from nvtrack.schedule import weekly_decisions

ROOT = Path(__file__).resolve().parents[2]
NAMES = (*P_FEATURES, *DISPLAY_FEATURES)
NO_SPLITS = pd.Series([], index=pd.DatetimeIndex([], dtype=f"datetime64[{UNIT}]"), dtype="float64")
REFERENCE_DAYS = pd.to_datetime(["2026-11-13", "2026-11-20", "2026-11-27", "2026-12-04"])


def sessions(n: int, last: str = "2026-12-15") -> pd.DatetimeIndex:
    return prices.sessions_through(pd.Timestamp(last))[-n:]


def random_walk(n: int, seed: int = 3) -> pd.Series:
    """``n`` adjusted closes, as Yahoo's would be, to the close on 15 Dec 2026."""
    moves = np.random.default_rng(seed).normal(0.0005, 0.02, n - 1)
    return pd.Series(100.0 * np.cumprod(np.concatenate([[1.0], 1.0 + moves])), index=sessions(n))


ADJCLOSE = random_walk(400)


def model(**changes) -> DisplayModel:
    k = len(NAMES)
    base = DisplayModel(
        target="y_dd",
        lam=0.001,
        features=NAMES,
        mean=np.linspace(-0.1, 0.1, k),
        sd=np.full(k, 0.5),
        usable=np.ones(k, dtype=bool),
        clip=5.0,
        intercept=-1.5,
        coef=np.linspace(-0.4, 0.4, k),
        first_forecast=pd.Timestamp("2026-01-09"),
        next_refit=pd.Timestamp("2027-01-08"),
        training_rows=1000,
        refit=97,
        reference={},
    )
    found = dataclasses.replace(base, **changes)
    if found.reference or "reference" in changes:
        return found
    saved = {t: found.nvda_probability(ADJCLOSE, t) for t in REFERENCE_DAYS}
    return dataclasses.replace(found, reference=saved)


# --- risk now ------------------------------------------------------------------------------------


def test_risk_now_from_the_published_closes():
    days = sessions(300)
    i = np.arange(300)
    level = np.where(i < 200, 100.0 + i, 299 - (i - 199) / 2)
    assert level[199] == 299 and level[-1] == 249
    split = pd.Series([4.0], index=days[150:151])
    traded = prices.as_traded(pd.Series(level, index=days), split)  # as traded: 4x before
    found = risk.risk(traded, split)
    assert found.session == days[-1] and found.close_usd == 249.0
    assert found.high_usd == 299.0 and found.high_on == days[199]
    assert found.from_high == pytest.approx(249 / 299 - 1)
    moves = np.diff(np.log(level[-64:]))
    assert found.volatility == pytest.approx(math.sqrt(np.mean(moves**2) * 252))
    assert found.to_json() == {
        "session": "2026-12-15",
        "close_usd": 249.0,
        "volatility": found.volatility,
        "from_high": found.from_high,
        "high_usd": 299.0,
        "high_on": f"{days[199]:%Y-%m-%d}",
    }


def test_risk_needs_63_daily_moves():
    closes = pd.Series(100.0, index=sessions(64))
    assert risk.risk(closes.iloc[1:], NO_SPLITS) is None
    assert risk.risk(closes, NO_SPLITS).volatility == 0.0


# --- the drawdown model's forecast ---------------------------------------------------------------


def test_the_version_names_the_refit_and_the_file():
    text = b'{"format": 1}\n'
    expected = f"y_dd-r97-{hashlib.sha256(text).hexdigest()[:12]}"
    assert risk.model_version(model(), text) == expected


def test_a_model_covers_the_decisions_of_its_year():
    m = model()
    assert risk.covers(m, pd.Timestamp("2026-01-09")) and risk.covers(m, "2026-12-11")
    assert not risk.covers(m, pd.Timestamp("2026-01-02"))
    assert not risk.covers(m, pd.Timestamp("2027-01-08"))


def test_the_saved_forecasts_check_the_job_s_features():
    m = model()
    assert risk.check_reference(m, ADJCLOSE) == 0.0
    close = {t: p + 5e-5 for t, p in m.reference.items()}
    assert risk.check_reference(model(reference=close), ADJCLOSE) == pytest.approx(5e-5)
    far = {**m.reference, REFERENCE_DAYS[-1]: m.reference[REFERENCE_DAYS[-1]] + 2e-4}
    with pytest.raises(ModelRefused, match="tolerance"):
        risk.check_reference(model(reference=far), ADJCLOSE)
    other = random_walk(400, seed=4)  # other prices give other forecasts
    with pytest.raises(ModelRefused, match="tolerance"):
        risk.check_reference(m, other)


def test_the_forecast_at_a_covered_decision():
    m = model()
    found = risk.forecast(m, "y_dd-r97-0123456789ab", ADJCLOSE, pd.Timestamp("2026-12-11"), 1e-9)
    assert found.decided_on == pd.Timestamp("2026-12-11")
    assert found.probability == m.nvda_probability(ADJCLOSE, pd.Timestamp("2026-12-11"))
    assert 0.0 < found.probability < 1.0
    assert list(found.features) == list(NAMES)
    assert all(math.isfinite(v) for v in found.features.values())
    assert (found.model_version, found.refit) == ("y_dd-r97-0123456789ab", 97)
    assert found.valid_until == pd.Timestamp("2027-01-08") and found.reference_difference == 1e-9
    assert found.to_json()["p_dd"] == found.probability
    assert found.to_json()["decided_on"] == "2026-12-11"


@pytest.mark.parametrize("day", ["2026-01-02", "2027-01-08", "2026-12-12"])
def test_no_forecast_outside_the_model_s_year_or_without_a_close(day):
    with pytest.raises(ModelRefused):
        risk.forecast(model(), "v", ADJCLOSE, pd.Timestamp(day), 0.0)


def test_the_saved_model_loads():
    saved = DisplayModel.load(ROOT / "docs" / "results" / "display_model.json")
    assert saved.target == "y_dd" and saved.features == NAMES
    assert len(saved.reference) == 8 and saved.refit >= 97
    assert risk.covers(saved, saved.first_forecast)


# --- how often it happened -----------------------------------------------------------------------


def bills(rate: float = 0.003) -> pd.Series:
    months = pd.date_range("2020-01-01", "2026-12-01", freq="MS").as_unit(UNIT)
    return pd.Series(rate, index=months)


def test_t_bills_spread_each_month_s_rate_over_its_sessions():
    days = sessions(20)  # 17 Nov to 15 Dec 2026
    daily = risk.daily_bills(bills(), days)
    november = days[days.month == 11]
    assert len(november) == 9
    assert daily[november].tolist() == pytest.approx([1.003 ** (1 / 20) - 1] * 9)
    december = days[days.month == 12]
    assert daily[december].tolist() == pytest.approx([1.003 ** (1 / 22) - 1] * 11)


def steady(n: int, move: float) -> pd.Series:
    return pd.Series(100.0 * (1.0 + move) ** np.arange(n), index=sessions(n))


def test_a_steady_rise_always_beat_t_bills_and_never_fell():
    adjclose = steady(600, 0.005)
    found = risk.frequencies(adjclose, bills())
    assert (found.y_up, found.y_dd) == (1.0, 0.0)
    returns = adjclose.index[1:]  # the first close has no return
    assert returns[252] <= found.first <= returns[252 + 4]
    assert adjclose.index[-1] - pd.Timedelta(weeks=15) < found.last
    assert found.last <= adjclose.index[-1] - pd.Timedelta(weeks=13)
    decided = weekly_decisions(returns)
    assert found.weeks == ((decided >= found.first) & (decided <= found.last)).sum()
    assert found.to_json()["weeks"] == found.weeks


def test_a_steady_fall_never_beat_t_bills_and_always_fell():
    found = risk.frequencies(steady(600, -0.01), bills())
    assert (found.y_up, found.y_dd) == (0.0, 1.0)


def test_no_frequencies_without_a_year_of_history_and_13_weeks_after():
    assert risk.frequencies(steady(300, 0.005), bills()) is None
    assert risk.frequencies(steady(1, 0.005), bills()) is None


# --- what followed each forecast ------------------------------------------------------------


def test_a_fall_counts_only_once_the_forecast_s_13_weeks_have_begun():
    """The 13 weeks start at the close of the session after the forecast (labels.py): a fall
    on that session comes before them, and a fall a week into them counts."""
    index = sessions(400)
    before, after = pd.Timestamp("2026-03-06"), pd.Timestamp("2026-03-13")  # Fridays
    trade = pd.Timestamp("2026-03-16")  # the Monday after ``after``: the fall comes here
    adjclose = pd.Series(np.where(index < trade, 100.0, 70.0), index=index)
    found = risk.outcomes(adjclose, [before, after])
    assert found[before].fell and not found[after].fell
    # 13 decisions on, the 13 weeks end at the next trade (5 Jun's, on Monday 8 Jun)
    assert found[before].ends == pd.Timestamp("2026-06-08")
    assert found[before].to_json() == {"fell": True, "ends": "2026-06-08"}


def test_only_forecasts_whose_13_weeks_are_over_get_an_outcome():
    adjclose = steady(400, -0.01)
    tuesday, recent = pd.Timestamp("2026-03-10"), pd.Timestamp("2026-12-11")
    assert risk.outcomes(adjclose, [tuesday, recent]) == {}  # not a decision; not over yet
    assert risk.outcomes(adjclose.iloc[:1], [recent]) == {}
