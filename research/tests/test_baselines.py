import numpy as np
import pandas as pd
import pytest

from nvtrack import baselines
from nvtrack.baselines import RULES, WARMUP, exposures, segments, trailing_stop
from nvtrack.schedule import weekly_decisions


def run(rule, returns: np.ndarray, decide=None, rf=None, start="2000-01-03"):
    days = pd.bdate_range(start, periods=returns.size)
    decide = np.ones(returns.size, dtype=bool) if decide is None else decide
    rf = np.zeros(returns.size) if rf is None else rf
    return rule(returns, rf, decide, days)


def test_sma_200_follows_the_trend():
    r = np.concatenate([np.full(400, 0.002), np.full(400, -0.002)])
    w = run(baselines.sma_200, r)
    assert np.isnan(w[198]) and w[199] == 1.0
    assert (w[199:400] == 1.0).all()
    assert w[-1] == 0.0
    # the switch comes once the falling close drops below the 200-session average
    level = np.cumprod(1 + r)
    average = pd.Series(level).rolling(200).mean().to_numpy()
    first_out = np.flatnonzero(w == 0.0)[0]
    assert level[first_out] <= average[first_out] and level[first_out - 1] > average[first_out - 1]


def test_sma_10_months_uses_only_finished_months():
    r = np.full(600, 0.001)
    days = pd.bdate_range("2000-01-03", periods=600)
    w = baselines.sma_10_months(r, np.zeros(600), np.ones(600, dtype=bool), days)
    month = days.to_period("M")
    first_month = month[0]
    # no value until 10 month-ends precede the decision's month
    assert np.isnan(w[month <= first_month + 9]).all()
    assert (w[month >= first_month + 10] == 1.0).all()  # rising: above the average


def test_tsmom_compares_with_bills_over_the_same_window():
    r = np.full(400, 0.0004)
    w = run(baselines.tsmom_12_1, r)
    assert np.isnan(w[251]) and (w[252:] == 1.0).all()
    # the same return as the bills is not enough
    assert (run(baselines.tsmom_12_1, r, rf=np.full(400, 0.0004))[252:] == 0.0).all()
    assert (run(baselines.tsmom_12_1, -r)[252:] == 0.0).all()


def test_trailing_stop_exits_and_reenters_at_the_distance():
    level = np.concatenate(
        [
            np.linspace(1.0, 2.0, 60)[1:],  # up to a peak of 2
            np.linspace(2.0, 1.0, 60)[1:],  # down 50%
            np.linspace(1.0, 1.6, 60)[1:],  # up 60% from the trough
        ]
    )
    level = np.concatenate([[1.0], level])
    r = level[1:] / level[:-1] - 1
    r = np.concatenate([[0.0], r])
    w = run(trailing_stop(0.25), r)
    exited = np.flatnonzero(w == 0.0)[0]
    assert level[exited] <= 0.75 * 2.0 < level[exited - 1]
    back = exited + np.flatnonzero(w[exited:] == 1.0)[0]
    assert level[back] >= 1.25 * 1.0 > level[back - 1]
    assert (w[back:] == 1.0).all()


def test_trailing_stop_sees_daily_highs_between_decisions():
    # a spike to 2 between two decisions, then 1.6 at the next decision: 20% below the high
    level = np.array([1.0, 1.0, 2.0, 1.6, 1.6])
    r = np.concatenate([[0.0], level[1:] / level[:-1] - 1])
    decide = np.array([True, False, False, True, True])
    w = run(trailing_stop(0.15), r, decide=decide)
    assert w[0] == 1.0 and w[3] == 0.0
    with pytest.raises(ValueError, match="between 0 and 1"):
        trailing_stop(1.5)


def test_vol_target_scales_down_when_volatility_doubles():
    calm = np.tile([0.01, -0.01], 300)
    wild = np.tile([0.02, -0.02], 50)
    w = run(baselines.vol_target, np.concatenate([calm, wild]))
    assert np.isnan(w[19]) and w[20] == pytest.approx(1.0)
    assert w[599] == pytest.approx(1.0)
    assert w[-1] == pytest.approx(0.5)  # the typical volatility is still the calm one


def test_segments():
    assert segments(np.array([True, True, False, True])) == [(0, 2), (3, 4)]
    assert segments(np.array([False, False])) == []


def panel(n: int = 900, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2001-01-01", periods=n)
    returns = pd.DataFrame(
        rng.standard_t(5, (n, 3)) * 0.01 + 0.0003, index=sessions, columns=["a", "b", "c"]
    )
    returns.iloc[:300, 1] = np.nan  # starts late
    returns.iloc[500:510, 2] = np.nan  # a gap: the rules start again after it
    return returns, pd.Series(0.0001, index=sessions)


def test_exposures_wait_for_the_warmup_and_restart_after_gaps():
    returns, rf = panel()
    decisions = weekly_decisions(returns.index)
    w = exposures(baselines.buy_and_hold, returns, rf, decisions)
    position = pd.Series(np.arange(len(returns)), index=returns.index)[decisions]
    assert w["a"].isna().to_numpy().tolist() == (position < WARMUP).tolist()
    assert w["b"][position < 300 + WARMUP].isna().all()
    assert w["b"][position >= 300 + WARMUP].eq(1.0).all()
    after_gap = (position >= 510) & (position < 510 + WARMUP)
    assert w["c"][after_gap].isna().all()
    with pytest.raises(ValueError, match="risk-free"):
        exposures(baselines.buy_and_hold, returns, rf.iloc[:-5], decisions)


@pytest.mark.parametrize("name", sorted(RULES))
def test_rules_never_look_ahead(name):
    returns, rf = panel(seed=1)
    decisions = weekly_decisions(returns.index)
    full = exposures(RULES[name], returns, rf, decisions)
    for when in decisions[::9]:
        cut = returns.loc[:when]
        partial = exposures(RULES[name], cut, rf.loc[:when], decisions[decisions <= when])
        pd.testing.assert_series_equal(partial.loc[when], full.loc[when], check_names=False)


def test_every_rule_has_recorded_settings():
    assert set(baselines.PARAMS) == set(RULES)
    assert set(baselines.LONG_OR_FLAT) < set(RULES)


@pytest.mark.parametrize("name", sorted(RULES))
def test_long_or_flat_rules_hold_all_or_nothing(name):
    returns, rf = panel(seed=2)
    w = exposures(RULES[name], returns, rf, weekly_decisions(returns.index)).stack().dropna()
    assert ((w >= 0) & (w <= 1)).all()
    if name in baselines.LONG_OR_FLAT:
        assert set(np.unique(w)) <= {0.0, 1.0}
    elif name == "vol_target":
        assert ((w > 0) & (w < 1)).any()  # it does scale positions
