import numpy as np
import pandas as pd
import pytest

from nvtrack import backtest, baselines
from nvtrack.backtest import (
    PERIODS_PER_YEAR,
    evaluate,
    run_rules,
    runs_of,
    score_asset,
    utility,
    weekly_panel,
)
from nvtrack.universes import DEVELOPMENT_END, development
from nvtrack.validation.metrics import mean_variance_utility


def market(n: int = 1200, assets: int = 2, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2000-01-03", periods=n)
    columns = [f"x{k}" for k in range(assets)]
    daily = pd.DataFrame(rng.normal(0.0004, 0.015, (n, assets)), index=sessions, columns=columns)
    return daily, pd.Series(0.0001, index=sessions)


def constant(panel, value: float) -> pd.DataFrame:
    return pd.DataFrame(value, index=panel.schedule.decisions, columns=panel.asset.columns)


def test_buy_and_hold_is_its_own_benchmark():
    daily, rf = market()
    _, results = run_rules({"hold": baselines.buy_and_hold}, daily, rf)
    hold = results["hold"]
    scored = hold.gain.notna().to_numpy()
    assert scored.sum() > 100
    # exactly, not to rounding: tests downstream divide by this series' spread
    assert (hold.gain.to_numpy()[scored] == 0.0).all()
    assert (hold.turnover.to_numpy()[scored] == 0.0).all()
    assert (hold.timing_value() == 0.0).all()


def test_a_constant_fraction_without_costs_equals_its_benchmark():
    daily, rf = market()
    panel = weekly_panel(daily, rf)
    result = evaluate(panel, {"half": constant(panel, 0.5)}, cost=0.0)["half"]
    np.testing.assert_allclose(result.strategy.to_numpy(), result.benchmark.to_numpy(), atol=1e-15)
    with_costs = evaluate(panel, {"half": constant(panel, 0.5)}, cost=0.001)["half"]
    # keeping exactly half means trading back what the week's returns drifted
    assert (with_costs.timing_value() < 0).all()
    assert (with_costs.turnover.iloc[1:] > 0).all().all()


def test_foresight_has_timing_value():
    daily, rf = market()
    panel = weekly_panel(daily, rf)
    ahead = (panel.asset > panel.risk_free.to_numpy()[:, None]).astype("float64")
    weights = pd.DataFrame(ahead.to_numpy(), index=panel.schedule.decisions, columns=ahead.columns)
    result = evaluate(panel, {"oracle": weights})["oracle"]
    assert (result.timing_value() > 0.5).all()  # several tens of percent a year


def test_switching_pays_costs_on_what_is_traded():
    daily, rf = market(n=600, assets=1)
    panel = weekly_panel(daily, rf)
    weights = constant(panel, 0.0)
    weights.iloc[3:] = 1.0  # buy in the fourth week
    result = evaluate(panel, {"switch": weights}, cost=0.002)["switch"]
    traded = result.turnover.iloc[:, 0]
    assert traded.iloc[3] == pytest.approx(1.0)
    assert (traded.drop(traded.index[3]) == 0.0).all()
    a = panel.asset.iloc[3, 0]
    assert result.strategy.iloc[3, 0] == pytest.approx(a - 0.002)


def test_rules_are_scored_on_the_same_weeks():
    daily, rf = market()
    panel = weekly_panel(daily, rf)
    sparse = constant(panel, 1.0)
    sparse.iloc[:10, 0] = np.nan
    results = evaluate(panel, {"full": constant(panel, 1.0), "sparse": sparse})
    for result in results.values():
        assert result.gain.iloc[:10, 0].isna().all()
        assert result.gain.iloc[10:, 0].notna().all()


def test_a_gap_restarts_the_position_for_free():
    daily, rf = market(n=800, assets=1)
    daily.iloc[400:405, 0] = np.nan
    panel = weekly_panel(daily, rf)
    weights = constant(panel, 0.0)
    weights.iloc[::2] = 1.0  # switch every week
    result = evaluate(panel, {"flip": weights}, cost=0.001)["flip"]
    missing = panel.asset.iloc[:, 0].isna()
    assert missing.any()
    first_after = np.flatnonzero(missing.to_numpy())[-1] + 1
    assert result.turnover.iloc[first_after, 0] == 0.0  # entered afresh
    assert result.turnover.iloc[first_after + 1, 0] == pytest.approx(1.0)


def test_exposures_are_checked():
    daily, rf = market()
    panel = weekly_panel(daily, rf)
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate(panel, {"lever": constant(panel, 1.5)})
    with pytest.raises(ValueError, match="decisions"):
        evaluate(panel, {"late": constant(panel, 1.0).shift(1, freq="D")})
    with pytest.raises(ValueError, match="risk-free"):
        weekly_panel(daily, rf.iloc[:-1])


def test_the_holdout_is_cut_before_anything_is_computed():
    sessions = pd.bdate_range("2019-01-01", "2023-06-30")
    rng = np.random.default_rng(3)
    daily = pd.DataFrame({"x": rng.normal(0.0005, 0.02, len(sessions))}, index=sessions)
    rf = pd.Series(0.0001, index=sessions)
    later = daily.copy()
    later.loc[later.index > DEVELOPMENT_END, "x"] = 0.5  # absurd values in the holdout
    _, before = run_rules(baselines.RULES, development(daily), development(rf))
    _, after = run_rules(baselines.RULES, development(later), development(rf))
    for name in baselines.RULES:
        pd.testing.assert_frame_equal(before[name].gain, after[name].gain)
    assert before["sma_200"].gain.index.max() <= DEVELOPMENT_END
    assert PERIODS_PER_YEAR == 52


def test_paths_are_scored_like_separate_rules():
    rng = np.random.default_rng(5)
    n = 60
    r = rng.normal(0.002, 0.03, n)
    rf = np.full(n, 0.0005)
    paths = rng.integers(0, 2, (n, 4)).astype("float64")
    paths[:, 3] = 0.25 + 0.5 * rng.random(n)  # graded exposures work too
    keep = np.r_[np.arange(0, 20), [30], np.arange(40, 60)]  # a gap and a one-week run
    runs = runs_of(keep)
    assert [run.size for run in runs] == [20, 1, 20]
    together = score_asset(r[keep], rf[keep], paths[keep], runs, gamma=3.0, cost=0.002)
    for j in range(paths.shape[1]):
        alone = score_asset(r[keep], rf[keep], paths[keep, j], runs, gamma=3.0, cost=0.002)
        for both, single in zip(together, alone, strict=True):
            np.testing.assert_allclose(both[:, j], single, rtol=1e-12, atol=1e-15)


def test_markov_paths_match_exposure_and_switching():
    rng = np.random.default_rng(6)
    # a reference that is in 70% of the time and switches 8% of the weeks, in two runs
    state, reference = True, []
    for _ in range(6000):
        reference.append(state)
        u = rng.random()
        state = (u >= 0.08 / 1.4) if state else (u < 0.08 / 0.6)
    reference = np.array(reference, dtype="float64")
    runs = [np.arange(0, 2500), np.arange(2500, 6000)]
    paths = backtest.markov_paths(reference, runs, 300, np.random.default_rng(7))
    assert set(np.unique(paths)) <= {0.0, 1.0}
    steps = np.concatenate([np.abs(np.diff(paths[run], axis=0)) for run in runs])
    reference_steps = np.concatenate([np.abs(np.diff(reference[run])) for run in runs])
    assert paths.mean() == pytest.approx(reference.mean(), abs=0.01)
    assert steps.mean() == pytest.approx(reference_steps.mean(), rel=0.03)
    # never switching, or always in: nothing to randomise
    ones = backtest.markov_paths(np.ones(50), [np.arange(50)], 5, np.random.default_rng(8))
    assert (ones == 1.0).all()


def test_random_timing_scores_paths_like_the_reference(monkeypatch):
    daily, rf = market(n=1500, assets=3)
    panel, results = run_rules({"sma_200": baselines.sma_200}, daily, rf)
    reference = results["sma_200"]

    def copies(exposure, runs, n_paths, rng):  # every path is the reference itself
        return np.repeat(np.asarray(exposure, dtype="float64")[:, None], n_paths, axis=1)

    monkeypatch.setattr(backtest, "markov_paths", copies)
    draws = backtest.random_timing(panel, reference, n_paths=3, seed=0)
    expected = PERIODS_PER_YEAR * reference.panel_gain().mean()
    np.testing.assert_allclose(draws, expected, rtol=1e-12)


def test_random_switching_has_no_timing_value():
    daily, rf = market(n=2000, assets=6, seed=9)  # independent returns: nothing to time
    panel, results = run_rules({"sma_200": baselines.sma_200}, daily, rf)
    reference = results["sma_200"]
    draws = backtest.random_timing(panel, reference, n_paths=200, seed=1)
    # Switching at random between 0 and 1 with average p adds p(1 - p) times the asset's
    # variance over a constant p, and earns nothing for it: the expected timing value is
    # minus gamma/2 times that, less the costs.
    p = reference.exposure.stack().dropna().mean()
    variance = PERIODS_PER_YEAR * panel.asset.stack().var()
    traded = PERIODS_PER_YEAR * reference.turnover.stack().dropna().mean()
    expected = -(1.5 * p * (1 - p) * variance + 0.001 * traded)
    assert draws.mean() == pytest.approx(expected, rel=0.3)
    assert draws.mean() + 3 * draws.std(ddof=1) / np.sqrt(draws.size) < 0


def test_random_timing_needs_a_long_or_flat_rule():
    daily, rf = market(n=1500, assets=2)
    panel, results = run_rules({"vol": baselines.vol_target}, daily, rf)
    with pytest.raises(ValueError, match="long-or-flat"):
        backtest.random_timing(panel, results["vol"], n_paths=2, seed=0)


def test_utility_is_per_column_over_its_own_weeks():
    frame = pd.DataFrame({"a": [0.01, -0.02, 0.03, np.nan], "b": [np.nan, 0.01, np.nan, np.nan]})
    out = utility(frame, 3.0)
    a = frame["a"].dropna().to_numpy()
    np.testing.assert_allclose(out["a"].dropna().to_numpy(), mean_variance_utility(a, 3.0))
    assert out["a"].isna().tolist() == [False, False, False, True]
    assert out["b"].isna().all()  # fewer than 2 weeks
