"""PLAN.md §7.7: the harness, run on synthetic markets, must reject pure noise at least 95% of
the time (allowing for Monte Carlo error) and must find injected signals. Sizes are kept
small for CI; ``python -m nvtrack.validation.calibration`` runs the full-size version."""

import numpy as np
import pytest

from nvtrack.validation import calibration

pytestmark = pytest.mark.slow


def flagged(pvalues: np.ndarray) -> int:
    return int((np.asarray(pvalues) < 0.05).sum())


def test_binomial_allowance():
    assert calibration.max_false_positives(400) == 35
    assert calibration.max_false_positives(60) == 9


def test_exposure_rules():
    signal = np.array([-2.0, -1.0, -0.4, 0.0, 0.4, 1.0, 2.0])
    np.testing.assert_array_equal(
        calibration.exposure_rule(signal, "graded"), [0.0, 0.25, 0.5, 0.5, 0.5, 0.75, 1.0]
    )
    np.testing.assert_array_equal(
        calibration.exposure_rule(signal, "binary"), [0, 0, 0, 0, 1, 1, 1]
    )
    with pytest.raises(ValueError, match="rule"):
        calibration.exposure_rule(signal, "kelly")


@pytest.fixture(scope="module")
def forecasts():
    return calibration.calibrate_forecasts(
        n_dates=416, n_assets=8, n_sims=300, horizon=4, seed=7, with_cpcv=False
    )


def test_forecast_harness_rejects_noise(forecasts):
    limit = calibration.max_false_positives(300)
    assert flagged(forecasts.noise.walk_forward) <= limit
    assert flagged(forecasts.shuffled.walk_forward) <= limit
    assert flagged(forecasts.noise.walk_forward_dm) <= limit
    assert forecasts.noise.cpcv is None


def test_forecast_harness_finds_injected_signals(forecasts):
    noise = flagged(forecasts.noise.walk_forward)
    weak = flagged(forecasts.signal[0.05].walk_forward)
    strong = flagged(forecasts.signal[0.10].walk_forward)
    assert noise < weak < strong
    assert strong / 300 >= 0.5
    # the plain comparison of a nested model misses most of what Clark-West finds
    assert flagged(forecasts.signal[0.10].walk_forward_dm) < strong


def test_cpcv_predictions_break_the_standard_error(forecasts):
    """Why the formal tests use walk-forward predictions (PLAN.md §7.3)."""
    null = calibration.null_scenario(n_dates=416, n_assets=8, n_sims=300, horizon=4, seed=7)
    # the same markets as the fixture's pure-noise scenario
    np.testing.assert_array_equal(null.walk_forward, forecasts.noise.walk_forward)
    # walk-forward: on noise the statistic's spread is close to 1, as its standard error assumes
    assert 0.85 <= np.std(null.walk_forward_t, ddof=1) <= 1.15
    # CPCV: clearly wider than the standard error allows for
    assert np.std(null.cpcv_t, ddof=1) >= 1.2


STRATEGY = {"n_periods": 520, "n_assets": 10, "n_strategies": 10, "reps": 300}


def test_strategy_harness_rejects_noise():
    limit = calibration.max_false_positives(60)
    noise = calibration.calibrate_strategies(n_sims=60, seed=11, ic=0.0, **STRATEGY)
    assert flagged([t.spa_pvalue for t in noise]) <= limit
    assert sum(t.stepm_hit for t in noise) <= limit
    assert sum(t.dsr_gains >= 0.95 for t in noise) <= limit
    assert sum(t.dsr_active >= 0.95 for t in noise) <= limit
    assert 0.35 <= np.mean([t.pbo for t in noise]) <= 0.65
    # no costs or risk aversion: noise rules are exactly as good as their benchmarks
    boundary = calibration.calibrate_strategies(
        n_sims=60, seed=12, ic=0.0, gamma=0.0, cost=0.0, **STRATEGY
    )
    assert flagged([t.spa_pvalue for t in boundary]) <= limit


def test_strategy_harness_finds_an_informed_rule():
    informed = calibration.calibrate_strategies(n_sims=60, seed=13, ic=0.10, **STRATEGY)
    assert flagged([t.spa_pvalue for t in informed]) / 60 >= 0.6
    assert np.mean([t.stepm_hit for t in informed]) >= 0.6
    assert np.mean([t.best_is_signal for t in informed]) >= 0.8
    assert np.mean([t.pbo for t in informed]) <= 0.2
