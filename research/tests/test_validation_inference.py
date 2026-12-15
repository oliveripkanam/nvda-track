"""Bootstrap, SPA/StepM and power calculations."""

import math

import numpy as np
import pandas as pd
import pytest

from nvtrack.validation import bootstrap, power, spa


def test_optimal_block_size_grows_with_persistence():
    rng = np.random.default_rng(0)
    iid = rng.standard_normal(2000)
    persistent = np.empty(2000)
    persistent[0] = 0.0
    for t in range(1, 2000):
        persistent[t] = 0.9 * persistent[t - 1] + rng.standard_normal()
    assert bootstrap.optimal_block_size(iid) >= 1.0
    assert bootstrap.optimal_block_size(persistent) > 4 * bootstrap.optimal_block_size(iid)
    with pytest.raises(ValueError, match="at least 10"):
        bootstrap.optimal_block_size(iid[:5])


def test_stationary_bootstrap_interval_for_a_mean():
    x = np.random.default_rng(1).normal(0.5, 1.0, 400)
    seen = []

    def mean(positions):
        seen.append(positions)
        return float(x[positions].mean())

    # mean block length 1 resamples single dates: the textbook interval for iid data
    result = bootstrap.stationary_bootstrap(mean, 400, block_size=1.0, reps=2000, seed=3)
    assert result.estimate == pytest.approx(x.mean())
    assert result.low < x.mean() < result.high
    half_width = (result.high - result.low) / 2
    assert half_width == pytest.approx(1.96 * x.std(ddof=1) / np.sqrt(400), rel=0.1)
    assert all(len(p) == 400 for p in seen)
    assert any(len(np.unique(p)) < 400 for p in seen[:-1])  # resamples repeat dates
    again = bootstrap.stationary_bootstrap(mean, 400, block_size=1.0, reps=2000, seed=3)
    np.testing.assert_array_equal(result.draws, again.draws)


def test_block_bootstrap_widens_the_interval_for_persistent_data():
    rng = np.random.default_rng(4)
    x = np.empty(2000)
    x[0] = rng.standard_normal()
    for t in range(1, 2000):
        x[t] = 0.5 * x[t - 1] + rng.standard_normal()

    def mean(positions):
        return float(x[positions].mean())

    single = bootstrap.stationary_bootstrap(mean, 2000, block_size=1.0, reps=1000, seed=5)
    blocks = bootstrap.stationary_bootstrap(mean, 2000, block_size=10.0, reps=1000, seed=5)
    # the true long-run standard error is sqrt((1 + 0.5) / (1 - 0.5)) = 1.73 times the iid one
    assert blocks.draws.std() / single.draws.std() == pytest.approx(np.sqrt(3), rel=0.15)


def test_spa_and_stepm_find_a_better_model_and_only_that_one():
    rng = np.random.default_rng(2)
    n = 500
    bench = rng.standard_normal(n)
    models = pd.DataFrame(rng.standard_normal((n, 5)), columns=list("abcde"))
    models["c"] -= 0.3  # lower loss
    result = spa.spa_test(bench, models, block_size=5, reps=500, seed=4)
    assert result.consistent < 0.01
    assert result.lower <= result.consistent <= result.upper
    assert spa.superior_models(bench, models, block_size=5, reps=500, seed=4) == ["c"]


def test_spa_does_not_flag_models_that_are_no_better():
    rng = np.random.default_rng(5)
    bench = rng.standard_normal(500)
    models = rng.standard_normal((500, 5)) + 0.05  # slightly worse
    result = spa.spa_test(bench, models, block_size=5, reps=500, seed=6)
    assert result.consistent > 0.2
    assert spa.superior_models(bench, models, block_size=5, reps=500, seed=6) == []
    with pytest.raises(ValueError, match="benchmark's length"):
        spa.spa_test(bench[:-1], models, block_size=5)


def test_required_observations_match_the_plan_table():
    assert power.required_observations(0.05) == 3138  # PLAN.md §2.1: ~3,100
    assert power.required_observations(0.10) == 783  # ~780
    assert power.required_observations(0.20) == 194  # ~200
    for ic in (0.05, 0.10, 0.20):
        n = power.required_observations(ic)
        assert power.power_of(ic, n) >= 0.8
        assert power.power_of(ic, n - 2) < 0.8
        assert power.detectable_ic(n) <= ic < power.detectable_ic(n - 2)


def test_power_reduces_to_size_without_a_signal():
    assert power.power_of(0.0, 500) == pytest.approx(0.05)
    assert power.power_of(0.0, 500, two_sided=False) == pytest.approx(0.05)
    # NVDA alone: ~110 non-overlapping quarters only detect a correlation of about 0.26
    assert power.detectable_ic(110) == pytest.approx(0.264, abs=0.001)


def test_effective_observations_for_overlapping_labels():
    assert power.effective_observations(1300, 13) == pytest.approx(100)  # slow feature: n/h
    assert power.effective_observations(1300, 13, persistence=0.0) == 1300
    assert power.effective_observations(1300, 13, step=13) == 1300  # no overlap
    assert power.effective_observations(1000, 4, step=2) == pytest.approx(500)
    # weekly persistence 0.9 with 4-week labels: 1 + 2(0.9*3/4 + 0.81*2/4 + 0.729/4)
    inflation = 1 + 2 * (0.9 * 0.75 + 0.81 * 0.5 + 0.729 * 0.25)
    assert power.effective_observations(1000, 4, persistence=0.9) == pytest.approx(1000 / inflation)
    with pytest.raises(ValueError, match="persistence"):
        power.effective_observations(100, 4, persistence=1.5)


def test_power_input_checks():
    with pytest.raises(ValueError, match="non-zero"):
        power.required_observations(0.0)
    with pytest.raises(ValueError, match="n must be > 3"):
        power.power_of(0.1, 3)
    assert math.isclose(power.detectable_ic(1e9), 0.0, abs_tol=1e-3)
