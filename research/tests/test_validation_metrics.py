import numpy as np
import pytest

from nvtrack.validation import metrics


def test_sharpe_ratio_and_annualisation():
    r = np.array([0.01, 0.02, -0.01, 0.03])
    expected = r.mean() / r.std(ddof=1)
    assert metrics.sharpe_ratio(r) == pytest.approx(expected)
    assert metrics.sharpe_ratio(r, 52) == pytest.approx(expected * np.sqrt(52))
    assert np.isnan(metrics.sharpe_ratio([0.01, 0.01, 0.01]))


def test_max_drawdown_and_cagr():
    # wealth 1.1, 0.55, 0.66: the worst fall is from 1.1 to 0.55
    assert metrics.max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(0.5)
    assert metrics.max_drawdown([0.01, 0.02]) == 0.0
    # a loss in the first period counts from the starting wealth of 1
    assert metrics.max_drawdown([-0.2, 0.1]) == pytest.approx(0.2)
    assert metrics.cagr([0.01] * 104, 52) == pytest.approx(1.01**52 - 1)


def test_inputs_must_be_finite_series():
    with pytest.raises(ValueError, match="finite"):
        metrics.sharpe_ratio([0.01, np.nan])
    with pytest.raises(ValueError, match="at least 2"):
        metrics.sharpe_ratio([0.01])
    with pytest.raises(ValueError, match="one-dimensional"):
        metrics.sharpe_ratio([[0.01, 0.02], [0.03, 0.04]])


def test_mean_variance_utility_averages_to_the_certainty_equivalent():
    r = np.random.default_rng(0).normal(0.002, 0.04, 300)
    u = metrics.mean_variance_utility(r, 3.0)
    assert u.mean() == pytest.approx(r.mean() - 1.5 * r.var(ddof=1))
    assert metrics.certainty_equivalent(r, 3.0, 52) == pytest.approx(52 * u.mean())
    both = np.column_stack([r, 2 * r])
    columns = metrics.mean_variance_utility(both, 3.0)
    np.testing.assert_allclose(columns[:, 0], u)
    np.testing.assert_allclose(columns[:, 1], metrics.mean_variance_utility(2 * r, 3.0))


def test_strategy_returns_all_in_or_out_trades_only_on_changes():
    r = np.array([0.10, -0.05, 0.02, 0.03])
    w = np.array([1.0, 1.0, 0.0, 1.0])
    out = metrics.strategy_returns(r, w, 0.001, cost=0.01)
    expected = w * r + (1 - w) * 0.001 - 0.01 * np.array([0, 0, 1, 1])
    np.testing.assert_allclose(out, expected)
    # entering from cash can be charged too
    charged = metrics.strategy_returns(r, w, cost=0.01, initial_exposure=0.0)
    assert charged[0] == pytest.approx(r[0] - 0.01)


def test_strategy_returns_charge_rebalancing_after_drift():
    r = np.array([0.10, 0.0])
    w = np.array([0.5, 0.5])
    out = metrics.strategy_returns(r, w, cost=0.01)
    drifted = 0.5 * 1.10 / 1.05  # the asset grew to more than half the portfolio
    assert out[0] == pytest.approx(0.05)
    assert out[1] == pytest.approx(-0.01 * (drifted - 0.5))


def test_strategy_returns_columns_match_one_at_a_time():
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.03, (50, 3))
    w = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], (50, 3))
    rf = np.full(50, 0.0005)
    together = metrics.strategy_returns(r, w, rf, cost=0.002)
    for k in range(3):
        alone = metrics.strategy_returns(r[:, k], w[:, k], rf, cost=0.002)
        np.testing.assert_allclose(together[:, k], alone)


def test_strategy_returns_reject_bad_inputs():
    with pytest.raises(ValueError, match="same shape"):
        metrics.strategy_returns([0.1, 0.2], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="wiped out"):
        metrics.strategy_returns([-0.6, 0.1], [2.0, 2.0])


def test_timing_value_is_zero_for_a_constant_position_and_positive_for_foresight():
    rng = np.random.default_rng(2)
    r = rng.normal(0.002, 0.045, 520)
    constant = metrics.timing_value(r, np.full(520, 0.6))
    assert constant.value == pytest.approx(0.0, abs=1e-12)
    assert constant.average_exposure == pytest.approx(0.6)
    # rebalancing a constant fraction costs money, so with costs it falls below zero
    assert metrics.timing_value(r, np.full(520, 0.6), cost=0.001).value < 0
    foresight = metrics.timing_value(r, (r > 0).astype(float), cost=0.001)
    assert foresight.value > 0.5  # knowing the sign of every week is worth a lot


def test_probability_scores():
    p = np.array([0.9, 0.2, 0.5])
    y = np.array([1, 0, 1])
    np.testing.assert_allclose(metrics.brier(p, y), [0.01, 0.04, 0.25])
    np.testing.assert_allclose(metrics.log_loss(p, y), [-np.log(0.9), -np.log(0.8), np.log(2)])
    assert metrics.skill_score([1.0, 1.0], [2.0, 2.0]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="0 or 1"):
        metrics.log_loss([0.5], [2])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        metrics.brier([1.5], [1])
