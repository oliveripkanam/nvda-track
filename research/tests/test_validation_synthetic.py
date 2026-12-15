import numpy as np
import pytest
from scipy import stats

from nvtrack.validation import synthetic


def test_garch_t_returns_have_fat_tails_and_volatility_clustering():
    r = synthetic.garch_t_returns(20000, 4, mean=0.0, daily_vol=0.02, seed=0)
    assert r.shape == (20000, 4)
    assert r.std() == pytest.approx(0.02, rel=0.1)
    assert stats.kurtosis(r[:, 0], fisher=False) > 4
    size = np.abs(r[:, 0])
    assert np.corrcoef(size[1:], size[:-1])[0, 1] > 0.08  # calm and wild spells
    assert abs(np.corrcoef(r[1:, 0], r[:-1, 0])[0, 1]) < 0.03  # but returns don't trend
    with pytest.raises(ValueError, match="alpha"):
        synthetic.garch_t_returns(10, alpha=0.5, beta=0.6)
    with pytest.raises(ValueError, match="nu"):
        synthetic.garch_t_returns(10, nu=2.0)


def test_forward_returns_sum_the_next_horizon():
    r = np.random.default_rng(1).standard_normal((30, 2))
    out = synthetic.forward_returns(r, 4)
    for t in range(26):
        np.testing.assert_allclose(out[t], r[t + 1 : t + 5].sum(axis=0))
    assert np.isnan(out[26:]).all()


def test_ar1_noise_and_injected_signal_strength():
    noise = synthetic.ar1_noise((50000, 2), 0.9, seed=2)
    assert noise.std() == pytest.approx(1.0, rel=0.05)
    assert np.corrcoef(noise[1:, 0], noise[:-1, 0])[0, 1] == pytest.approx(0.9, abs=0.01)
    target = synthetic.forward_returns(synthetic.garch_t_returns(50003, 1, seed=3), 1)[:50000]
    for ic in (0.0, 0.05, 0.10):
        feature = synthetic.inject_signal(target, ic, seed=4, persistence=0.9)
        assert np.corrcoef(feature[:, 0], target[:, 0])[0, 1] == pytest.approx(ic, abs=0.015)
    with pytest.raises(ValueError, match="persistence"):
        synthetic.ar1_noise((10,), 1.0)


def test_truncation_check_catches_the_planted_leak():
    x = np.random.default_rng(5).standard_normal(300)
    points = range(0, 300, 7)
    # a trailing mean only looks back, so cutting off the future changes nothing
    assert (
        synthetic.truncation_mismatches(lambda s: synthetic.trailing_mean(s, 20), x, points) == []
    )
    # a centred mean peeks ahead, and the check flags it wherever it is defined
    leaky = synthetic.truncation_mismatches(lambda s: synthetic.centred_mean(s, 20), x, points)
    assert leaky == [t for t in points if 19 <= t + 10 < 300]
