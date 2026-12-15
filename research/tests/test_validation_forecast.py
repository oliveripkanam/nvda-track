import numpy as np
import pytest
from scipy import stats
from statsmodels.tsa.stattools import acovf

from nvtrack.validation import forecast


def test_dm_with_horizon_one_is_the_one_sample_t_test():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, 200)
    b = rng.normal(1.1, 1.0, 200)
    result = forecast.diebold_mariano(a, b)
    t = stats.ttest_1samp(a - b, 0.0)
    assert result.statistic == pytest.approx(t.statistic)
    assert result.pvalue == pytest.approx(t.pvalue)
    less = stats.ttest_1samp(a - b, 0.0, alternative="less")
    assert forecast.diebold_mariano(a, b, alternative="a_better").pvalue == pytest.approx(
        less.pvalue
    )


def test_dm_multistep_matches_an_independent_calculation():
    rng = np.random.default_rng(1)
    e = rng.standard_normal(303)
    d = e[3:] + 0.8 * e[2:-1] + 0.5 * e[1:-2] + 0.3 * e[:-3] + 0.1  # MA(3) differential
    h, n = 4, d.size
    gamma = acovf(d, adjusted=False, demean=True, nlag=h - 1)
    variance = (gamma[0] + 2 * gamma[1:].sum()) / n
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    expected = d.mean() / np.sqrt(variance) * hln
    result = forecast.diebold_mariano(d, np.zeros(n), horizon=h)
    assert result.statistic == pytest.approx(expected)
    assert result.pvalue == pytest.approx(2 * stats.t.sf(abs(expected), n - 1))
    assert result.variance == "acf"
    one = forecast.diebold_mariano(d, np.zeros(n), horizon=h, alternative="a_better").pvalue
    other = forecast.diebold_mariano(d, np.zeros(n), horizon=h, alternative="b_better").pvalue
    assert one + other == pytest.approx(1.0)


def test_dm_falls_back_to_bartlett_weights_when_the_variance_is_negative():
    noise = np.random.default_rng(2).normal(0, 0.1, 300)
    d = np.tile([1.0, 1.0, -2.0], 100) + noise + 0.05
    result = forecast.diebold_mariano(d, np.zeros(300), horizon=3)
    assert result.variance == "bartlett"
    assert np.isfinite(result.statistic)


def test_dm_rejects_bad_inputs():
    with pytest.raises(ValueError, match="same length"):
        forecast.diebold_mariano([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="more than"):
        forecast.diebold_mariano(np.arange(8.0), np.zeros(8), horizon=4)
    with pytest.raises(ValueError, match="zero variance"):
        forecast.diebold_mariano(np.ones(10), np.zeros(10))
    with pytest.raises(ValueError, match="finite"):
        forecast.diebold_mariano([1.0, np.nan, 2.0, 3.0], np.zeros(4))
    with pytest.raises(ValueError, match="alternative"):
        forecast.diebold_mariano(np.arange(10.0), np.zeros(10), alternative="greater")


def test_dm_size_is_nominal_for_overlapping_gaussian_differentials():
    rng = np.random.default_rng(3)
    rejections = 0
    for _ in range(1000):
        e = rng.standard_normal(403)
        d = e[3:] + e[2:-1] + e[1:-2] + e[:-3]
        rejections += forecast.diebold_mariano(d, np.zeros(400), horizon=4).pvalue < 0.05
    assert 0.03 <= rejections / 1000 <= 0.07


def test_clark_west_term_matches_the_paper():
    rng = np.random.default_rng(4)
    y, f1, f2 = rng.standard_normal((3, 50))
    adjusted = forecast.clark_west_adjusted(y, f1, f2)
    np.testing.assert_allclose(adjusted, (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2))
    # Clark and West (2007), eq. (3.16): the same thing is 2 (y - f1)(f2 - f1)
    np.testing.assert_allclose(adjusted, 2 * (y - f1) * (f2 - f1))


def test_clark_west_statistic_and_one_sided_pvalue():
    rng = np.random.default_rng(5)
    y = rng.standard_normal(400)
    x = y + rng.standard_normal(400) * 3  # an informative forecast
    null = np.zeros(400)
    model = 0.1 * x
    result = forecast.clark_west(y, null, model)
    f = forecast.clark_west_adjusted(y, null, model)
    expected = f.mean() / np.sqrt(f.var() / f.size)  # population variance, as for h = 1
    assert result.statistic == pytest.approx(expected)
    assert result.pvalue == pytest.approx(stats.norm.sf(expected))
    assert result.pvalue < 0.01
    with pytest.raises(ValueError, match="zero variance"):
        forecast.clark_west(y, null, null)
    with pytest.raises(ValueError, match="same shape"):
        forecast.clark_west(y, null[:10], model)


def test_calibration_slope_and_reliability():
    rng = np.random.default_rng(6)
    logit = rng.normal(0, 1.5, 20000)
    p = 1 / (1 + np.exp(-logit))
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert forecast.calibration_slope(p, y) == pytest.approx(1.0, abs=0.05)
    too_extreme = 1 / (1 + np.exp(-2 * logit))
    assert forecast.calibration_slope(too_extreme, y) == pytest.approx(0.5, abs=0.05)
    table = forecast.reliability_table(np.array([0.05, 0.15, 0.17, 0.95]), np.array([0, 0, 1, 1]))
    assert table["count"].tolist() == [1, 2, 1]
    assert table["lower"].tolist() == pytest.approx([0.0, 0.1, 0.9])
    assert table["observed"].tolist() == [0.0, 0.5, 1.0]
