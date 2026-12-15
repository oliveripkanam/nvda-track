import numpy as np
import pytest
from scipy import stats

from nvtrack.validation import dsr

# The worked example in Bailey and López de Prado, "The Deflated Sharpe Ratio" (2014):
# annual SR 2.5 over five years of daily returns (250 a year), skewness -3, kurtosis 10,
# variance of the trials' annual Sharpe ratios 0.5. Per-period units throughout.
SR = 2.5 / np.sqrt(250)
VAR = 0.5 / 250
T = 1250


def paper(n_trials: int, skew: float = -3.0, kurtosis: float = 10.0) -> float:
    return dsr.deflated_sharpe_ratio(
        SR, T, n_trials=n_trials, var_sharpe=VAR, skew=skew, kurtosis=kurtosis
    )


def test_deflated_sharpe_matches_the_paper():
    # "there is only a 90% chance that the true SR ... is positive" after 100 trials
    assert paper(100) == pytest.approx(0.9004, abs=5e-4)
    # "after running only N = 46 independent trials ... would have been 0.9505"
    assert round(paper(46), 4) == 0.9505


def test_normal_returns_cross_95_percent_between_88_and_89_trials():
    assert paper(88, skew=0.0, kurtosis=3.0) >= 0.95
    assert paper(89, skew=0.0, kurtosis=3.0) < 0.95


def test_expected_max_sharpe():
    assert dsr.expected_max_sharpe(1, VAR) == 0.0
    values = [dsr.expected_max_sharpe(n, VAR) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)
    # about the expected maximum of N standard normals, times the spread
    draws = np.random.default_rng(0).standard_normal((20000, 100)).max(axis=1).mean()
    assert dsr.expected_max_sharpe(100, 1.0) == pytest.approx(draws, rel=0.02)


def test_probabilistic_sharpe_ratio():
    assert dsr.probabilistic_sharpe_ratio(0.1, 252, benchmark=0.1) == 0.5
    closed_form = stats.norm.cdf(0.1 * np.sqrt(251) / np.sqrt(1 + 0.1**2 / 2))
    assert dsr.probabilistic_sharpe_ratio(0.1, 252) == pytest.approx(closed_form)
    # negative skew and fat tails make the same Sharpe ratio less convincing
    assert dsr.probabilistic_sharpe_ratio(0.1, 252, skew=-2, kurtosis=10) < closed_form
    with pytest.raises(ValueError, match="at least 2"):
        dsr.probabilistic_sharpe_ratio(0.1, 1)


def test_sharpe_moments_and_from_returns():
    r = np.random.default_rng(1).normal(0.001, 0.01, 50000)
    sharpe, skew, kurtosis, n = dsr.sharpe_moments(r)
    assert sharpe == pytest.approx(r.mean() / r.std(ddof=1))
    assert skew == pytest.approx(0.0, abs=0.05)
    assert kurtosis == pytest.approx(3.0, abs=0.1)
    assert n == 50000
    value = dsr.deflated_sharpe_from_returns(r, n_trials=10, var_sharpe=1e-4)
    assert value == pytest.approx(
        dsr.deflated_sharpe_ratio(
            sharpe, n, n_trials=10, var_sharpe=1e-4, skew=skew, kurtosis=kurtosis
        )
    )
    with pytest.raises(ValueError, match="zero variance"):
        dsr.sharpe_moments([0.01, 0.01, 0.01])
