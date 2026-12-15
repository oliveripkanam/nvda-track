"""Forecast comparison and calibration.

* ``diebold_mariano`` follows R's ``forecast::dm.test`` (Hyndman): autocovariances of the loss
  differential up to lag h-1, the Harvey-Leybourne-Newbold (1997) small-sample correction,
  and Student-t p-values with n-1 degrees of freedom. It differs only in what happens when
  the variance estimate isn't positive (see ``long_run_variance``). With h = 1 it reduces
  exactly to the one-sample t-test on the loss differential. Use it for models that don't
  nest each other.
* ``clark_west`` is the MSPE-adjusted test of Clark and West (2007) for a model against a
  parsimonious model it nests (e.g. the historical mean or base rate, or a price-only model).
  Under the null the larger model's extra coefficients are zero, but estimating them still
  adds noise, so its expected squared error is higher and the plain comparison is badly
  undersized and loses much of its power. Clark and West report a median size below 1% for
  nominal 10% tests of one-step-ahead forecasts; docs/calibration.md shows the same pattern
  on synthetic markets.

Both assume the forecasts came from models fitted only on earlier data (walk-forward). See
``cpcv.walk_forward_splits`` for why CPCV predictions are not used for these tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.typing import ArrayLike
from scipy import stats

Alternative = Literal["two-sided", "a_better", "b_better"]
Variance = Literal["acf", "bartlett"]


@dataclass(frozen=True)
class DMResult:
    statistic: float
    pvalue: float
    mean_difference: float  # mean of loss_a - loss_b
    n: int
    horizon: int
    variance: str  # the long-run variance estimator actually used


@dataclass(frozen=True)
class CWResult:
    statistic: float
    pvalue: float  # one-sided: the larger model has the lower MSPE
    mean_adjusted: float  # null model's MSPE minus the larger model's adjusted MSPE
    n: int
    horizon: int
    variance: str


def _series(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype="float64")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _autocovariances(d: np.ndarray, max_lag: int) -> np.ndarray:
    centred = d - d.mean()
    n = d.size
    return np.array([centred[k:] @ centred[: n - k] / n for k in range(max_lag + 1)])


def long_run_variance(
    series: ArrayLike, horizon: int = 1, variance: Variance = "acf"
) -> tuple[float, str]:
    """Long-run variance of a series with autocovariances up to lag horizon-1, and the
    estimator used. The variance of its mean is this divided by its length.

    ``"acf"`` weights them equally (the original Diebold-Mariano and Hansen-Hodrick choice,
    exact for the moving-average structure of overlapping h-period labels). If that isn't
    positive, the Bartlett weights 1 - k/h are used instead: with these divisor-n
    autocovariances they are positive for any non-constant series. (R's dm.test instead
    re-runs the test with h = 1, dropping the autocovariances altogether.)"""
    d = _series(series, "series")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if d.size <= 2 * horizon:
        raise ValueError(f"need more than {2 * horizon} observations for horizon {horizon}")
    if variance not in ("acf", "bartlett"):
        raise ValueError(f"unknown variance estimator: {variance!r}")
    gammas = _autocovariances(d, horizon - 1)
    weights = {"acf": np.ones(horizon - 1), "bartlett": 1.0 - np.arange(1, horizon) / horizon}
    used: str = variance
    long_run = gammas[0] + 2.0 * weights[used] @ gammas[1:]
    if long_run <= 0 and used == "acf" and horizon > 1:
        used = "bartlett"
        long_run = gammas[0] + 2.0 * weights[used] @ gammas[1:]
    if long_run <= 0:
        raise ValueError("the series has zero variance")
    return float(long_run), used


def diebold_mariano(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    *,
    horizon: int = 1,
    alternative: Alternative = "two-sided",
    variance: Variance = "acf",
) -> DMResult:
    """Test equal predictive accuracy of forecasts a and b from their per-period losses.

    ``alternative="b_better"`` tests whether b has lower expected loss (R's "greater");
    ``"a_better"`` whether a has (R's "less"). For h-step forecasts made every period, the
    loss differential is autocorrelated up to lag h-1, which the variance accounts for.
    """
    a = _series(loss_a, "loss_a")
    b = _series(loss_b, "loss_b")
    if a.shape != b.shape:
        raise ValueError("loss_a and loss_b must be the same length")
    d = a - b
    n = d.size
    long_run, used = long_run_variance(d, horizon, variance)
    statistic = d.mean() / np.sqrt(long_run / n)
    statistic *= np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    t = stats.t(df=n - 1)
    if alternative == "two-sided":
        pvalue = 2.0 * t.sf(abs(statistic))
    elif alternative == "b_better":
        pvalue = t.sf(statistic)
    elif alternative == "a_better":
        pvalue = t.cdf(statistic)
    else:
        raise ValueError(f"unknown alternative: {alternative!r}")
    return DMResult(float(statistic), float(pvalue), float(d.mean()), n, horizon, used)


def clark_west_adjusted(
    actual: ArrayLike, null_forecast: ArrayLike, model_forecast: ArrayLike
) -> np.ndarray:
    """Per-observation MSPE-adjusted term, Clark and West (2007) eq. (2.1):
    (y - f_null)^2 - [(y - f_model)^2 - (f_null - f_model)^2]. Its mean is positive when
    the larger model forecasts better. Works element-wise on arrays of any shape."""
    y = np.asarray(actual, dtype="float64")
    f1 = np.asarray(null_forecast, dtype="float64")
    f2 = np.asarray(model_forecast, dtype="float64")
    if not y.shape == f1.shape == f2.shape:
        raise ValueError("actual and both forecasts must have the same shape")
    if not (np.isfinite(y).all() and np.isfinite(f1).all() and np.isfinite(f2).all()):
        raise ValueError("actual and forecasts must be finite")
    return (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)


def mspe_adjusted_test(
    adjusted: ArrayLike, *, horizon: int = 1, variance: Variance = "acf"
) -> CWResult:
    """One-sided test that the mean of the MSPE-adjusted series is positive, with an
    autocorrelation-consistent standard error and standard normal p-values, as Clark and West
    recommend. Takes the series directly so it can first be averaged, e.g. across assets
    on each date or across CPCV paths."""
    f = _series(adjusted, "adjusted")
    n = f.size
    long_run, used = long_run_variance(f, horizon, variance)
    statistic = f.mean() / np.sqrt(long_run / n)
    return CWResult(
        float(statistic), float(stats.norm.sf(statistic)), float(f.mean()), n, horizon, used
    )


def clark_west(
    actual: ArrayLike,
    null_forecast: ArrayLike,
    model_forecast: ArrayLike,
    *,
    horizon: int = 1,
    variance: Variance = "acf",
) -> CWResult:
    """Clark-West test of a model against a parsimonious model it nests (H1: the larger
    model has the lower mean squared error). For probability forecasts of a binary outcome
    the squared error is the Brier score."""
    adjusted = clark_west_adjusted(actual, null_forecast, model_forecast)
    return mspe_adjusted_test(adjusted, horizon=horizon, variance=variance)


def calibration_slope(probabilities: ArrayLike, outcomes: ArrayLike, eps: float = 1e-6) -> float:
    """Slope of a logistic regression of outcomes on logit(probability). 1 is perfect; below
    1 means forecasts are too extreme, above 1 too timid."""
    p = np.clip(np.asarray(probabilities, dtype="float64"), eps, 1 - eps)
    y = np.asarray(outcomes, dtype="float64")
    x = sm.add_constant(np.log(p / (1 - p)))
    return float(sm.Logit(y, x).fit(disp=0).params[1])


def reliability_table(
    probabilities: ArrayLike, outcomes: ArrayLike, bins: int = 10
) -> pd.DataFrame:
    """Mean forecast vs observed frequency per probability bin (equal-width bins)."""
    p = np.asarray(probabilities, dtype="float64")
    y = np.asarray(outcomes, dtype="float64")
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    frame = pd.DataFrame({"bin": which, "forecast": p, "outcome": y})
    table = frame.groupby("bin").agg(
        forecast=("forecast", "mean"), observed=("outcome", "mean"), count=("outcome", "size")
    )
    table.insert(0, "upper", edges[1:][table.index])
    table.insert(0, "lower", edges[:-1][table.index])
    return table.reset_index(drop=True)
