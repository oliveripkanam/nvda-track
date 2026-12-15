"""Strategy and forecast metrics.

Returns are simple (not log) returns per period. ``periods_per_year`` is 52 for weekly
decisions and 252 for daily data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


def _finite(values: ArrayLike, name: str = "returns", *, columns: bool = False) -> np.ndarray:
    """A finite float array with at least 2 periods: one-dimensional, or with ``columns``
    also two-dimensional (periods x series)."""
    array = np.asarray(values, dtype="float64")
    allowed = (1, 2) if columns else (1,)
    if array.ndim not in allowed or array.shape[0] < 2:
        shape = "one- or two-dimensional (periods x series)" if columns else "one-dimensional"
        raise ValueError(f"{name} must be {shape} with at least 2 periods")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def sharpe_ratio(returns: ArrayLike, periods_per_year: float | None = None) -> float:
    """Mean over standard deviation (ddof=1); annualised if ``periods_per_year`` is given.
    Pass excess returns for the usual definition."""
    r = _finite(returns)
    sd = r.std(ddof=1)
    if sd == 0:
        return float("nan")
    sr = r.mean() / sd
    return float(sr * np.sqrt(periods_per_year)) if periods_per_year else float(sr)


def max_drawdown(returns: ArrayLike) -> float:
    """Worst peak-to-trough loss of the wealth path, as a positive fraction (0.25 = -25%)."""
    wealth = np.cumprod(1.0 + _finite(returns))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float(1.0 - (wealth / peak).min())


def cagr(returns: ArrayLike, periods_per_year: float) -> float:
    """Compound annual growth rate."""
    r = _finite(returns)
    return float(np.prod(1.0 + r) ** (periods_per_year / r.size) - 1.0)


def certainty_equivalent(returns: ArrayLike, gamma: float, periods_per_year: float) -> float:
    """Mean-variance certainty-equivalent return, annualised: ppy * (mean - gamma/2 * var)."""
    r = _finite(returns)
    return float(periods_per_year * (r.mean() - 0.5 * gamma * r.var(ddof=1)))


def mean_variance_utility(returns: ArrayLike, gamma: float) -> np.ndarray:
    """Per-period utility whose mean is exactly the per-period certainty equivalent,
    mean - gamma/2 * var (ddof=1). Differences between two strategies' utilities are the
    per-period losses that SPA and StepM test. Columns of a 2-D input are separate series."""
    r = _finite(returns, columns=True)
    n = r.shape[0]
    return r - 0.5 * gamma * (r - r.mean(axis=0)) ** 2 * n / (n - 1)


def _held_and_turnover(
    asset_returns: ArrayLike,
    exposures: ArrayLike,
    risk_free: ArrayLike | float,
    initial_exposure: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Each period's return before costs, w*r + (1-w)*rf (computed so that w = 1 gives r and
    w = 0 gives rf exactly), and the exposure traded at its start."""
    r = _finite(asset_returns, "asset_returns", columns=True)
    w = _finite(exposures, "exposures", columns=True)
    if w.shape != r.shape:
        raise ValueError("exposures and asset_returns must have the same shape")
    rf = np.asarray(risk_free, dtype="float64")
    if rf.ndim == 1 and r.ndim == 2:
        rf = rf[:, None]
    rf = np.broadcast_to(rf, r.shape)
    if not np.isfinite(rf).all():
        raise ValueError("risk_free must be finite")
    held = w * r + (1.0 - w) * rf
    gross = 1.0 + held
    if (gross <= 0).any():
        raise ValueError("the portfolio is wiped out")
    start = w[0] if initial_exposure is None else np.full(w.shape[1:], float(initial_exposure))
    drifted = np.concatenate([start[None], w[:-1] * (1.0 + r[:-1]) / gross[:-1]])
    return held, np.abs(w - drifted)


def strategy_returns(
    asset_returns: ArrayLike,
    exposures: ArrayLike,
    risk_free: ArrayLike | float = 0.0,
    *,
    cost: float = 0.0,
    initial_exposure: float | None = None,
) -> np.ndarray:
    """Per-period returns of holding ``exposures[t]`` of the asset during period t and the rest
    in cash at ``risk_free[t]``, less ``cost`` per unit of exposure traded at the start of t.

    ``exposures[t]`` must already be lagged: it is the exposure decided before period t starts.
    Turnover is measured from the weight the previous period's returns drifted to, so holding
    a constant fraction costs small rebalancing trades and holding 0 or 1 costs nothing. The
    position held before the first period is ``initial_exposure`` (default: the first
    exposure, so entering is free). Two-dimensional inputs (periods x assets) are handled
    column by column; ``risk_free`` may then be one value per period.
    """
    held, traded = _held_and_turnover(asset_returns, exposures, risk_free, initial_exposure)
    return held - cost * traded


def turnover(
    asset_returns: ArrayLike,
    exposures: ArrayLike,
    risk_free: ArrayLike | float = 0.0,
    *,
    initial_exposure: float | None = None,
) -> np.ndarray:
    """Exposure traded at the start of each period, as ``strategy_returns`` charges it."""
    return _held_and_turnover(asset_returns, exposures, risk_free, initial_exposure)[1]


@dataclass(frozen=True)
class TimingValue:
    value: float  # strategy CER minus benchmark CER, annualised
    strategy_cer: float
    benchmark_cer: float
    average_exposure: float


def timing_value(
    asset_returns: ArrayLike,
    exposures: ArrayLike,
    risk_free: ArrayLike | float = 0.0,
    *,
    gamma: float = 3.0,
    periods_per_year: float = 52,
    cost: float = 0.0,
) -> TimingValue:
    """The objective in PLAN.md §13: the strategy's certainty-equivalent return minus that of a
    constant position with the same average exposure.

    The constant position is charged no trading costs, although keeping a constant fraction
    really needs small rebalancing trades; this slightly favours the benchmark. Taxes are
    applied by the decision layer.
    """
    strategy = strategy_returns(asset_returns, exposures, risk_free, cost=cost)
    average = float(np.mean(exposures))
    constant = np.full(strategy.shape, average)
    benchmark = strategy_returns(asset_returns, constant, risk_free)
    s = certainty_equivalent(strategy, gamma, periods_per_year)
    b = certainty_equivalent(benchmark, gamma, periods_per_year)
    return TimingValue(value=s - b, strategy_cer=s, benchmark_cer=b, average_exposure=average)


def _binary(probabilities: ArrayLike, outcomes: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probabilities, dtype="float64")
    y = np.asarray(outcomes, dtype="float64")
    if p.shape != y.shape:
        raise ValueError("probabilities and outcomes must have the same shape")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("probabilities must be in [0, 1]")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("outcomes must be 0 or 1")
    return p, y


def log_loss(probabilities: ArrayLike, outcomes: ArrayLike, eps: float = 1e-12) -> np.ndarray:
    """Per-observation log loss for binary outcomes (0/1)."""
    p, y = _binary(probabilities, outcomes)
    p = np.clip(p, eps, 1.0 - eps)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def brier(probabilities: ArrayLike, outcomes: ArrayLike) -> np.ndarray:
    """Per-observation Brier score (squared error of the probability)."""
    p, y = _binary(probabilities, outcomes)
    return (p - y) ** 2


def skill_score(model_losses: ArrayLike, reference_losses: ArrayLike) -> float:
    """1 - mean model loss / mean reference loss: > 0 means better than the reference."""
    return float(1.0 - np.mean(model_losses) / np.mean(reference_losses))
