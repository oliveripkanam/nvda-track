"""Statistical power for detecting a predictive correlation (information coefficient).

Uses the Fisher z-transform: atanh(r) is approximately normal with standard error
1 / sqrt(n - 3). For small IC this gives the rule of thumb in PLAN.md §2.1, N ~ (2.8 / IC)^2
for a two-sided 5% test with 80% power.

Overlapping labels carry less information than their count suggests: h-period labels sampled
every period are worth roughly n / h independent observations when the feature moves slowly
(see ``effective_observations``).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _z_alpha(alpha: float, two_sided: bool) -> float:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    return float(stats.norm.ppf(1 - alpha / 2 if two_sided else 1 - alpha))


def required_observations(
    ic: float, *, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True
) -> int:
    """Independent observations needed to detect correlation ``ic``."""
    if not 0 < abs(ic) < 1:
        raise ValueError("ic must be in (-1, 1) and non-zero")
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")
    z = _z_alpha(alpha, two_sided) + stats.norm.ppf(power)
    return math.ceil((z / math.atanh(abs(ic))) ** 2 + 3)


def detectable_ic(
    n: float, *, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True
) -> float:
    """Smallest correlation detectable with ``n`` independent observations."""
    if n <= 3:
        raise ValueError("n must be > 3")
    z = _z_alpha(alpha, two_sided) + stats.norm.ppf(power)
    return math.tanh(z / math.sqrt(n - 3))


def power_of(ic: float, n: float, *, alpha: float = 0.05, two_sided: bool = True) -> float:
    """Probability of detecting a true correlation ``ic`` with ``n`` independent observations."""
    if n <= 3:
        raise ValueError("n must be > 3")
    shift = math.atanh(abs(ic)) * math.sqrt(n - 3)
    z = _z_alpha(alpha, two_sided)
    result = stats.norm.sf(z - shift)
    if two_sided:
        result += stats.norm.cdf(-z - shift)
    return float(result)


def effective_observations(
    n_obs: float, horizon: int, *, step: int = 1, persistence: float = 1.0
) -> float:
    """Approximate independent observations among ``n_obs`` overlapping labels.

    Labels span ``horizon`` periods and are taken every ``step`` periods, so labels k samples
    apart are correlated max(0, 1 - k * step / horizon). Under the null (feature independent
    of label) the variance of their sample correlation with a feature is inflated by
    1 + 2 * sum_k label_corr(k) * feature_corr(k), where the feature is AR(1) with per-period
    ``persistence``. A feature as slow as the label (persistence 1) leaves n_obs * step /
    horizon observations; an unpredictable one (persistence 0) leaves all n_obs.
    """
    if horizon < 1 or step < 1:
        raise ValueError("horizon and step must be >= 1")
    if not 0 <= persistence <= 1:
        raise ValueError("persistence must be in [0, 1]")
    lags = np.arange(1, math.ceil(horizon / step))  # sample lags whose labels overlap
    inflation = 1.0 + 2.0 * float(
        np.sum((1.0 - lags * step / horizon) * persistence ** (lags * step))
    )
    return n_obs / inflation
