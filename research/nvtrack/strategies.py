"""The strategies of docs/PREREGISTRATION.md §5.3, the exposures they decide (§6) and the
selection rule (§7.3).

A strategy pairs a mean model with a variance model. Its forecast of the 13-week excess
return is mu = s * sqrt(63 sigma2_63), s being the mean model's forecast of ``y_sr``; its
forecast of that return's variance is 63 times the variance model's forecast of the mean
squared daily log return (``naive``: sigma2_63 itself). The decision layer turns
mu / variance into a position, separately for each asset on each forecast path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nvtrack import decision, models
from nvtrack.dataset import RISK_SESSIONS, Dataset
from nvtrack.features import FEATURE_SETS

KIND_ORDER = {"zero": 0, "ridge": 1, "lgbm": 2, "ens": 3}
VARIANCE_ORDER = {"naive": 0, "har": 1}


@dataclass(frozen=True)
class Strategy:
    kind: str  # "zero", "ridge", "lgbm" or "ens"
    features: str = ""  # "", "P", "PK" or "PKM"
    variance: str = "har"  # "naive" or "har"
    lam: float | None = None
    leaves: int | None = None
    trees: int | None = None
    parts: tuple[str, ...] = ()  # ens: the ridge and lgbm models it averages

    @property
    def mean_name(self) -> str:
        if self.kind == "ens":
            return f"ens-{self.features}"
        return self.spec.name

    @property
    def spec(self) -> models.MeanSpec:
        if self.kind == "ens":
            raise ValueError("ens has no single mean model")
        return models.MeanSpec(self.kind, self.features, self.lam, self.leaves, self.trees)

    @property
    def name(self) -> str:
        return f"{self.mean_name}+{self.variance}"

    @property
    def means(self) -> tuple[str, ...]:
        """The mean models whose forecasts are averaged."""
        return self.parts if self.kind == "ens" else (self.mean_name,)

    @property
    def n_features(self) -> int:
        return len(FEATURE_SETS[self.features]) if self.features else 0

    def sort_key(self) -> tuple:
        """§7.3's tie-breaks: fewer features; zero, ridge, lgbm, ens; larger penalty, fewer
        leaves, fewer trees. Last, ``naive`` before ``har`` (simpler first), a case the
        pre-registration doesn't settle."""
        return (
            self.n_features,
            KIND_ORDER[self.kind],
            -(self.lam or 0.0),
            self.leaves or 0,
            self.trees or 0,
            VARIANCE_ORDER[self.variance],
        )

    def params(self) -> dict[str, object]:
        mean = (
            {"kind": "ens", "features": self.features, "parts": list(self.parts)}
            if self.kind == "ens"
            else self.spec.params()
        )
        return {
            "mean": mean,
            "variance": self.variance,
            "decision": {
                "steps": decision.STEPS,
                "min_normal": decision.MIN_NORMAL,
                "hysteresis": "two consecutive targets",
            },
        }


def from_spec(spec: models.MeanSpec, variance: str = "har") -> Strategy:
    return Strategy(spec.kind, spec.features, variance, spec.lam, spec.leaves, spec.trees)


def base_strategies() -> list[Strategy]:
    """The 23 strategies that aren't ``ens``: ``zero`` with each variance model, and every
    other mean model with ``har``."""
    menu = models.mean_menu()
    out = [from_spec(menu[0], "naive"), from_spec(menu[0], "har")]
    return out + [from_spec(spec) for spec in menu[1:]]


def ens(features: str, ridge: Strategy, lgbm: Strategy) -> Strategy:
    if ridge.kind != "ridge" or lgbm.kind != "lgbm":
        raise ValueError("ens averages one ridge and one lgbm model")
    if ridge.features != features or lgbm.features != features:
        raise ValueError("ens averages models on its own feature set")
    return Strategy("ens", features, "har", parts=(ridge.mean_name, lgbm.mean_name))


def choose(candidates: Sequence[Strategy], scores: Mapping[str, float]) -> Strategy:
    """The candidate with the highest score, ties broken by ``Strategy.sort_key``."""
    if not candidates:
        raise ValueError("nothing to choose from")
    return min(candidates, key=lambda s: (-scores[s.name], s.sort_key()))


def ens_parts(
    features: str, candidates: Sequence[Strategy], scores: Mapping[str, float]
) -> tuple[Strategy, Strategy]:
    """The ridge and lgbm strategies on ``features`` with the highest scores (§7.3)."""
    ridge = choose([s for s in candidates if s.kind == "ridge" and s.features == features], scores)
    lgbm = choose([s for s in candidates if s.kind == "lgbm" and s.features == features], scores)
    return ridge, lgbm


def allowed_sets(k_allowed: bool, m_allowed: bool) -> tuple[str, ...]:
    if m_allowed and not k_allowed:
        raise ValueError("M can only be allowed together with K")
    return ("P", "PK", "PKM")[: 1 + k_allowed + (k_allowed and m_allowed)]


def selectable(strategies: Sequence[Strategy], allowed: Sequence[str]) -> list[Strategy]:
    """``zero+naive``, ``zero+har`` and every strategy on an allowed feature set."""
    return [s for s in strategies if s.kind == "zero" or s.features in allowed]


# --- forecasts to exposures --------------------------------------------------------------------


def mean_forecast(strategy: Strategy, means: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """The strategy's forecast of ``y_sr``: its mean model's column of ``means`` (last axis in
    ``names`` order), or the average of its parts."""
    index = [list(names).index(name) for name in strategy.means]
    return means[..., index].mean(axis=-1)


def ratios(
    strategy: Strategy,
    s_hat: np.ndarray,
    sigma2_63: np.ndarray,
    har_variance: np.ndarray,
) -> np.ndarray:
    """R = mu / variance (§6 step 1) for each row (any leading axes, e.g. paths)."""
    mu = s_hat * np.sqrt(RISK_SESSIONS * sigma2_63)
    daily = sigma2_63 if strategy.variance == "naive" else har_variance
    return decision.ratio(mu, RISK_SESSIONS * np.broadcast_to(daily, np.shape(mu)))


def exposures(data: Dataset, r: np.ndarray) -> list[pd.DataFrame]:
    """Positions from ratios ``r`` (paths x rows, or one row vector): one frame per path,
    indexed by the schedule's decisions, with the universe's assets as columns. Each asset
    on each path is a separate series for the decision layer."""
    r = np.atleast_2d(np.asarray(r, dtype="float64"))
    n_paths = r.shape[0]
    assets = data.universe.daily.columns
    n_assets = len(assets)
    stacked = np.full((len(data.schedule), n_paths * n_assets), np.nan)
    dates, codes = data.decision_codes, data.asset_codes
    if (dates < 0).any():
        raise ValueError("every row's decision must be in the schedule")
    for p in range(n_paths):
        stacked[dates, p * n_assets + codes] = r[p]
    positions = decision.hysteresis(decision.targets(stacked))
    return [
        pd.DataFrame(
            positions[:, p * n_assets : (p + 1) * n_assets],
            index=data.schedule.decisions,
            columns=assets,
        )
        for p in range(n_paths)
    ]
