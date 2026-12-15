"""The features of docs/PREREGISTRATION.md §4, from daily total returns up to and including
each decision's session.

Notation as in the pre-registration: l_j is a daily log return, P_j the total-return level,
sigma_k the root mean square of the k log returns up to the session (not demeaned). Every
feature measured on an asset is in units of its own risk, except ``beta`` and the display-only
``vol_level``, so one model can serve assets of any volatility.

* **P** (the asset's own prices): momentum over 1, 3, 6 and 12-1 months; distance from the
  50- and 200-session averages; distance from the 52-week high and from the stretch's peak;
  short- and long-run volatility regimes; the downside share of volatility.
* **K** (its market): the market's own 12-1 momentum, 200-session gap, volatility regime and
  drawdown; the asset's beta and idiosyncratic share over 252 sessions; its 6-month momentum
  relative to the market's.
* **M** (US macro, FRED, the same for every asset): log VIX, the Baa credit spread and its
  63-session change, the 10y-2y term spread, the 252-session change in the 3-month bill rate.
  Each value is the one public at 18:00 New York time on the session (``nvtrack.pit``).

Each asset's data is split into unbroken stretches (a missing day ends one); every window
lies inside one stretch, and a decision gets a row only once ``WARMUP`` sessions of its stretch
precede it. Nothing after a session is used for that session's features: the tests recompute
them on data cut off at each session and require identical values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nvtrack.baselines import WARMUP, segments
from nvtrack.marketcal import decision_time

SESSIONS_PER_YEAR = 252

P_FEATURES = (
    "mom_1m",
    "mom_3m",
    "mom_6m",
    "mom_12_1",
    "sma50_gap",
    "sma200_gap",
    "high_52w",
    "drawdown",
    "vol_short",
    "vol_long",
    "downside",
)
K_FEATURES = (
    "mkt_mom_12_1",
    "mkt_sma200_gap",
    "mkt_vol_short",
    "mkt_drawdown",
    "beta",
    "idio",
    "rel_mom_6m",
)
M_FEATURES = ("vix", "credit", "credit_change", "term", "bill_change")
FEATURE_SETS = {
    "P": P_FEATURES,
    "PK": P_FEATURES + K_FEATURES,
    "PKM": P_FEATURES + K_FEATURES + M_FEATURES,
}
DISPLAY_FEATURES = ("vol_level",)
# the variance inputs of the HAR model; sigma2_63 also scales the mean models' target
HELPERS = ("sigma2_5", "sigma2_21", "sigma2_63")
# FRED series behind the M features
MACRO_SERIES = {"vix": "VIXCLS", "credit": "BAA10Y", "term": "T10Y2Y", "bill": "DTB3"}


def _window_sums(values: np.ndarray, k: int) -> np.ndarray:
    """Sum of the k values ending at each position (NaN for the first k - 1)."""
    out = np.full(values.size, np.nan)
    if values.size >= k:
        cs = np.concatenate([[0.0], np.cumsum(values)])
        out[k - 1 :] = cs[k:] - cs[:-k]
    return out


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def _log(values: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(values)
    out[~np.isfinite(out)] = np.nan
    return out


def stretch_features(returns: np.ndarray) -> dict[str, np.ndarray]:
    """P features, ``vol_level``, the helpers and ``mom_6m``'s ingredients at every session of
    one unbroken stretch of daily simple returns (NaN where the history is too short)."""
    r = np.asarray(returns, dtype="float64")
    if not np.isfinite(r).all():
        raise ValueError("a stretch must hold no missing returns")
    if (r <= -1.0).any():
        raise ValueError("a daily return of -100% or worse has no log")
    lr = np.log1p(r)
    square = lr**2
    sigma2 = {k: _window_sums(square, k) / k for k in (5, 21, 63, 252)}
    sigma = {k: np.sqrt(v) for k, v in sigma2.items()}
    s252 = sigma[252]
    log_level = np.cumsum(lr)
    out: dict[str, np.ndarray] = {}
    for name, k in (("mom_1m", 21), ("mom_3m", 63), ("mom_6m", 126)):
        out[name] = _divide(_window_sums(lr, k), s252 * np.sqrt(k))
    skip = np.full(r.size, np.nan)  # sum from session n-251 to n-21: 231 returns
    if r.size >= 252:
        cs = np.concatenate([[0.0], np.cumsum(lr)])
        n = np.arange(251, r.size)
        skip[n] = cs[n - 20] - cs[n - 251]
    out["mom_12_1"] = _divide(skip, s252 * np.sqrt(231))
    level = pd.Series(np.exp(log_level))
    for name, k in (("sma50_gap", 50), ("sma200_gap", 200)):
        average = level.rolling(k, min_periods=k).mean().to_numpy()
        out[name] = _divide(log_level - _log(average), s252 * np.sqrt(k))
    high = pd.Series(log_level).rolling(252, min_periods=252).max().to_numpy()
    out["high_52w"] = _divide(log_level - high, s252 * np.sqrt(252))
    out["drawdown"] = _divide(log_level - np.maximum.accumulate(log_level), s252 * np.sqrt(252))
    out["vol_short"] = _log(_divide(sigma[21], s252))
    typical = pd.Series(s252).expanding(min_periods=1).median().to_numpy()
    out["vol_long"] = _log(_divide(s252, typical))
    downside = np.sqrt(_window_sums(np.minimum(lr, 0.0) ** 2, 63) / 63)
    out["downside"] = _divide(downside, sigma[63])
    out["vol_level"] = _log(sigma[63] * np.sqrt(SESSIONS_PER_YEAR))
    for k in (5, 21, 63):
        out[f"sigma2_{k}"] = sigma2[k]
    return out


def _by_stretch(returns: pd.Series) -> tuple[pd.DataFrame, np.ndarray]:
    """Stretch features at every session of a daily series, and each session's position in
    its stretch (-1 where the return is missing)."""
    values = returns.to_numpy(dtype="float64")
    columns = [*P_FEATURES, *DISPLAY_FEATURES, *HELPERS]
    out = np.full((values.size, len(columns)), np.nan)
    position = np.full(values.size, -1)
    for start, stop in segments(np.isfinite(values)):
        found = stretch_features(values[start:stop])
        for c, name in enumerate(columns):
            out[start:stop, c] = found[name]
        position[start:stop] = np.arange(stop - start)
    return pd.DataFrame(out, index=returns.index, columns=columns), position


def _rolling_beta(asset: np.ndarray, market: np.ndarray, k: int = 252) -> tuple[np.ndarray, ...]:
    """Slope of ``asset`` on ``market`` and 1 - their squared correlation over the k sessions
    to each date; NaN unless all k pairs exist."""
    valid = np.isfinite(asset) & np.isfinite(market)
    x = np.where(valid, market, 0.0)
    y = np.where(valid, asset, 0.0)
    count = _window_sums(valid.astype("float64"), k)
    sx, sy = _window_sums(x, k), _window_sums(y, k)
    sxx, syy, sxy = _window_sums(x * x, k), _window_sums(y * y, k), _window_sums(x * y, k)
    full = count == k
    cov = sxy - sx * sy / k
    var_x = sxx - sx * sx / k
    var_y = syy - sy * sy / k
    beta = np.where(full, _divide(cov, var_x), np.nan)
    idio = np.where(full, 1.0 - _divide(cov * cov, var_x * var_y), np.nan)
    return beta, idio


def asset_frame(returns: pd.Series, market: pd.Series) -> pd.DataFrame:
    """Every P, K, display and helper column at each session of the asset's daily returns,
    plus ``position`` (the session's place in its unbroken stretch; -1 if missing). ``market``
    is the market context's daily returns; sessions it lacks give NaN K features."""
    own, position = _by_stretch(returns)
    mkt_own, _ = _by_stretch(market)  # the market's own stretches and history
    mkt_own = mkt_own.reindex(returns.index)
    frame = own.copy()
    mkt_6m = mkt_own["mom_6m"].to_numpy()
    frame["mkt_mom_12_1"] = mkt_own["mom_12_1"]
    frame["mkt_sma200_gap"] = mkt_own["sma200_gap"]
    frame["mkt_vol_short"] = mkt_own["vol_short"]
    frame["mkt_drawdown"] = mkt_own["drawdown"]
    asset_log = np.log1p(returns.to_numpy(dtype="float64"))
    market_log = np.log1p(market.reindex(returns.index).to_numpy(dtype="float64"))
    beta = np.full(len(returns), np.nan)
    idio = np.full(len(returns), np.nan)
    for start, stop in segments(np.isfinite(asset_log)):
        b, i = _rolling_beta(asset_log[start:stop], market_log[start:stop])
        beta[start:stop], idio[start:stop] = b, i
    frame["beta"] = beta
    frame["idio"] = idio
    frame["rel_mom_6m"] = own["mom_6m"].to_numpy() - mkt_6m
    frame["position"] = position
    return frame


def macro_frame(fred: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """The M features at each session: every FRED value as public at 18:00 New York time that
    day (the newest observation, in its newest revision public by then); NaN before a series
    starts. ``fred`` is the point-in-time FRED dataset."""
    days = pd.DatetimeIndex(sessions)
    when = pd.DatetimeIndex(decision_time(days))
    raw = {}
    for name, field in MACRO_SERIES.items():
        rows = fred.loc[(fred["entity"] == "FRED") & (fred["field"] == field)]
        raw[name] = _as_of_series(rows, when)
    frame = pd.DataFrame(index=days)
    frame["vix"] = _log(raw["vix"])
    frame["credit"] = raw["credit"]
    frame["credit_change"] = raw["credit"] - _lagged(raw["credit"], 63)
    frame["term"] = raw["term"]
    frame["bill_change"] = raw["bill"] - _lagged(raw["bill"], 252)
    return frame


def _lagged(values: np.ndarray, k: int) -> np.ndarray:
    out = np.full(values.size, np.nan)
    out[k:] = values[:-k]
    return out


def _as_of_series(rows: pd.DataFrame, when: pd.DatetimeIndex) -> np.ndarray:
    """For each query time, the value of the latest observation public by then (the newest
    revision of it public by then)."""
    out = np.full(len(when), np.nan)
    if rows.empty:
        return out
    ordered = rows.sort_values(["available_at", "period_end"], kind="mergesort")
    available = pd.DatetimeIndex(ordered["available_at"]).as_unit("us").asi8
    period = pd.DatetimeIndex(ordered["period_end"]).as_unit("us").asi8
    values = ordered["value"].to_numpy(dtype="float64")
    newest = np.maximum.accumulate(period)
    # the last row (latest public) holding the newest period seen so far
    latest = np.maximum.accumulate(np.where(period == newest, np.arange(period.size), -1))
    query = when.tz_convert("UTC").as_unit("us").asi8
    visible = np.searchsorted(available, query, side="right") - 1
    found = visible >= 0
    out[found] = values[latest[visible[found]]]
    return out


def decision_rows(
    frame: pd.DataFrame, decisions: pd.DatetimeIndex, macro: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One asset's rows at the decision sessions where at least ``WARMUP`` sessions of its
    unbroken stretch precede the decision, with the M features joined if given."""
    at = frame.reindex(decisions)
    keep = at["position"].fillna(-1).to_numpy() >= WARMUP
    rows = at.loc[keep].drop(columns="position")
    if macro is not None:
        rows = rows.join(macro.reindex(rows.index))
    return rows
