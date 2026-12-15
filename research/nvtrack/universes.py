"""Research universes (PLAN.md §7.2) as daily total returns, and the daily risk-free rate.

* U1: the Ken French 49 industry portfolios (value-weighted), daily since July 1926. Market
  context: the US market (``u1_market``).
* U3: NVDA, from Yahoo's split- and dividend-adjusted close. Market context: SPY.
* U4: the European, Japanese and Asia Pacific ex Japan market portfolios, daily since July
  1990 in US dollars; market context: developed markets. The markets holdout (H2): only
  ``python -m nvtrack.holdout`` opens it (``u4`` refuses otherwise).

U2, the point-in-time semiconductor universe, needs delisted prices from Tiingo (a free
account) and isn't built yet.

Market returns are the factor files' ``Mkt-RF`` plus the daily T-bill rate, the monthly rate
spread over each month's sessions of the asset's own file (docs/PREREGISTRATION.md §2.1).

Everything after ``DEVELOPMENT_END`` is the time holdout (§7.3), opened once after the
pre-registration. ``development`` cuts a frame off there; apply it before computing anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nvtrack import config
from nvtrack.connectors import french
from nvtrack.marketcal import UNIT

DEVELOPMENT_END = pd.Timestamp("2021-12-31")


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else config.data_dir()


def development(frame: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Rows dated on or before ``DEVELOPMENT_END``."""
    return frame.loc[frame.index <= DEVELOPMENT_END]


def u1_returns(root: str | Path | None = None, weighting: str = "value_weighted") -> pd.DataFrame:
    """Daily returns (decimals) of the 49 industries; NaN where an industry has no data."""
    path = _root(root) / "u1" / f"french49_daily_{weighting}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python -m nvtrack.ingest french")
    return pd.read_parquet(path)


def u1_sessions(root: str | Path | None = None) -> pd.DatetimeIndex:
    """The industry file's dates: every session since July 1926 (Saturdays until 1952)."""
    return pd.DatetimeIndex(u1_returns(root).index)


def _stored(path: Path, source: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python -m nvtrack.ingest {source}")
    return pd.read_parquet(path)


def _monthly_risk_free(root: str | Path | None) -> pd.Series:
    return _stored(_root(root) / "u1" / "french_factors_monthly.parquet", "french")["RF"]


def risk_free(root: str | Path | None = None) -> pd.Series:
    """Daily T-bill return on the industry file's sessions, from the monthly factors file.
    Sessions in months the factors file doesn't reach yet are dropped."""
    return french.daily_risk_free(_monthly_risk_free(root), u1_sessions(root)).dropna()


def u1_market(root: str | Path | None = None) -> pd.Series:
    """The US market's daily total return on U1's sessions (where the T-bill rate is known):
    ``Mkt-RF`` from the daily factors file plus ``risk_free``."""
    factors = _stored(_root(root) / "u1" / "french_factors_daily_us.parquet", "french")
    if not factors.index.equals(u1_sessions(root)):
        raise ValueError("the US factors file and the industry file have different sessions")
    rf = risk_free(root)
    return (factors["Mkt-RF"].reindex(rf.index) + rf).rename("market")


def price_returns(symbol: str, root: str | Path | None = None) -> pd.Series:
    """Daily total returns of a Yahoo symbol from its adjusted close, indexed by session date
    (the first session, which has no previous close, is dropped)."""
    safe = "".join(c if c.isalnum() else "_" for c in symbol.upper())
    path = _root(root) / "prices" / "yahoo" / f"{safe}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python -m nvtrack.ingest prices")
    bars = pd.read_parquet(path, columns=["date", "adjclose"])
    close = pd.Series(
        bars["adjclose"].to_numpy(), index=pd.DatetimeIndex(bars["date"]).as_unit(UNIT)
    )
    if not (close.index.is_unique and close.index.is_monotonic_increasing):
        raise ValueError(f"{symbol}: dates are not unique and sorted")
    if not (np.isfinite(close.to_numpy()).all() and (close > 0).all()):
        raise ValueError(f"{symbol}: adjusted closes must be positive")
    return close.pct_change().iloc[1:].rename(symbol)


def u3_returns(root: str | Path | None = None) -> pd.DataFrame:
    """NVDA's daily total returns as a one-column panel."""
    return price_returns("NVDA", root).to_frame()


def u3_market(root: str | Path | None = None) -> pd.Series:
    """SPY's daily total return, NVDA's market context."""
    return price_returns("SPY", root).rename("market")


# --- U4: the markets holdout ---------------------------------------------------------------

U4_REGIONS = ("europe", "japan", "asia_pacific_ex_japan")
U4_CONTEXT = "developed"


class HoldoutLocked(RuntimeError):
    """Holdout data were asked for before the holdout was opened."""


def u4(
    root: str | Path | None = None, *, opened: bool = False
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """U4's daily total returns (one column per region), the daily T-bill rate on its
    sessions, and the developed-markets return (its market context). Every region file
    shares one calendar of weekdays; sessions in months without a T-bill rate are dropped.

    U4 is the markets holdout: this refuses unless ``opened``, which only the holdout runner
    passes."""
    if not opened:
        raise HoldoutLocked("U4 is the markets holdout; only python -m nvtrack.holdout opens it")
    files = {
        region: _stored(_root(root) / "u4" / f"french_factors_daily_{region}.parquet", "markets")
        for region in (*U4_REGIONS, U4_CONTEXT)
    }
    sessions = pd.DatetimeIndex(files[U4_CONTEXT].index)
    for region, frame in files.items():
        if not frame.index.equals(sessions):
            raise ValueError(f"{region}: the regional files must share one calendar")
    rf = french.daily_risk_free(_monthly_risk_free(root), sessions).dropna()
    daily = pd.DataFrame(
        {region: files[region]["Mkt-RF"].reindex(rf.index) + rf for region in U4_REGIONS}
    )
    market = (files[U4_CONTEXT]["Mkt-RF"].reindex(rf.index) + rf).rename("market")
    return daily, rf, market
