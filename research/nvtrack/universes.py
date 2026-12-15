"""Research universes (PLAN.md §7.2) as daily total returns, and the daily risk-free rate.

* U1: the Ken French 49 industry portfolios (value-weighted), daily since July 1926.
* U3: NVDA, from Yahoo's split- and dividend-adjusted close.

U2, the point-in-time semiconductor universe, needs delisted prices from Tiingo (a free
account) and isn't built yet.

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


def risk_free(root: str | Path | None = None) -> pd.Series:
    """Daily T-bill return on the industry file's sessions, from the monthly factors file.
    Sessions in months the factors file doesn't reach yet are dropped."""
    path = _root(root) / "u1" / "french_factors_monthly.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python -m nvtrack.ingest french")
    monthly = pd.read_parquet(path)["RF"]
    return french.daily_risk_free(monthly, u1_sessions(root)).dropna()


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
