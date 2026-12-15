import numpy as np
import pandas as pd
import pytest

from nvtrack import dataset


def synthetic_universe(
    code: str, n_assets: int, days: pd.DatetimeIndex, seed: int
) -> dataset.Universe:
    """Assets that load on a market, with volatility that moves slowly over time."""
    rng = np.random.default_rng(seed)
    n = len(days)
    regime = np.exp(np.cumsum(rng.normal(0.0, 0.03, n)).clip(-1.0, 1.0))
    market = pd.Series(rng.normal(0.0003, 0.008, n) * regime, index=days)
    daily = pd.DataFrame(
        {
            f"{code}{i}": 0.9 * market.to_numpy() + rng.normal(0.0001, 0.008, n) * regime
            for i in range(n_assets)
        },
        index=days,
    )
    rf = pd.Series(0.0001, index=days)
    return dataset.Universe(code, code, daily, rf, market)


@pytest.fixture(scope="session")
def make_universe():
    return synthetic_universe
