import numpy as np
import pandas as pd
import pytest

from nvtrack import features
from nvtrack.baselines import WARMUP
from nvtrack.validation.synthetic import garch_t_returns


def _series(n: int, seed: int, start: str = "2000-01-03") -> pd.Series:
    days = pd.bdate_range(start, periods=n).as_unit("us")
    return pd.Series(garch_t_returns(n, seed=seed)[:, 0], index=days)


@pytest.fixture(scope="module")
def pair() -> tuple[pd.Series, pd.Series]:
    market = _series(900, seed=1)
    asset = 1.3 * market + _series(900, seed=2) * 0.8
    asset.iloc[400] = np.nan  # a gap: a new stretch starts after it
    return asset, market


def test_features_use_nothing_after_their_session(pair):
    asset, market = pair
    full = features.asset_frame(asset, market)
    for t in [260, 399, 401, 700, 899]:
        cut = features.asset_frame(asset.iloc[: t + 1], market.iloc[: t + 1])
        expected, got = full.iloc[t], cut.iloc[t]
        assert np.allclose(
            got.to_numpy(float), expected.to_numpy(float), rtol=0, atol=1e-12, equal_nan=True
        ), t


def test_values_match_their_definitions(pair):
    asset, market = pair
    frame = features.asset_frame(asset, market)
    n = 380  # inside the first stretch, past the warm-up
    lr = np.log1p(asset.to_numpy()[: n + 1])
    s252 = np.sqrt(np.mean(lr[-252:] ** 2))
    row = frame.iloc[n]
    assert row["mom_1m"] == pytest.approx(lr[-21:].sum() / (s252 * np.sqrt(21)), rel=1e-10)
    assert row["mom_12_1"] == pytest.approx(
        lr[n - 251 : n - 20].sum() / (s252 * np.sqrt(231)), rel=1e-10
    )
    level = np.exp(np.cumsum(lr))
    gap = np.log(level[-1] / level[-200:].mean()) / (s252 * np.sqrt(200))
    assert row["sma200_gap"] == pytest.approx(gap, rel=1e-9)
    assert row["high_52w"] == pytest.approx(
        np.log(level[-1] / level[-252:].max()) / (s252 * np.sqrt(252)), rel=1e-10
    )
    assert row["drawdown"] == pytest.approx(
        np.log(level[-1] / level.max()) / (s252 * np.sqrt(252)), rel=1e-10
    )
    assert row["sigma2_63"] == pytest.approx(np.mean(lr[-63:] ** 2), rel=1e-10)
    assert row["vol_short"] == pytest.approx(
        np.log(np.sqrt(np.mean(lr[-21:] ** 2)) / s252), rel=1e-10
    )
    down = np.sqrt(np.mean(np.minimum(lr[-63:], 0) ** 2)) / np.sqrt(np.mean(lr[-63:] ** 2))
    assert row["downside"] == pytest.approx(down, rel=1e-10)
    m = np.log1p(market.to_numpy()[n - 251 : n + 1])
    a = lr[-252:]
    slope = np.cov(a, m)[0, 1] / np.var(m, ddof=1)
    assert row["beta"] == pytest.approx(slope, rel=1e-8)
    assert row["idio"] == pytest.approx(1 - np.corrcoef(a, m)[0, 1] ** 2, rel=1e-8)


def test_a_gap_restarts_every_window(pair):
    asset, market = pair
    frame = features.asset_frame(asset, market)
    assert frame["position"].iloc[400] == -1
    assert frame["position"].iloc[401] == 0
    assert np.isfinite(frame["sigma2_21"].iloc[401 + 20])  # 21 returns into the new stretch
    assert np.isnan(frame["sigma2_21"].iloc[401 + 19])
    assert np.isnan(frame["mom_1m"].iloc[401 + 250])  # scaled by sigma_252: 252 returns needed
    assert np.isfinite(frame["mom_1m"].iloc[401 + 251])
    assert np.isnan(frame["vol_long"].iloc[401 + 250])
    assert np.isfinite(frame["vol_long"].iloc[401 + 251])


def test_an_asset_identical_to_its_market_has_beta_one(pair):
    _, market = pair
    frame = features.asset_frame(market, market)
    later = frame.iloc[300:]
    assert np.allclose(later["beta"], 1.0)
    assert np.allclose(later["idio"], 0.0, atol=1e-12)
    assert np.allclose(later["rel_mom_6m"], 0.0)
    assert np.allclose(later["mkt_drawdown"], later["drawdown"])


def test_decision_rows_need_the_warm_up(pair):
    asset, market = pair
    frame = features.asset_frame(asset, market)
    decisions = asset.index[[100, WARMUP - 1, WARMUP, 399, 401, 401 + WARMUP]]
    rows = features.decision_rows(frame, decisions)
    assert list(rows.index) == [asset.index[WARMUP], asset.index[399], asset.index[401 + WARMUP]]


def _fred(rows: list[tuple[str, str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity": "FRED",
            "field": [r[0] for r in rows],
            "period_start": pd.NaT,
            "period_end": pd.to_datetime([r[1] for r in rows]).as_unit("us"),
            "value": [r[3] for r in rows],
            "available_at": pd.to_datetime([r[2] for r in rows], utc=True).as_unit("us"),
            "source": "fred",
            "source_ref": "test",
        }
    )


def test_macro_values_are_those_public_at_the_decision():
    fred = _fred(
        [
            ("VIXCLS", "2020-03-02", "2020-03-03 22:00", 20.0),
            ("VIXCLS", "2020-03-03", "2020-03-04 22:00", 25.0),
            # a late revision of the 2 March value: newer period wins once it is public
            ("VIXCLS", "2020-03-02", "2020-03-05 22:00", 21.0),
            ("BAA10Y", "2020-03-02", "2020-03-04 22:00", 2.0),
        ]
    )
    sessions = pd.DatetimeIndex(["2020-03-03", "2020-03-04", "2020-03-05"]).as_unit("us")
    macro = features.macro_frame(fred, sessions)
    # decisions at 18:00 New York = 23:00 UTC in March before the DST change
    assert macro["vix"].tolist() == pytest.approx([np.log(20.0), np.log(25.0), np.log(25.0)])
    assert np.isnan(macro["credit"].iloc[0])
    assert macro["credit"].iloc[1:].tolist() == [2.0, 2.0]
    assert macro[["term", "bill_change"]].isna().all().all()  # series not given: missing


def test_macro_revision_of_the_newest_period_is_used():
    fred = _fred(
        [
            ("DTB3", "2020-03-02", "2020-03-03 22:00", 1.0),
            ("DTB3", "2020-03-02", "2020-03-04 22:00", 1.5),
        ]
    )
    sessions = pd.DatetimeIndex(["2020-03-03", "2020-03-04"]).as_unit("us")
    found = features._as_of_series(
        fred.loc[fred["field"] == "DTB3"], pd.DatetimeIndex(features.decision_time(sessions))
    )
    assert found.tolist() == [1.0, 1.5]
