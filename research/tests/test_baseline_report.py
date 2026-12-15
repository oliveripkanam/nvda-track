import re
import warnings

import numpy as np
import pandas as pd
import pytest

from nvtrack import baseline_report as br
from nvtrack import baselines
from nvtrack.universes import DEVELOPMENT_END
from nvtrack.validation.registry import TrialRegistry

N_SETTINGS = 1 + len(br.STRESS)


def universe(code: str, assets: tuple[str, ...], seed: int, focus: str | None = None):
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2005-01-03", periods=1200)
    daily = pd.DataFrame(
        rng.standard_t(5, (len(sessions), len(assets))) * 0.012 + 0.0004,
        index=sessions,
        columns=list(assets),
    )
    return br.Universe(code, "synthetic", daily, pd.Series(0.00008, index=sessions), focus)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    registry = TrialRegistry(tmp_path_factory.mktemp("registry") / "trials.jsonl")
    panels = [
        universe("U9", ("a", "b", "Chips"), seed=0, focus="Chips"),
        universe("U8", ("x",), seed=1),
    ]
    text = br.report(panels, registry=registry, reps=60, n_paths=20, seed=3)
    return text, registry, panels


def test_every_configuration_is_recorded_once(generated):
    text, registry, panels = generated
    for code in ("U9", "U8"):
        assert registry.count(family=br.FAMILY, universe=code) == len(baselines.RULES)
        stress = registry.count(family=br.STRESS_FAMILY, universe=code)
        assert stress == len(baselines.RULES) * (N_SETTINGS - 1)
    total = registry.verify()
    # running the report again records nothing new and gives the same text
    again = br.report(panels, registry=registry, reps=60, n_paths=20, seed=3)
    assert registry.verify() == total
    assert again == text


def test_trials_carry_the_rule_and_evaluation_settings(generated):
    _, registry, _ = generated
    entry = registry.find(
        family=br.FAMILY,
        name="trailing_stop_25",
        params={"stop": 0.25, "lag": 1, "gamma": 3.0, "cost": 0.001, "warmup_sessions": 252},
        universe="U9",
        split="development",
    )
    assert entry is not None
    assert np.isfinite(entry["metrics"]["timing_value"]) and entry["metrics"]["weeks"] > 100


def test_report_has_every_section(generated):
    text, _, _ = generated
    for heading in (
        "## How the rules are scored",
        "## U9: synthetic",
        "### Timing value",
        "### Tests",
        "### Stress tests: timing value",
        "### Timing value by decade",
        "### Chips on its own",
        "### Timing value by asset",
        "## U8: synthetic",
        "## Trial registry",
    ):
        assert heading in text
    one_asset = text.split("## U8: synthetic")[1]
    assert "Timing value by asset" not in one_asset  # only for a panel
    assert re.search(r"\bnan\b", text, re.IGNORECASE) is None


def test_buy_and_hold_statistics():
    panel_universe = universe("U9", ("a", "b"), seed=4)
    panel, results = br.run_setting(panel_universe)
    stats = br.asset_stats(results[br.HOLD], panel, 3.0)
    assert (stats["exposure"] == 1.0).all() and (stats["turnover"] == 0.0).all()
    assert (stats["timing_value"] == 0.0).all()
    weekly = panel.asset["a"][results[br.HOLD].gain["a"].notna()]
    growth = np.prod(1 + weekly.to_numpy()) ** (52 / len(weekly)) - 1
    assert stats.loc["a", "cagr"] == pytest.approx(growth)


def test_annual_mean_interval():
    rng = np.random.default_rng(0)
    series = rng.normal(0.001, 0.01, 500)
    interval = br.annual_mean(series, reps=200, seed=1)
    assert interval.estimate == pytest.approx(52 * series.mean())
    assert interval.low < interval.estimate < interval.high
    flat = br.annual_mean(np.zeros(100), reps=200, seed=1)
    assert flat.estimate == flat.low == flat.high == 0.0


def write_store(root, end: str) -> None:
    days = pd.bdate_range("2019-01-01", end).as_unit("us")
    rng = np.random.default_rng(0)
    (root / "u1").mkdir(parents=True)
    industries = pd.DataFrame(
        rng.normal(0.0004, 0.01, (len(days), 2)), index=days, columns=["Chips", "Food"]
    )
    industries.index.name = "date"
    industries.to_parquet(root / "u1" / "french49_daily_value_weighted.parquet")
    months = pd.date_range("2019-01-01", end, freq="MS").as_unit("us")
    factors = pd.DataFrame(0.001, index=months, columns=["Mkt-RF", "SMB", "HML", "RF"])
    factors.index.name = "month"
    factors.to_parquet(root / "u1" / "french_factors_monthly.parquet")
    (root / "prices" / "yahoo").mkdir(parents=True)
    bars = pd.DataFrame({"date": days, "adjclose": 100 * np.cumprod(1 + industries["Chips"])})
    bars.to_parquet(root / "prices" / "yahoo" / "NVDA.parquet", index=False)


def test_universes_stop_at_the_end_of_development(tmp_path):
    write_store(tmp_path, "2023-06-30")
    loaded = br.load_universes(tmp_path)
    assert [u.code for u in loaded] == ["U1", "U3"]
    for u in loaded:
        assert u.daily.index.max() <= DEVELOPMENT_END
        assert u.risk_free.index.max() <= DEVELOPMENT_END
        assert u.daily.index.max() >= pd.Timestamp("2021-12-30")


def test_rules_that_never_trade_are_left_out_of_spa():
    rng = np.random.default_rng(2)
    gains = pd.DataFrame(rng.normal(0.0, 0.01, (300, 3)), columns=["a", "idle", "b"])
    gains["idle"] = 0.0  # identical to its benchmark every week
    assert list(br.varying(gains).columns) == ["a", "b"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # arch warns if a constant model is included
        pvalue, block = br.spa_pvalue(gains, reps=100, seed=0)
    assert 0.0 <= pvalue <= 1.0 and block >= 1
    pvalue, block = br.spa_pvalue(gains[["idle"]], reps=100, seed=0)
    assert np.isnan(pvalue) and block == 0
