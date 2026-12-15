import numpy as np
import pandas as pd
import pytest

from nvtrack import dataset, experiment, models, strategies
from nvtrack.pit import store

DAYS = pd.bdate_range("2000-01-03", periods=2600).as_unit("us")


@pytest.fixture(scope="module")
def data(make_universe):
    return dataset.build(make_universe("A", 3, DAYS, 1), store.empty())


def test_rows_are_sorted_and_carry_features_and_labels(data):
    rows = data.rows
    assert rows["decision"].is_monotonic_increasing
    assert (rows.groupby("decision")["code"].apply(lambda c: c.is_monotonic_increasing)).all()
    assert set(experiment.COLUMNS) <= set(rows.columns)
    risk = np.sqrt(63 * rows["sigma2_63"])
    assert np.allclose(rows["y_sr"], rows["y_ret"] / risk, equal_nan=True)
    assert (rows["label_end"] >= rows["decision"]).all()
    assert rows[list(experiment.COLUMNS[-6:-1])].isna().all().all()  # no FRED data given
    assert (data.decision_codes >= 0).all()


def test_mean_forecasts_match_single_fits(data):
    arrays = experiment.Arrays.of(data)
    train = np.arange(len(data.rows) // 2)
    test = np.arange(len(data.rows) // 2, len(data.rows))
    together = experiment.mean_forecasts(arrays.x, arrays.y_sr, train, arrays.x[test])
    usable = train[np.isfinite(arrays.y_sr[train])]
    y = models.clip_target(arrays.y_sr[usable])
    for j, spec in enumerate(experiment.MEAN_SPECS):
        if spec.kind == "zero":
            assert np.all(together[:, j] == y.mean())
            continue
        cols = experiment.SET_COLUMNS[spec.features]
        scaler = models.Standardizer().fit(arrays.x[np.ix_(usable, cols)])
        z = scaler.transform(arrays.x[np.ix_(usable, cols)])
        single, _ = models.fit_predict_mean(spec, z, y, scaler.transform(arrays.x[test][:, cols]))
        assert np.array_equal(together[:, j], single), spec.name


def test_parallel_fits_equal_serial_ones(data):
    arrays = experiment.Arrays.of(data)
    splits = experiment.walk_forward(data)[:3]
    serial = experiment.fit_means(arrays, splits, workers=1)
    parallel = experiment.fit_means(arrays, splits, workers=2)
    for a, b in zip(serial.test, parallel.test, strict=True):
        assert np.array_equal(a, b)


def test_walk_forward_trains_only_on_finished_labels(data):
    splits = experiment.walk_forward(data)
    times, ends = data.times, data.label_end
    for split in splits:
        first = times[split.test].min()
        assert (ends[split.train] <= first).all() and (times[split.train] < first).all()
    starts = experiment.refit_starts(data, splits)
    which = experiment.latest_refit(starts, times)
    for s, split in enumerate(splits):
        assert (which[split.test] == s).all()
    assert (which[times < starts[0]] == -1).all()


def test_har_needs_enough_rows_per_asset(data):
    har = experiment.HarArrays.of(data)
    codes = data.asset_codes
    test = np.flatnonzero(data.times >= data.times[len(data.times) // 2])
    few = np.flatnonzero((codes == 0) & (data.times < data.times[len(data.times) // 2]))[:100]
    many = np.flatnonzero((codes == 1) & (data.times < data.times[len(data.times) // 2]))
    variance, log_fit, fitted = experiment.fit_har(har, np.concatenate([few, many]), test)
    assert fitted == 1
    assert np.isnan(variance[codes[test] == 0]).all() and np.isnan(variance[codes[test] == 2]).all()
    own = many[np.isfinite(har.y_rv[many])]
    fit = models.fit_har(har.design[own], har.y_rv[own])
    where = codes[test] == 1
    assert np.allclose(variance[where], fit.forecast(har.design[test[where]]))
    assert np.allclose(log_fit[where], fit.log_fit(har.design[test[where]]))


def test_canaries_are_noise_of_the_right_kind(data):
    noise = experiment.canary_columns(data)
    assert noise.shape == (len(data.rows), 3)
    assert np.array_equal(noise, experiment.canary_columns(data))
    rows = data.rows.assign(iid=noise[:, 0], own=noise[:, 1], shared=noise[:, 2])
    assert rows.groupby("decision")["shared"].nunique().max() == 1  # one value per date
    asset = rows.loc[rows["code"] == 0, "own"].to_numpy()
    assert np.corrcoef(asset[1:], asset[:-1])[0, 1] > 0.9
    assert abs(np.corrcoef(noise[1:, 0], noise[:-1, 0])[0, 1]) < 0.1


def test_canary_refit_ranks_the_noise_among_the_features(data):
    arrays = experiment.Arrays.of(data, extra=experiment.canary_columns(data))
    split = experiment.walk_forward(data)[0]
    spec = models.MeanSpec("ridge", "P", lam=1.0)
    forecast, ranks = experiment.canary_forecasts(
        arrays.x, arrays.y_sr, split.train, split.test, spec
    )
    assert forecast.shape == (split.test.size,)
    assert ranks.shape == (3,) and ((ranks >= 1) & (ranks <= 14)).all()


# --- strategies -----------------------------------------------------------------------------


def test_the_26_strategies_and_their_names():
    base = strategies.base_strategies()
    names = [s.name for s in base]
    assert len(names) == len(set(names)) == 23
    assert names[:2] == ["zero+naive", "zero+har"]
    assert {"ridge-1-PK+har", "lgbm-8x300-P+har", "ridge-0.1-PKM+har"} <= set(names)
    by_name = {s.name: s for s in base}
    ridge, lgbm = by_name["ridge-0.1-P+har"], by_name["lgbm-4x100-P+har"]
    combined = strategies.ens("P", ridge, lgbm)
    assert combined.name == "ens-P+har" and combined.means == (ridge.mean_name, lgbm.mean_name)
    with pytest.raises(ValueError):
        strategies.ens("PK", ridge, lgbm)


def test_selection_breaks_ties_as_registered():
    base = strategies.base_strategies()
    by_name = {s.name: s for s in base}
    flat = dict.fromkeys(by_name, 0.0)
    assert strategies.choose(base, flat).name == "zero+naive"
    ridge_p = [by_name[f"ridge-{lam}-P+har"] for lam in ("0.1", "1", "10")]
    assert strategies.choose(ridge_p, flat).name == "ridge-10-P+har"  # larger penalty
    lgbm = [s for s in base if s.kind == "lgbm" and s.features == "P"]
    assert strategies.choose(lgbm, flat).name == "lgbm-4x100-P+har"  # fewer leaves, trees
    scores = flat | {"lgbm-8x300-PKM+har": 0.01}
    assert strategies.choose(base, scores).name == "lgbm-8x300-PKM+har"
    candidates = strategies.selectable(base, strategies.allowed_sets(False, False))
    assert {s.features for s in candidates} == {"", "P"}
    assert strategies.allowed_sets(True, True) == ("P", "PK", "PKM")
    assert strategies.allowed_sets(True, False) == ("P", "PK")


def test_ratios_and_exposures_follow_the_decision_layer(data):
    zero_naive, zero_har = strategies.base_strategies()[:2]
    sigma2 = np.array([1e-4, 4e-4])
    s_hat = np.array([0.2, 0.2])
    naive = strategies.ratios(zero_naive, s_hat, sigma2, np.array([9.0, 9.0]))
    assert np.allclose(naive, 0.2 / np.sqrt(63 * sigma2))
    har = strategies.ratios(zero_har, s_hat, sigma2, np.array([2e-4, 2e-4]))
    assert np.allclose(har, 0.2 * np.sqrt(63 * sigma2) / (63 * 2e-4))
    n = len(data.rows)
    r = np.vstack([np.ones(n), np.where(data.asset_codes == 1, np.nan, 1.0)])
    frames = strategies.exposures(data, r)
    assert len(frames) == 2 and frames[0].index.equals(data.schedule.decisions)
    held = frames[0].stack().dropna()
    assert set(held.unique()) == {1.0}
    assert frames[1][data.universe.daily.columns[1]].isna().all()
