import numpy as np
import pytest
import statsmodels.api as sm

from nvtrack import decision, models


def test_standardizer_uses_training_values_and_neutralises_the_rest():
    train = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, np.nan], [np.nan, 5.0, np.nan]])
    scaler = models.Standardizer().fit(train)
    z = scaler.transform(np.array([[2.0, 9.0, 1.0], [100.0, 5.0, 2.0], [np.nan, 1.0, 3.0]]))
    assert z[0, 0] == pytest.approx(0.0)
    assert z[1, 0] == models.FEATURE_CLIP  # clipped
    assert z[2, 0] == 0.0  # missing: the training mean
    assert (z[:, 1] == 0).all() and (z[:, 2] == 0).all()  # no variation / no data in training


def test_ridge_solves_its_objective():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((500, 4))
    y = 0.3 + z @ np.array([0.5, -0.2, 0.0, 0.1]) + rng.standard_normal(500)
    intercept, coef = models.fit_ridge(z, y, 1.0)
    residual = y - intercept - z @ coef
    assert abs(residual.mean()) < 1e-12  # unpenalised intercept
    gradient = -2 * z.T @ residual / len(y) + 2 * 1.0 * coef
    assert np.allclose(gradient, 0.0, atol=1e-12)
    ols = np.linalg.lstsq(np.column_stack([np.ones(500), z]), y, rcond=None)[0]
    assert np.allclose(models.fit_ridge(z, y, 1e-12)[1], ols[1:], atol=1e-8)


def test_mean_models_fit_and_forecast():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((3000, 3))
    y = 0.4 * z[:, 0] + rng.standard_normal(3000)
    for spec in [
        models.MeanSpec("zero"),
        models.MeanSpec("ridge", "P", lam=0.1),
        models.MeanSpec("lgbm", "P", leaves=4, trees=100),
    ]:
        forecast, _ = models.fit_predict_mean(spec, z, y, z[:10])
        again, _ = models.fit_predict_mean(spec, z, y, z[:10])
        assert forecast.shape == (10,) and np.array_equal(forecast, again)
    assert models.fit_predict_mean(models.MeanSpec("zero"), z, y, z[:2])[0][0] == y.mean()


def test_the_menu_matches_the_pre_registration():
    menu = models.mean_menu()
    assert len(menu) == 1 + 3 * (3 + 4)
    names = {spec.name for spec in menu}
    assert {"zero", "ridge-0.1-P", "ridge-10-PKM", "lgbm-8x300-PK"} <= names
    params = models.MeanSpec("lgbm", "P", leaves=8, trees=300).params()
    assert params["num_leaves"] == 8 and params["n_estimators"] == 300
    assert params["max_depth"] == 3 and params["lambda_l2"] == 10.0


def test_logistic_matches_an_unpenalised_fit_and_shrinks_with_lambda():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((4000, 2))
    p = 1 / (1 + np.exp(-(0.3 + z @ np.array([0.8, -0.5]))))
    y = (rng.random(4000) < p).astype(float)
    intercept, coef = models.fit_logistic(z, y, 0.0)
    reference = sm.Logit(y, sm.add_constant(z)).fit(disp=0).params
    assert np.allclose([intercept, *coef], reference, atol=1e-4)
    _, shrunk = models.fit_logistic(z, y, 0.1)
    assert np.abs(shrunk).sum() < np.abs(coef).sum()
    probs = models.predict_logistic(z[:5], intercept, coef)
    assert ((probs > 0) & (probs < 1)).all()


def test_har_recovers_its_coefficients():
    rng = np.random.default_rng(3)
    s5, s21, s63 = (np.exp(rng.normal(-9, 0.5, 2000)) for _ in range(3))
    design = models.har_design(s5, s21, s63)
    truth = np.array([-1.0, 0.2, 0.3, 0.4])
    y = np.exp(design @ truth + rng.normal(0, 0.3, 2000))
    fit = models.fit_har(design, y)
    assert np.allclose(fit.coef, truth, atol=0.05)
    assert fit.residual_variance == pytest.approx(0.09, rel=0.1)
    assert np.allclose(fit.forecast(design[:3]), np.exp(design[:3] @ fit.coef + 0.045), rtol=0.01)
    assert np.isfinite(models.har_design(np.zeros(1), np.ones(1), np.ones(1))).all()  # floored


def test_decision_targets_round_to_steps_against_the_running_median():
    ratio = np.full((60, 1), 2.0)
    ratio[55] = 1.0  # half the normal
    ratio[56] = 0.25  # an eighth: rounds half up to 25%
    ratio[57] = 0.24  # just under: rounds to 0
    ratio[58] = -1.0
    got = decision.targets(ratio, min_normal=52)
    assert np.isnan(got[:51]).all() and got[51, 0] == 1.0
    assert got[55, 0] == 0.5 and got[56, 0] == 0.25 and got[57, 0] == 0.0 and got[58, 0] == 0.0
    negative = decision.targets(np.full((60, 1), -1.0), min_normal=52)
    assert (negative[51:] == 0).all()  # a normal at or below zero: never hold


def test_hysteresis_needs_two_decisions_away_from_the_position():
    target = np.array([[1.0], [1.0], [0.5], [1.0], [0.5], [0.5], [0.75], [np.nan], [0.25], [1.0]])
    got = decision.hysteresis(target)[:, 0]
    # 0.75 at the seventh decision differs from the position (0.5) only once: the previous
    # target equalled it. After the gap the stretch restarts at its first target.
    expected = [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, np.nan, 0.25, 0.25]
    assert np.allclose(got, expected, equal_nan=True)


def test_hysteresis_moves_to_the_latest_target_and_keeps_columns_apart():
    target = np.array([[1.0, 0.0], [0.5, 0.0], [0.75, 0.25], [0.75, 0.0], [0.5, 0.0]])
    got = decision.hysteresis(target)
    assert np.allclose(got[:, 0], [1.0, 1.0, 0.75, 0.75, 0.75])  # two away from 1: to 0.75
    assert np.allclose(got[:, 1], [0.0, 0.0, 0.0, 0.0, 0.0])  # a single 25% blip is ignored


def test_ratio_needs_positive_variance():
    got = decision.ratio(np.array([1.0, 1.0, np.nan, 2.0]), np.array([2.0, 0.0, 1.0, -1.0]))
    assert got[0] == 0.5 and np.isnan(got[1:]).all()


def test_lgbm_first_trees_are_the_shorter_model():
    rng = np.random.default_rng(4)
    z = rng.standard_normal((3000, 5))
    y = 0.3 * z[:, 0] - 0.2 * z[:, 1] * z[:, 2] + rng.standard_normal(3000)
    for leaves in (4, 8):
        long = models.fit_lgbm(z, y, leaves, 300)
        short = models.fit_lgbm(z, y, leaves, 100)
        assert np.array_equal(long.predict(z[:50], num_iteration=100), short.predict(z[:50]))


def test_decision_targets_use_only_the_past():
    rng = np.random.default_rng(6)
    r = rng.normal(1.0, 1.0, (300, 3))
    r[rng.random(r.shape) < 0.05] = np.nan
    full = decision.exposures(r, np.ones_like(r))
    for cut in (60, 151, 299):
        part = decision.exposures(r[:cut], np.ones_like(r[:cut]))
        assert np.array_equal(part, full[:cut], equal_nan=True)
