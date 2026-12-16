import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nvtrack import dataset, experiment
from nvtrack.holdout import log_loss_skill
from nvtrack.live import model as lm
from nvtrack.marketcal import nyse
from nvtrack.pit import store
from nvtrack.validation.cpcv import average_over_splits

SESSIONS = nyse().sessions.as_unit("us")
DAYS = SESSIONS[SESSIONS >= "1990-01-02"][:3000]  # real NYSE sessions: the refit schedule
LAM = 0.001
DEVELOPMENT = {
    "allowed_sets": ["P"],
    "display": {
        "y_dd": {"development_pass": True, "lambda": LAM},
        "y_up": {"development_pass": False, "lambda": 0.1},
    },
}


@pytest.fixture(scope="module")
def data(make_universe):
    return dataset.build(make_universe("A", 3, DAYS, 7), store.empty())


@pytest.fixture(scope="module")
def nvda():
    """One asset built from a level series, as the daily job sees NVDA (Yahoo's adjusted
    close), so its returns are exactly the level's changes."""
    rng = np.random.default_rng(11)
    regime = np.exp(np.cumsum(rng.normal(0.0, 0.03, len(DAYS))).clip(-1.0, 1.0))
    level = pd.Series(50.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.02, len(DAYS)) * regime))
    level.index = DAYS
    daily = level.pct_change().iloc[1:]
    universe = dataset.Universe(
        "U3", "NVDA", daily.to_frame("NVDA"), pd.Series(0.0001, index=DAYS), daily
    )
    return level, dataset.build(universe, store.empty())


@pytest.fixture(scope="module")
def walked(data):
    main = experiment.Arrays.of(data)
    splits = experiment.walk_forward(data)
    displays = experiment.fit_displays(main, splits, "P", workers=1)
    return main, splits, experiment.refit_starts(data, splits), displays


def column(target: str, part: float | str) -> int:
    """A display forecast's column: a penalty's probabilities, or "base" for the base rate."""
    name = part if isinstance(part, str) else f"{part:g}"
    return experiment.DISPLAY_NAMES.index(f"{target}-{name}")


def test_each_refit_reproduces_the_walk_forward_forecasts(data, walked):
    main, splits, starts, displays = walked
    columns = experiment.display_columns("P")
    assert len(splits) >= 5
    for s, split in enumerate(splits):
        first = pd.Timestamp(starts[s])
        assert np.array_equal(lm.training_rows(data, first), split.train)
        model = lm.fit(data, first, LAM, "P", next_refit=first, refit=s + 1)
        found = model.predict(main.x[np.ix_(split.test, columns)])
        assert np.max(np.abs(found - displays.test[s][:, column("y_dd", LAM)])) <= 1e-12
    assert model.features == (*experiment.P_FEATURES, "vol_level")


def test_the_parameters_survive_a_json_round_trip(data, walked):
    main, _, starts, _ = walked
    model = lm.fit(data, pd.Timestamp(starts[-1]), LAM, "P", next_refit=DAYS[-1], refit=9)
    model = dataclasses.replace(model, reference={DAYS[-5]: 0.25})
    again = lm.DisplayModel.from_json(json.loads(json.dumps(model.to_json())))
    x = main.x[:, experiment.display_columns("P")]
    assert np.array_equal(again.predict(x), model.predict(x))
    assert (again.first_forecast, again.next_refit) == (model.first_forecast, model.next_refit)
    assert (again.refit, again.training_rows) == (9, model.training_rows)
    assert again.reference == {DAYS[-5]: 0.25}


def test_a_damaged_parameter_file_is_refused(data, walked):
    _, _, starts, _ = walked
    good = lm.fit(data, pd.Timestamp(starts[-1]), LAM, "P", next_refit=DAYS[-1], refit=1)
    for change in (
        {"format": 2},
        {"coef": [0.0]},
        {"intercept": float("inf")},
        {"scaler": {**good.to_json()["scaler"], "sd": [0.0] * len(good.features)}},
    ):
        with pytest.raises(lm.ModelRefused):
            lm.DisplayModel.from_json(good.to_json() | change)


def test_nvda_features_are_the_research_rows(nvda, walked, data):
    level, nvda_data = nvda
    _, _, starts, _ = walked
    model = lm.fit(data, pd.Timestamp(starts[-1]), LAM, "P", next_refit=DAYS[-1], refit=1)
    rows = nvda_data.rows.iloc[-20:]
    for _, row in rows.iterrows():
        found = lm.nvda_features(level, row["decision"], model.features)
        assert np.allclose(found[0], row[list(model.features)].to_numpy(dtype="float64"))
    reference = lm.nvda_reference(model, nvda_data)
    assert len(reference) == lm.REFERENCE_WEEKS
    for t, p in reference.items():
        assert abs(model.nvda_probability(level, t) - p) <= 1e-12
    with pytest.raises(lm.ModelRefused, match="no adjusted close"):
        lm.nvda_features(level.iloc[:-1], DAYS[-1], model.features)
    with pytest.raises(lm.ModelRefused, match="unbroken sessions"):
        lm.nvda_features(level.iloc[:100], DAYS[99], model.features)


def test_the_next_refit_is_52_nyse_weekly_decisions_later():
    first = pd.Timestamp("2024-01-05")  # a Friday session
    later = lm.next_refit_after(first)
    decisions = lm.nyse_decisions()
    assert decisions.get_loc(later) - decisions.get_loc(first) == 52
    assert later == pd.Timestamp("2025-01-03")
    assert pd.Timestamp("2024-03-28") in decisions  # Good Friday 2024: the week ends Thursday
    with pytest.raises(lm.ModelRefused, match="isn't a weekly decision"):
        lm.next_refit_after(pd.Timestamp("2024-01-04"))


def test_refits_must_follow_the_nyse_weekly_calendar(walked):
    _, _, starts, _ = walked
    lm.check_schedule([pd.Timestamp(s) for s in starts])
    decisions = lm.nyse_decisions()
    lm.check_schedule(list(decisions[100:400:52]))
    with pytest.raises(lm.ModelRefused, match="52 NYSE weekly decisions apart"):
        lm.check_schedule(list(decisions[100:400:51]))
    with pytest.raises(lm.ModelRefused, match="aren't NYSE weekly decisions"):
        lm.check_schedule([pd.Timestamp("1995-01-04"), pd.Timestamp("1996-01-05")])


def fake_holdout(data, walked) -> dict:
    """What the holdout run would have recorded for this data."""
    _, splits, _, displays = walked
    rows = average_over_splits(splits, displays.test, len(data.rows), allow_untested=True)
    first_h1 = pd.Timestamp(data.times[len(data.times) // 2])
    in_h1 = np.asarray(pd.DatetimeIndex(data.times) >= first_h1)
    skill = {}
    for target in experiment.DISPLAY_TARGETS:
        lam = DEVELOPMENT["display"][target]["lambda"]
        y = data.rows[target].to_numpy(dtype="float64")[in_h1]
        found, _ = log_loss_skill(
            y, rows[in_h1, column(target, lam)], rows[in_h1, column(target, "base")]
        )
        skill[target] = {"skill": {"H1": found}, "shown_as_calibrated": target == "y_dd"}
    return {
        "display": skill,
        "info": {"refits": len(splits), "h1_first_decision": first_h1.strftime("%Y-%m-%d")},
    }


def test_the_one_time_export_reproduces_the_holdout_run(data, nvda, walked):
    _, nvda_data = nvda
    _, splits, starts, _ = walked
    holdout = fake_holdout(data, walked)
    model, verified = lm.verify_and_fit(data, nvda_data, DEVELOPMENT, holdout, workers=1)
    assert verified.skill == {t: holdout["display"][t]["skill"]["H1"] for t in verified.skill}
    assert verified.forecasts_difference <= 1e-12 and verified.refits == len(splits)
    assert model.first_forecast == pd.Timestamp(starts[-1]) and model.refit == len(splits)
    assert model.next_refit == lm.next_refit_after(model.first_forecast)
    assert len(model.reference) == lm.REFERENCE_WEEKS

    wrong = json.loads(json.dumps(holdout))
    wrong["display"]["y_dd"]["skill"]["H1"] += 1e-6
    with pytest.raises(lm.ModelRefused, match="doesn't reproduce"):
        lm.verify_and_fit(data, nvda_data, DEVELOPMENT, wrong, workers=1)
    wrong = json.loads(json.dumps(holdout))
    wrong["info"]["refits"] += 1
    with pytest.raises(lm.ModelRefused, match="walk-forward refits"):
        lm.verify_and_fit(data, nvda_data, DEVELOPMENT, wrong, workers=1)
    wrong = json.loads(json.dumps(holdout))
    wrong["display"]["y_dd"]["shown_as_calibrated"] = False
    with pytest.raises(lm.ModelRefused, match="didn't validate"):
        lm.verify_and_fit(data, nvda_data, DEVELOPMENT, wrong, workers=1)


def test_the_yearly_refit_starts_where_the_schedule_says(data, nvda, walked):
    _, nvda_data = nvda
    _, _, starts, _ = walked
    previous = lm.fit(
        data,
        pd.Timestamp(starts[-2]),
        LAM,
        "P",
        next_refit=pd.Timestamp(starts[-1]),
        refit=4,
    )
    model = lm.refit_due(previous, data, nvda_data, DEVELOPMENT)
    assert model.first_forecast == pd.Timestamp(starts[-1]) and model.refit == 5
    train = lm.training_rows(data, model.first_forecast)
    assert model.training_rows == np.isfinite(data.rows["y_dd"].to_numpy()[train]).sum()
    assert model.next_refit == lm.next_refit_after(model.first_forecast)


def test_the_one_time_export_refuses_to_run_twice(tmp_path):
    out = tmp_path / "display_model.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(lm.ModelRefused, match="has run"):
        lm.main(["--verify", "--out", str(out)])


@pytest.mark.parametrize(("next_refit", "due"), [("2000-01-07", "true"), ("2099-01-02", "false")])
def test_the_refit_is_due_from_its_first_decision(tmp_path, capsys, next_refit, due):
    saved = Path(__file__).resolve().parents[2] / "docs" / "results" / "display_model.json"
    out = tmp_path / "display_model.json"
    data = {**json.loads(saved.read_text(encoding="utf-8")), "next_refit": next_refit}
    out.write_text(json.dumps(data), encoding="utf-8")
    assert lm.main(["--due", "--out", str(out)]) == 0
    assert capsys.readouterr().out == f"{due}\n"
