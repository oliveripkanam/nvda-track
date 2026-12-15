import json

import numpy as np
import pandas as pd
import pytest

from nvtrack import model_report as mr
from nvtrack import strategies
from nvtrack.pit import store
from nvtrack.validation.registry import TrialRegistry

DAYS = pd.bdate_range("2000-01-03", periods=2600).as_unit("us")


@pytest.fixture(scope="module")
def developed(make_universe):
    u1 = make_universe("A", 3, DAYS, 11)
    nvda = make_universe("N", 1, DAYS[400:], 12)
    u3 = mr.dataset.Universe("U3", "NVDA", nvda.daily, u1.risk_free, nvda.market)
    return mr.develop(u1, u3, store.empty(), workers=1, reps=30, log=lambda _: None)


@pytest.mark.slow
def test_development_runs_every_registered_step(developed):
    dev = developed
    names = [s.name for s in dev.strategies]
    assert len(names) == len(set(names)) == 26
    assert dev.cpcv_tv.shape == (9, 26 + 8)
    assert [c.code for c in dev.criteria] == ["D1", "D2", "D3", "D4", "D5", "D6"]
    candidates = strategies.selectable(dev.strategies, dev.allowed)
    assert dev.selected in candidates
    medians = dev.cpcv_tv.median()
    assert medians[dev.selected.name] == max(medians[s.name] for s in candidates)
    assert set(dev.stress) == {s.name for s in mr.STRESS}
    for name in names:
        held = dev.wf[name].exposure.stack().dropna().unique()
        assert np.isin(held, [0.0, 0.25, 0.5, 0.75, 1.0]).all()
    weeks = {name: result.gain.notna().to_numpy() for name, result in dev.wf.items()}
    assert all(np.array_equal(w, weeks[names[0]]) for w in weeks.values())  # common weeks
    assert [c.target for c in dev.display] == ["y_up", "y_dd"]
    assert len(dev.mean_tests) == 24


@pytest.mark.slow
def test_report_records_trials_once(developed, tmp_path):
    registry = TrialRegistry(tmp_path / "trials.jsonl")
    text = mr.report(developed, registry=registry, reps=30, seed=mr.SEED)
    assert "## Outcome" in text and developed.selected.name in text
    assert registry.count(family=mr.FAMILY, universe="U1") == 26
    assert registry.count(family=mr.STRESS_FAMILY, universe="U1") == 26 * len(mr.STRESS)
    assert registry.count(family=mr.FAMILY, universe="U3") == 26
    assert registry.count(family=mr.DISPLAY_FAMILY, universe="U1") == 6
    before = registry.verify()
    mr.report(developed, registry=registry, reps=30, seed=mr.SEED)
    assert registry.verify() == before


@pytest.mark.slow
def test_the_json_record_holds_what_the_holdout_step_needs(developed):
    record = json.loads(mr.record_json(developed, seed=mr.SEED))
    assert record == mr.development_record(developed, seed=mr.SEED)
    assert record["selected"] == developed.selected.name
    assert record["strategies"][record["selected"]] == mr.plain(developed.selected.params())
    assert list(record["criteria"]) == ["D1", "D2", "D3", "D4", "D5", "D6"]
    assert record["development_pass"] == all(record["criteria"].values())
    assert record["allowed_sets"] == list(developed.allowed)
    assert set(record["display"]) == {"y_up", "y_dd"}
    tv = record["walk_forward"]["timing_values"]
    assert tv == mr.timing_values(developed.wf) and len(tv) == 26 + 8
    assert record["development_end"] == "2021-12-31"


def test_plain_makes_values_json_ready():
    value = {"a": (np.float64(1.5), np.int64(2), np.bool_(True)), 3: [float("nan"), None]}
    assert mr.plain(value) == {"a": [1.5, 2, True], "3": [None, None]}
    assert mr.plain(pd.Timestamp("2021-12-31").date()) == "2021-12-31"
    with pytest.raises(TypeError):
        mr.plain(object())


@pytest.mark.slow
def test_canaries_run_for_a_fitted_model(developed):
    ridge = next(s for s in developed.strategies if s.name == "ridge-1-P+har")
    found = mr.canary_diagnostic(
        developed.data,
        mr.experiment.walk_forward(developed.data),
        ridge,
        developed.wf_fc,
        workers=1,
    )
    assert len(found) == 1 and found[0].n_features == 14
    assert set(found[0].mean_rank) == set(mr.experiment.CANARIES)
