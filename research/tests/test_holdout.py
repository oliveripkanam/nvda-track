import dataclasses
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nvtrack import baselines, dataset, snapshot
from nvtrack import holdout as ho
from nvtrack import model_report as mr
from nvtrack.backtest import weekly_panel
from nvtrack.pit import store
from nvtrack.validation.registry import RegistryError, TrialRegistry

DAYS = pd.bdate_range("2000-01-03", periods=3200).as_unit("us")
END = DAYS[2599]  # a Friday: the synthetic development data end here


# --- the rules, one at a time ------------------------------------------------------------------


def test_route_2_checks_the_baselines_simplest_first():
    assert ho.SIMPLEST_FIRST == (*baselines.LONG_OR_FLAT, "vol_target") == mr.TIMING_BASELINES


def test_slice_panel_keeps_the_chosen_weeks(make_universe):
    universe = make_universe("A", 2, DAYS[:400], 1)
    panel = weekly_panel(universe.daily, universe.risk_free)
    keep = np.asarray(panel.schedule.ends > DAYS[200])
    part = ho.slice_panel(panel, keep)
    assert 0 < keep.sum() < len(keep)
    assert part.schedule.decisions.equals(panel.schedule.decisions[keep])
    assert part.schedule.starts.equals(panel.schedule.starts[keep])
    assert part.schedule.ends.equals(panel.schedule.ends[keep])
    assert part.asset.equals(panel.asset[keep])
    assert part.risk_free.equals(panel.risk_free[keep])


def test_cut_keeps_the_days_up_to_the_end(make_universe):
    universe = make_universe("A", 2, DAYS[:400], 1)
    part = ho.cut(universe, DAYS[199])
    assert part.daily.index[-1] == part.risk_free.index[-1] == part.market.index[-1] == DAYS[199]
    assert part.daily.equals(universe.daily.iloc[:200])


def test_largest_difference_treats_missing_as_nan():
    assert ho.largest_difference({"a": 0.1, "b": None}, {"a": 0.1, "b": float("nan")}) == 0.0
    assert ho.largest_difference({"a": 0.1}, {"a": 0.1 + 1e-6}) == pytest.approx(1e-6)
    assert ho.largest_difference({"a": None}, {"a": 0.0}) == float("inf")
    assert ho.largest_difference({"a": 0.1}, {"a": float("nan")}) == float("inf")
    with pytest.raises(ho.HoldoutRefused):
        ho.largest_difference({"a": 0.1}, {"b": 0.1})


def test_same_compares_numbers_to_within_the_tolerance():
    assert ho.same({"x": [1.0, None, "a"]}, {"x": [1.0 + 1e-12, None, "a"]})
    assert not ho.same({"x": 1.0}, {"x": 1.0 + 1e-6})
    assert not ho.same({"x": 1.0}, {"y": 1.0})
    assert not ho.same([1.0], [1.0, 2.0])
    assert ho.same(True, True) and not ho.same(True, 1)


class FakeHoldout:
    """What ``baseline_check`` reads from a scored holdout."""

    def __init__(self, tv: float, gap: float):
        self.timing_values = dict.fromkeys(ho.SIMPLEST_FIRST, tv)
        self.gap = gap

    def drawdown_gap(self, name: str) -> float:
        return self.gap


def fake_holdouts(tv: float = 0.01, gap: float = -0.01) -> dict:
    return {ho.H1: FakeHoldout(tv, gap), ho.H2: FakeHoldout(tv, gap)}


def fake_record(**changes) -> dict:
    names = list(ho.SIMPLEST_FIRST)
    record = {
        "selected": "ridge-1-P+har",
        "criteria": dict.fromkeys(["D1", "D2", "D3", "D4", "D5", "D6"], True),
        "walk_forward": {"timing_values": dict.fromkeys(names, 0.01)},
        "tests": {"spa_p": 0.01, "stepm": names, "pbo": 0.1},
        "stress_timing_values": {
            "costs x2": dict.fromkeys(names, 0.01),
            "lag 2": dict.fromkeys(names, 0.01),
        },
    }
    return record | changes


def test_a_baseline_must_pass_every_route_2_check():
    record = fake_record()
    passing = ho.baseline_check(record, "sma_200", fake_holdouts())
    assert passing.passed
    assert list(passing.checks) == ["D1", "D3", "D4", "H-a H1", "H-a H2", "H-c H1", "H-c H2"]
    assert not ho.baseline_check(record, "sma_200", fake_holdouts(tv=-0.01)).passed
    assert not ho.baseline_check(record, "sma_200", fake_holdouts(gap=0.01)).passed
    weak = fake_record(tests={"spa_p": 0.2, "stepm": ["sma_200"], "pbo": 0.1})
    assert not ho.baseline_check(weak, "sma_200", fake_holdouts()).checks["D1"]
    unflagged = fake_record(tests={"spa_p": 0.01, "stepm": [], "pbo": 0.1})
    assert not ho.baseline_check(unflagged, "sma_200", fake_holdouts()).checks["D1"]
    overfit = fake_record(tests={"spa_p": 0.01, "stepm": ["sma_200"], "pbo": 0.5})
    assert not ho.baseline_check(overfit, "sma_200", fake_holdouts()).checks["D3"]
    stressed = fake_record()
    stressed["stress_timing_values"]["lag 2"]["sma_200"] = -0.01
    assert not ho.baseline_check(stressed, "sma_200", fake_holdouts()).checks["D4"]


def selected_checks(tv: float = 0.02, benchmark: float = 0.01, gap: float = -0.01) -> list:
    return [ho.SelectedCheck(key, tv, benchmark, gap) for key in (ho.H1, ho.H2)]


def test_routing_follows_section_8_4():
    record = fake_record()
    skill = ho.PooledSkill(0.001, 100, 0.2, 100)
    every = [ho.baseline_check(record, name, fake_holdouts()) for name in ho.SIMPLEST_FIRST]
    first = ho.route(record, selected_checks(), skill, every)
    assert (first.route, first.chosen) == (1, "ridge-1-P+har")
    # H-b fails: the simplest baseline that passes takes over
    second = ho.route(record, selected_checks(tv=0.005), skill, every)
    assert (second.route, second.chosen) == (2, "sma_200")
    assert "H-b on H1, H-b on H2" in second.reason
    later = [ho.BaselineCheck(b.name, b.checks | {"D1": b.name == "tsmom_12_1"}) for b in every]
    assert ho.route(record, selected_checks(tv=0.005), skill, later).chosen == "tsmom_12_1"
    none = [ho.BaselineCheck(b.name, b.checks | {"D1": False}) for b in every]
    third = ho.route(record, selected_checks(), ho.PooledSkill(-0.01, 100, 0.2, 100), none)
    assert (third.route, third.chosen) == (3, None) and "H-d" in third.reason
    failed = fake_record(criteria={"D1": False, "D2": True})
    fourth = ho.route(failed, selected_checks(), skill, none)
    assert fourth.route == 3 and "fails D1." in fourth.reason


def test_pooled_skill_and_display_need_positive_skill():
    assert ho.PooledSkill(None, 0, None, 0).passed  # zero+naive: nothing fitted to test
    assert not ho.PooledSkill(float("nan"), 0, None, 0).passed
    assert not ho.PooledSkill(0.01, 10, -0.01, 10).passed
    actual = np.array([1.0, 2.0, np.nan])
    assert ho.pooled_skill(actual, np.array([1.0, 2.0, 3.0]), np.zeros(3)) == (1.0, 2)
    shown = ho.DisplayHoldout("y_up", 0.01, True, {ho.H1: 0.01, ho.H2: 0.02}, {})
    assert shown.shown
    assert not dataclasses.replace(shown, development_pass=False).shown
    assert not dataclasses.replace(shown, skill={ho.H1: 0.01, ho.H2: -0.01}).shown


# --- preconditions -----------------------------------------------------------------------------


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_the_runner_needs_a_clean_tree_with_the_development_results(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "tests@example.com")
    git(tmp_path, "config", "user.name", "tests")
    (tmp_path / "models.md").write_text("report\n")
    with pytest.raises(ho.HoldoutRefused, match="clean"):
        ho.check_repository(tmp_path, [Path("models.md")])
    git(tmp_path, "add", "models.md")
    git(tmp_path, "commit", "-q", "-m", "report")
    ho.check_repository(tmp_path, [Path("models.md")])
    with pytest.raises(ho.HoldoutRefused, match="development.json isn't committed"):
        ho.check_repository(tmp_path, [Path("models.md"), Path("development.json")])
    (tmp_path / "models.md").write_text("changed\n")
    with pytest.raises(ho.HoldoutRefused, match="clean"):
        ho.check_repository(tmp_path, [Path("models.md")])


def test_the_runner_needs_the_development_run_s_data(tmp_path):
    data = tmp_path / "data"
    (data / "u1").mkdir(parents=True)
    (data / "u1" / "a.parquet").write_bytes(b"one")
    digests = tmp_path / "snapshot.json"
    digests.write_text(json.dumps({"cache_key": "k", "files": snapshot.digests(data)}))
    ho.check_data(data, digests)
    (data / "u1" / "a.parquet").write_bytes(b"two")
    with pytest.raises(ho.HoldoutRefused, match="0 files missing, 0 added and 1 changed"):
        ho.check_data(data, digests)
    (data / "u1" / "b.parquet").write_bytes(b"new")
    with pytest.raises(ho.HoldoutRefused, match="1 added"):
        ho.check_data(data, digests)


# --- the whole runner on synthetic markets -----------------------------------------------------


def quiet(_: str) -> None:
    pass


@pytest.fixture(scope="module")
def opened(make_universe):
    u1 = make_universe("A", 3, DAYS, 21)
    nvda = make_universe("N", 1, DAYS[400:], 22)
    u3 = dataset.Universe("U3", "NVDA", nvda.daily, u1.risk_free, nvda.market)
    u4 = make_universe("U4", 3, DAYS[500:], 23)
    developed = mr.develop(
        ho.cut(u1, END), ho.cut(u3, END), store.empty(), workers=1, reps=30, log=quiet
    )
    record = json.loads(mr.record_json(developed, seed=mr.SEED))
    loaded = ho.Universes(u1, u3, u4)
    return ho.open_holdouts(
        loaded, store.empty(), record, development_end=END, workers=1, log=quiet
    )


@pytest.mark.slow
def test_the_runner_reproduces_development_then_scores_the_holdouts(opened):
    assert set(opened.reproduced) == {"U1", "U3"}
    assert max(opened.reproduced.values()) <= ho.TOLERANCE
    assert len(opened.trials) == len(set(opened.trials)) == 26 + 8
    h1 = opened.holdouts[ho.H1]
    assert h1.panel.schedule.decisions[0] <= END < h1.panel.schedule.ends[0]
    assert (h1.panel.schedule.ends > END).all()
    assert h1.weeks(mr.HOLD) == len(h1.panel.schedule)  # every week of H1 is scored
    h2 = opened.holdouts[ho.H2]
    assert h2.universe == "U4" and h2.weeks(mr.HOLD) > 100
    for scored in (h1, h2):
        weeks = {name: r.gain.notna().to_numpy() for name, r in scored.results.items()}
        assert all(np.array_equal(w, weeks[mr.HOLD]) for w in weeks.values())  # common weeks
    nvda = opened.holdouts[ho.NVDA_AFTER]
    assert (nvda.panel.schedule.ends > END).all() and nvda.weeks(mr.HOLD) > 0
    assert [c.holdout for c in opened.checks] == [ho.H1, ho.H2]
    assert [d.target for d in opened.display] == ["y_up", "y_dd"]
    assert all(min(d.rows.values()) > 0 for d in opened.display)
    assert opened.pooled.mean_rows > 0 or opened.selected.kind == "zero"
    assert [b.name for b in opened.baselines] == list(ho.SIMPLEST_FIRST)
    assert opened.routing.route in ho.ROUTES


@pytest.mark.slow
def test_the_strategies_must_be_the_development_run_s(opened):
    record = json.loads(json.dumps(opened.record))
    rebuilt = ho.rebuild_strategies(record)
    assert [s.name for s in rebuilt] == [s.name for s in opened.strategies]
    name = opened.selected.name
    record["strategies"][name] = record["strategies"][name] | {"changed": True}
    with pytest.raises(ho.HoldoutRefused, match="strategies differ"):
        ho.rebuild_strategies(record)


@pytest.mark.slow
def test_the_runner_records_everything_once(opened, tmp_path):
    registry = TrialRegistry(tmp_path / "trials.jsonl")
    text = ho.report(opened, registry=registry)
    assert "## Outcome" in text and f"`{opened.selected.name}`" in text
    assert registry.count(family=ho.FAMILY) == 34 * 3
    assert registry.count(family=ho.FAMILY, universe="U4") == 34
    assert registry.count(family=ho.ROUTING_FAMILY) == 1
    before = registry.verify()
    ho.report(opened, registry=registry)
    assert registry.verify() == before
    record = json.loads(json.dumps(ho.holdout_record(opened), allow_nan=False))
    assert record["route"] == opened.routing.route
    assert set(record["holdouts"]) == {ho.H1, ho.H2, ho.NVDA_AFTER}
    assert set(record["selected_checks"]) == {ho.H1, ho.H2}


@pytest.mark.slow
def test_a_rerun_with_other_numbers_is_refused(opened, tmp_path):
    registry = TrialRegistry(tmp_path / "trials.jsonl")
    assert ho.record_holdouts(registry, opened) == 34 * 3 + 1
    assert ho.record_holdouts(registry, opened) == 0
    changed = ho.Routing(opened.routing.route % 3 + 1, "other", "changed")
    with pytest.raises(RegistryError, match="rerun"):
        ho.record_holdouts(registry, dataclasses.replace(opened, routing=changed))
