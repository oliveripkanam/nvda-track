"""Opening the holdouts (docs/PREREGISTRATION.md §2.2, §8.2-§8.4 and amendment 2; phase 6).

    python -m nvtrack.holdout --out docs/holdout.md --json docs/results/holdout.json

Run once, after the development results are committed. The runner refuses to start unless
the working tree is clean, the development report, its JSON results and the data's digests
are committed, the data match those digests, and the trial registry's chain is intact.

It runs one walk-forward over U1's whole history, whose fits up to 2021 are the development
fits, and checks that it reproduces every development timing value before it scores any
holdout week. H1 is U1 after 2021 and H2 is U4, the other developed markets; NVDA after
2021 is reported only. The selected strategy is judged on H-a to H-d, the displayed
probabilities on their holdout skill, and §8.4 routes the recommendations. Every result is
recorded in the trial registry, and a rerun must reproduce it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nvtrack import baselines, config, dataset, experiment, snapshot, strategies, universes
from nvtrack import model_report as mr
from nvtrack.backtest import Panel, RuleResult, evaluate, weekly_panel
from nvtrack.baseline_report import num, pct, table
from nvtrack.pit import store
from nvtrack.schedule import Schedule
from nvtrack.strategies import Strategy
from nvtrack.validation.cpcv import average_over_splits
from nvtrack.validation.metrics import log_loss
from nvtrack.validation.registry import RegistryError, TrialRegistry

DEVELOPMENT_REPORT = Path("docs/models.md")
DEVELOPMENT_JSON = Path("docs/results/development.json")
SNAPSHOT = Path("docs/results/data_snapshot.json")
TOLERANCE = 1e-9  # amendment 2, items 6 and 10
FAMILY = "holdout"
ROUTING_FAMILY = "routing"
H1, H2, NVDA_AFTER = "H1", "H2", "NVDA after 2021"
# amendment 2, item 9: route 2 takes the first baseline that passes, in this order
SIMPLEST_FIRST = (
    "sma_200",
    "sma_10_months",
    "tsmom_12_1",
    "trailing_stop_15",
    "trailing_stop_25",
    "trailing_stop_35",
    "vol_target",
)
U1_TITLE = "Ken French 49 industry portfolios, value-weighted"
U4_TITLE = "Ken French market portfolios of Europe, Japan and Asia Pacific ex Japan"
ROUTES = {
    1: "the selected strategy drives the recommendations",
    2: "a baseline drives the recommendations",
    3: 'no validated edge: the site runs in "no validated edge" mode',
}
LOG = Callable[[str], None]


class HoldoutRefused(RuntimeError):
    """A precondition failed, so nothing was scored on the holdouts."""


# --- preconditions -------------------------------------------------------------------------------


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return done.stdout


def check_repository(root: Path, required: Sequence[Path]) -> None:
    """The working tree is clean and every file in ``required`` is committed (§2.2)."""
    if _git(root, "status", "--porcelain").strip():
        raise HoldoutRefused("the working tree isn't clean: commit or discard every change first")
    for path in required:
        if not _git(root, "ls-files", "--", path.as_posix()).strip():
            raise HoldoutRefused(f"{path.as_posix()} isn't committed: run the development step")


def check_data(data_root: Path, digests_file: Path) -> None:
    """The data are the files the development run used (amendment 2, item 1)."""
    recorded = json.loads(digests_file.read_text(encoding="utf-8"))["files"]
    missing, added, changed = snapshot.differences(recorded, snapshot.digests(data_root))
    if missing or added or changed:
        raise HoldoutRefused(
            f"the data differ from {digests_file.as_posix()}: {len(missing)} files missing, "
            f"{len(added)} added and {len(changed)} changed. The holdouts must use the files "
            "the development run downloaded (amendment 2, item 1)."
        )


# --- the universes over their whole history ---------------------------------------------------


@dataclass(frozen=True)
class Universes:
    u1: dataset.Universe
    u3: dataset.Universe
    u4: dataset.Universe


def _until(frame: pd.DataFrame | pd.Series, end: pd.Timestamp) -> pd.DataFrame | pd.Series:
    return frame.loc[frame.index <= end]


def cut(universe: dataset.Universe, end: pd.Timestamp) -> dataset.Universe:
    """The universe's data up to and including ``end``."""
    return dataset.Universe(
        universe.code,
        universe.title,
        _until(universe.daily, end),
        _until(universe.risk_free, end),
        _until(universe.market, end),
    )


def load_universes(root: str | Path | None = None) -> Universes:
    """U1, NVDA and U4 over their whole history, each to where its T-bill rate ends. This
    opens U4, the markets holdout."""
    rf = universes.risk_free(root)
    end = rf.index[-1]
    u1 = dataset.Universe(
        "U1", U1_TITLE, _until(universes.u1_returns(root), end), rf, universes.u1_market(root)
    )
    u3 = dataset.Universe(
        "U3",
        "NVDA",
        _until(universes.u3_returns(root), end),
        rf,
        _until(universes.u3_market(root), end),
    )
    daily, u4_rf, market = universes.u4(root, opened=True)
    return Universes(u1, u3, dataset.Universe("U4", U4_TITLE, daily, u4_rf, market))


# --- pieces ------------------------------------------------------------------------------------


def rebuild_strategies(record: Mapping) -> list[Strategy]:
    """The development run's 26 strategies, with ``ens`` built from its recorded parts. They
    must match the recorded names and settings exactly."""
    base = strategies.base_strategies()
    by_name = {s.name: s for s in base}
    trials = list(base)
    for features in ("P", "PK", "PKM"):
        ridge, lgbm = (by_name[name] for name in record["ens_parts"][features])
        trials.append(strategies.ens(features, ridge, lgbm))
    found = {s.name: mr.plain(s.params()) for s in trials}
    if found != record["strategies"]:
        raise HoldoutRefused("the strategies differ from the development run's")
    return trials


def stack_arrays(parts: Sequence[experiment.Arrays]) -> experiment.Arrays:
    return experiment.Arrays(
        np.vstack([p.x for p in parts]),
        np.concatenate([p.y_sr for p in parts]),
        np.concatenate([p.y_up for p in parts]),
        np.concatenate([p.y_dd for p in parts]),
    )


def own_har(data: dataset.Dataset, means: np.ndarray) -> mr.Forecasts:
    """Forecasts for a universe other than U1: the U1 mean models' forecasts ``means``, and
    ``har`` fitted on the universe's own rows in its own walk-forward (§8.2)."""
    splits = experiment.walk_forward(data)
    run = experiment.fit_hars(experiment.HarArrays.of(data), splits)
    size = len(data.rows)
    return mr.Forecasts(
        means[None],
        average_over_splits(splits, run.variance, size, allow_untested=True)[None],
        average_over_splits(splits, run.log_fit, size, allow_untested=True)[None],
    )


def slice_panel(panel: Panel, keep: np.ndarray) -> Panel:
    """The panel's weeks where ``keep`` is true."""
    rows = np.flatnonzero(keep)
    s = panel.schedule
    schedule = Schedule(s.decisions[rows], s.starts[rows], s.ends[rows], s.lag)
    return Panel(schedule, panel.asset.iloc[rows], panel.risk_free.iloc[rows])


def score(panel: Panel, weights: Mapping[str, pd.DataFrame]) -> dict[str, RuleResult]:
    """Every trial on the panel's weeks, from exposures decided over the whole history."""
    return evaluate(panel, {name: mr.on_schedule(frame, panel) for name, frame in weights.items()})


def trial_exposures(
    data: dataset.Dataset, trials: Sequence[Strategy], forecasts: mr.Forecasts
) -> dict[str, pd.DataFrame]:
    return {s.name: mr.strategy_exposures(data, s, forecasts)[0] for s in trials}


def largest_difference(expected: Mapping[str, float | None], found: Mapping[str, float]) -> float:
    """The largest gap between recorded and recomputed timing values (missing = NaN)."""
    if set(expected) != set(found):
        raise HoldoutRefused("the trials differ from the development run's")
    gaps = []
    for name, value in found.items():
        recorded = expected[name]
        if recorded is None:
            gaps.append(math.inf if math.isfinite(value) else 0.0)
        else:
            gaps.append(abs(value - recorded) if math.isfinite(value) else math.inf)
    return max(gaps)


def pooled_skill(actual: np.ndarray, forecast: np.ndarray, reference: np.ndarray):
    """1 - SSE / the reference's SSE over the rows with all three values, and their count."""
    keep = np.isfinite(actual) & np.isfinite(forecast) & np.isfinite(reference)
    if not keep.any():
        return float("nan"), 0
    mine = np.sum((actual[keep] - forecast[keep]) ** 2)
    theirs = np.sum((actual[keep] - reference[keep]) ** 2)
    return float(1.0 - mine / theirs), int(keep.sum())


def log_loss_skill(outcome: np.ndarray, probability: np.ndarray, base: np.ndarray):
    """1 - mean log-loss / the base rate's, over the rows with all three values."""
    keep = np.isfinite(outcome) & np.isfinite(probability) & np.isfinite(base)
    if not keep.any():
        return float("nan"), 0
    mine = log_loss(probability[keep], outcome[keep]).mean()
    theirs = log_loss(base[keep], outcome[keep]).mean()
    return float(1.0 - mine / theirs), int(keep.sum())


def _above(value: float | None, bar: float) -> bool:
    return value is not None and math.isfinite(value) and value > bar


def _at_most(value: float | None, bar: float) -> bool:
    return value is not None and math.isfinite(value) and value <= bar


# --- results -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    """Every trial on one holdout's weeks."""

    universe: str
    panel: Panel
    results: dict[str, RuleResult]

    @property
    def timing_values(self) -> dict[str, float]:
        return mr.timing_values(self.results)

    def drawdown_gap(self, name: str) -> float:
        return mr.drawdown_gap(self.results[name], self.results[mr.HOLD])

    def weeks(self, name: str) -> int:
        return int(self.results[name].gain.notna().any(axis=1).sum())

    def span(self) -> tuple[object, object]:
        """The first scored week's start and the last one's end."""
        scored = self.results[mr.HOLD].gain.notna().any(axis=1).to_numpy()
        if not scored.any():
            return None, None
        s = self.panel.schedule
        return s.starts[scored][0].date(), s.ends[scored][-1].date()


@dataclass(frozen=True)
class SelectedCheck:
    """H-a to H-c for the selected strategy on one holdout."""

    holdout: str
    timing_value: float
    benchmark: float  # volatility targeting's
    drawdown_gap: float

    @property
    def h_a(self) -> bool:
        return _above(self.timing_value, 0.0)

    @property
    def h_b(self) -> bool:
        return _above(self.timing_value - self.benchmark, 0.0)

    @property
    def h_c(self) -> bool:
        return _at_most(self.drawdown_gap, 0.0)


@dataclass(frozen=True)
class PooledSkill:
    """H-d: skill over H1 and H2 together (None: nothing to test)."""

    mean: float | None
    mean_rows: int
    har: float | None
    har_rows: int

    @property
    def passed(self) -> bool:
        mean_ok = self.mean is None or _above(self.mean, 0.0)
        return mean_ok and (self.har is None or _above(self.har, 0.0))


@dataclass(frozen=True)
class DisplayHoldout:
    target: str
    lam: float
    development_pass: bool
    skill: dict[str, float]  # holdout -> log-loss skill against the training base rate
    rows: dict[str, int]

    @property
    def shown(self) -> bool:
        """Shown as a calibrated forecast (§8.3), else as the historical frequency."""
        return self.development_pass and all(_above(v, 0.0) for v in self.skill.values())


@dataclass(frozen=True)
class BaselineCheck:
    name: str
    checks: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


@dataclass(frozen=True)
class Routing:
    route: int
    chosen: str | None  # what drives the recommendations (None in route 3)
    reason: str


@dataclass(frozen=True)
class Opened:
    record: dict
    strategies: list[Strategy]
    selected: Strategy
    trials: list[str]  # the 26 strategies and the 8 baselines
    reproduced: dict[str, float]  # universe -> largest timing-value difference
    holdouts: dict[str, Scored]
    checks: list[SelectedCheck]
    pooled: PooledSkill
    display: list[DisplayHoldout]
    baselines: list[BaselineCheck]
    routing: Routing
    info: dict[str, object]


def baseline_check(record: Mapping, name: str, holdouts: Mapping[str, Scored]) -> BaselineCheck:
    """§8.4's route 2 for one baseline, as amendment 2 (item 9) reads it."""
    tv = record["walk_forward"]["timing_values"]
    tests = record["tests"]
    stress = record["stress_timing_values"]
    significant = _above(mr.ALPHA - tests["spa_p"], 0.0) and name in tests["stepm"]
    checks = {
        "D1": _above(tv[name], 0.0) and significant,
        "D3": _at_most(tests["pbo"], mr.PBO_MAX),
        "D4": _above(stress["costs x2"][name], 0.0) and _above(stress["lag 2"][name], 0.0),
    }
    for key in (H1, H2):
        checks[f"H-a {key}"] = _above(holdouts[key].timing_values[name], 0.0)
    for key in (H1, H2):
        checks[f"H-c {key}"] = _at_most(holdouts[key].drawdown_gap(name), 0.0)
    return BaselineCheck(name, checks)


def route(
    record: Mapping,
    checks: Sequence[SelectedCheck],
    pooled: PooledSkill,
    baseline_checks: Sequence[BaselineCheck],
) -> Routing:
    """§8.4: the selected strategy, else the simplest baseline that passes, else no edge."""
    selected = record["selected"]
    failed = [code for code, passed in record["criteria"].items() if not passed]
    for check in checks:
        for code, passed in (("H-a", check.h_a), ("H-b", check.h_b), ("H-c", check.h_c)):
            if not passed:
                failed.append(f"{code} on {check.holdout}")
    if not pooled.passed:
        failed.append("H-d")
    if not failed:
        return Routing(1, selected, f"`{selected}` meets D1-D6 and H-a to H-d.")
    why = f"`{selected}` fails {', '.join(failed)}."
    for check in baseline_checks:
        if check.passed:
            reason = f"{why} `{check.name}` is the simplest baseline that passes."
            return Routing(2, check.name, reason)
    return Routing(3, None, f"{why} No baseline passes route 2's criteria either.")


# --- opening the holdouts -----------------------------------------------------------------------


def open_holdouts(
    loaded: Universes,
    fred: pd.DataFrame,
    record: Mapping,
    *,
    development_end: pd.Timestamp | None = None,
    workers: int | None = None,
    log: LOG = print,
) -> Opened:
    started = time.perf_counter()

    def note(message: str) -> None:
        log(f"[{time.perf_counter() - started:6.0f} s] {message}")

    end = pd.Timestamp(record["development_end"] if development_end is None else development_end)
    trials = rebuild_strategies(record)
    selected = next(s for s in trials if s.name == record["selected"])
    allowed = tuple(record["allowed_sets"])

    data = dataset.build(loaded.u1, fred)
    nvda = dataset.build(loaded.u3, fred)
    u4 = dataset.build(loaded.u4, fred)
    n, m4 = len(data.rows), len(u4.rows)
    note(f"U1: {n} rows; U4: {m4}; NVDA: {len(nvda.rows)}")

    # one walk-forward over U1's whole history; U4's and NVDA's rows use its latest refit
    main = experiment.Arrays.of(data)
    splits = experiment.walk_forward(data)
    starts = experiment.refit_starts(data, splits)
    u4_split = experiment.latest_refit(starts, u4.times)
    means = experiment.fit_means(
        main,
        splits,
        external=stack_arrays([experiment.Arrays.of(u4), experiment.Arrays.of(nvda)]),
        external_split=np.concatenate([u4_split, experiment.latest_refit(starts, nvda.times)]),
        workers=workers,
    )
    har = experiment.fit_hars(experiment.HarArrays.of(data), splits)
    displays = experiment.fit_displays(
        main,
        splits,
        allowed[-1],
        external=experiment.Arrays.of(u4),
        external_split=u4_split,
        workers=workers,
    )

    def walk(values: list[np.ndarray]) -> np.ndarray:
        return average_over_splits(splits, values, n, allow_untested=True)

    forecasts = {
        "U1": mr.Forecasts(
            walk(means.test)[None], walk(har.variance)[None], walk(har.log_fit)[None]
        ),
        "U4": own_har(u4, means.external[:m4]),
        "U3": own_har(nvda, means.external[m4:]),
    }
    note("walk-forward fits done")

    datasets = {"U1": data, "U4": u4, "U3": nvda}
    sources = {"U1": loaded.u1, "U4": loaded.u4, "U3": loaded.u3}
    panels, weights = {}, {}
    for code, universe in sources.items():
        panel = weekly_panel(universe.daily, universe.risk_free, lag=1)
        if not panel.schedule.decisions.equals(datasets[code].schedule.decisions):
            raise RuntimeError(f"{code}: the panel and the dataset have different schedules")
        panels[code] = panel
        weights[code] = trial_exposures(datasets[code], trials, forecasts[code])
        weights[code] |= mr.baseline_exposures(universe, panel)
    names = [s.name for s in trials] + list(baselines.RULES)

    # amendment 2, item 6: reproduce every development timing value first
    reproduced = {}
    expected = {"U1": record["walk_forward"]["timing_values"], "U3": record["nvda_timing_values"]}
    for code, recorded in expected.items():
        before = cut(sources[code], end)
        panel = weekly_panel(before.daily, before.risk_free, lag=1)
        found = mr.timing_values(score(panel, weights[code]))
        reproduced[code] = largest_difference(recorded, found)
        if not reproduced[code] <= TOLERANCE:
            raise HoldoutRefused(
                f"{code}: the whole-history walk-forward doesn't reproduce the development "
                f"timing values (largest difference {reproduced[code]:.3g}); nothing was scored "
                "on the holdouts"
            )
    note("development reproduced")

    # the holdouts' weeks (amendment 2, item 2)
    after = {
        H1: ("U1", panels["U1"].schedule.ends > end),
        H2: ("U4", np.ones(len(panels["U4"].schedule), dtype=bool)),
        NVDA_AFTER: ("U3", panels["U3"].schedule.ends > end),
    }
    holdouts = {}
    for key, (code, keep) in after.items():
        panel = slice_panel(panels[code], np.asarray(keep))
        holdouts[key] = Scored(code, panel, score(panel, weights[code]))
    note("holdouts scored")

    sel = selected.name
    checks = []
    for key in (H1, H2):
        tv = holdouts[key].timing_values
        checks.append(
            SelectedCheck(key, tv[sel], tv[mr.BENCHMARK], holdouts[key].drawdown_gap(sel))
        )

    # H-d over H1's rows (U1 rows decided in H1) and H2's (every U4 row)
    first_h1 = holdouts[H1].panel.schedule.decisions[0]
    in_h1 = np.asarray(pd.DatetimeIndex(data.times) >= first_h1)
    parts = [(data, forecasts["U1"], in_h1), (u4, forecasts["U4"], np.ones(m4, dtype=bool))]

    def pooled_values(get: Callable[[dataset.Dataset, mr.Forecasts], np.ndarray]) -> np.ndarray:
        return np.concatenate([get(d, fc)[rows] for d, fc, rows in parts])

    def column(name: str) -> Callable[[dataset.Dataset, mr.Forecasts], np.ndarray]:
        return lambda d, fc: d.rows[name].to_numpy(dtype="float64")

    def selected_mean(d: dataset.Dataset, fc: mr.Forecasts) -> np.ndarray:
        return strategies.mean_forecast(selected, fc.means, experiment.MEAN_NAMES)[0]

    zero = experiment.MEAN_NAMES.index("zero")
    mean_skill, mean_rows = None, 0
    if selected.kind != "zero":
        mean_skill, mean_rows = pooled_skill(
            pooled_values(column("y_sr")),
            pooled_values(selected_mean),
            pooled_values(lambda d, fc: fc.means[0][:, zero]),
        )
    har_skill, har_rows = None, 0
    if selected.variance == "har":
        har_skill, har_rows = pooled_skill(
            mr.log_floor(pooled_values(column("y_rv"))),
            pooled_values(lambda d, fc: fc.har_log[0]),
            mr.log_floor(pooled_values(column("sigma2_63"))),
        )
    pooled = PooledSkill(mean_skill, mean_rows, har_skill, har_rows)

    # displayed probabilities on H1 and H2 (amendment 2, item 8)
    index = {name: i for i, name in enumerate(experiment.DISPLAY_NAMES)}
    probabilities = {H1: (data, walk(displays.test), in_h1), H2: (u4, displays.external, None)}
    display = []
    for target in experiment.DISPLAY_TARGETS:
        setting = record["display"][target]
        lam = float(setting["lambda"])
        skill, rows = {}, {}
        for key, (d, probs, keep) in probabilities.items():
            chosen = slice(None) if keep is None else keep
            y = d.rows[target].to_numpy(dtype="float64")[chosen]
            skill[key], rows[key] = log_loss_skill(
                y,
                probs[chosen, index[f"{target}-{lam:g}"]],
                probs[chosen, index[f"{target}-base"]],
            )
        passed = bool(setting["development_pass"])
        display.append(DisplayHoldout(target, lam, passed, skill, rows))

    baseline_checks = [baseline_check(record, name, holdouts) for name in SIMPLEST_FIRST]
    routing = route(record, checks, pooled, baseline_checks)
    note(f"route {routing.route}")

    info = {
        "development_end": end.date(),
        "data_end": {code: u.daily.index[-1].date() for code, u in sources.items()},
        "h1_first_decision": first_h1.date(),
        "refits": len(splits),
        "seconds": time.perf_counter() - started,
        "environment": mr.run_environment(),
    }
    return Opened(
        record=dict(record),
        strategies=trials,
        selected=selected,
        trials=names,
        reproduced=reproduced,
        holdouts=holdouts,
        checks=checks,
        pooled=pooled,
        display=display,
        baselines=baseline_checks,
        routing=routing,
        info=info,
    )


# --- the trial registry ---------------------------------------------------------------------


def same(a: object, b: object) -> bool:
    """Equal JSON values, with floats equal to within ``TOLERANCE``."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) <= TOLERANCE
    return a == b


def trial_params(name: str, opened: Opened) -> dict[str, object]:
    if name in baselines.RULES:
        return {"rule": name, **baselines.PARAMS[name], **mr.common_params()}
    strategy = next(s for s in opened.strategies if s.name == name)
    return {**strategy.params(), **mr.common_params(), "holdout_rules": "amendment 2"}


def record_holdouts(registry: TrialRegistry, opened: Opened) -> int:
    """Each trial on each holdout, and the routing decision (amendment 2, item 10). Returns
    how many entries were new; a rerun must find the same numbers."""
    added = 0

    def put(family: str, name: str, params: dict, where: tuple[str, str], metrics: dict, note):
        nonlocal added
        universe, split = where
        clean = mr.plain(metrics)
        known = registry.find(
            family=family, name=name, params=params, universe=universe, split=split
        )
        if known is None:
            registry.record(
                family=family,
                name=name,
                params=params,
                universe=universe,
                split=split,
                metrics=clean,
                note=note,
            )
            added += 1
        elif not same(known["metrics"], clean):
            raise RegistryError(f"{family} {name} on {split}: a rerun changed recorded results")

    for key, scored in opened.holdouts.items():
        tv = scored.timing_values
        first, last = scored.span()
        note = f"{key}: weeks from {first} to {last}; amendment 2"
        for name in opened.trials:
            metrics = {
                "timing_value": tv[name],
                "weeks": scored.weeks(name),
                "drawdown_gap": scored.drawdown_gap(name),
            }
            put(FAMILY, name, trial_params(name, opened), (scored.universe, key), metrics, note)
    routing = opened.routing
    put(
        ROUTING_FAMILY,
        "holdout",
        {"selected": opened.selected.name, "rules": "PREREGISTRATION.md §8.4, amendment 2"},
        ("all", "holdout"),
        {
            "route": routing.route,
            "chosen": routing.chosen,
            "displayed_as_calibrated": [d.target for d in opened.display if d.shown],
        },
        routing.reason,
    )
    return added


# --- machine-readable results ------------------------------------------------------------------


def holdout_record(opened: Opened) -> dict:
    """What the site and the live pipeline read: the route and what it chose, the displayed
    probabilities' status, and every holdout result."""
    holdouts = {}
    for key, scored in opened.holdouts.items():
        first, last = scored.span()
        holdouts[key] = {
            "universe": scored.universe,
            "first_week_start": first,
            "last_week_end": last,
            "weeks": scored.weeks(mr.HOLD),
            "timing_values": scored.timing_values,
            "drawdown_gaps": {name: scored.drawdown_gap(name) for name in opened.trials},
        }
    record = {
        "format": 1,
        "route": opened.routing.route,
        "chosen": opened.routing.chosen,
        "reason": opened.routing.reason,
        "selected": opened.selected.name,
        "selected_checks": {
            c.holdout: {
                "timing_value": c.timing_value,
                "vol_target_timing_value": c.benchmark,
                "drawdown_gap": c.drawdown_gap,
                "H-a": c.h_a,
                "H-b": c.h_b,
                "H-c": c.h_c,
            }
            for c in opened.checks
        },
        "H-d": {
            "mean_skill": opened.pooled.mean,
            "mean_rows": opened.pooled.mean_rows,
            "har_skill": opened.pooled.har,
            "har_rows": opened.pooled.har_rows,
            "passed": opened.pooled.passed,
        },
        "display": {
            d.target: {
                "lambda": d.lam,
                "development_pass": d.development_pass,
                "skill": d.skill,
                "rows": d.rows,
                "shown_as_calibrated": d.shown,
            }
            for d in opened.display
        },
        "baselines": {b.name: {**b.checks, "passed": b.passed} for b in opened.baselines},
        "reproduced": opened.reproduced,
        "holdouts": holdouts,
        "info": opened.info,
        "commit": os.environ.get("GITHUB_SHA"),
    }
    return mr.plain(record)


# --- the report --------------------------------------------------------------------------------


def _mark(passed: bool) -> str:
    return "pass" if passed else "**fail**"


def report(opened: Opened, *, registry: TrialRegistry) -> str:
    added = record_holdouts(registry, opened)
    info = opened.info
    sel = opened.selected.name
    routing = opened.routing
    lines = [
        "# Holdout results",
        "",
        "Generated by `python -m nvtrack.holdout`. Phase 6 of PLAN.md: the one-time test of the "
        "selected strategy on data the development run never read, under the rules of "
        "[PREREGISTRATION.md](PREREGISTRATION.md) (§8.2-§8.4 and amendment 2). Summary "
        "statistics only; no data. Software versions: `requirements-lock.txt` at this commit.",
        "",
        f"Run on {info['environment']}, in {info['seconds'] / 60:.0f} minutes. The development "
        "results it builds on are in [models.md](models.md).",
        "",
        "## Outcome",
        "",
        f"- **Route {routing.route}: {ROUTES[routing.route]}"
        + (f" (`{routing.chosen}`)" if routing.chosen else "")
        + ".**",
        f"- {routing.reason}",
        "- Displayed probabilities shown as calibrated forecasts: "
        + (", ".join(f"`{d.target}`" for d in opened.display if d.shown) or "none")
        + '. The others show their historical frequency, labelled "no validated skill".',
        "",
        "## Development reproduced first",
        "",
        "Before scoring any holdout week, the runner scored the development weeks again from "
        "the whole-history walk-forward (amendment 2, item 6). Largest difference from "
        "`docs/results/development.json`: "
        + "; ".join(f"{code} {value:.1e}" for code, value in opened.reproduced.items())
        + f" (allowed: {TOLERANCE:.0e}).",
        "",
        "## The selected strategy",
        "",
        f"`{sel}`, selected on the development data (§7.3).",
        "",
    ]
    by_holdout = {c.holdout: c for c in opened.checks}
    rows = []
    for code, label, value in (
        ("H-a", "Timing value above 0", lambda c: pct(c.timing_value, 2, sign=True)),
        (
            "H-b",
            "Timing value above volatility targeting's",
            lambda c: f"{pct(c.timing_value, 2, sign=True)} vs {pct(c.benchmark, 2, sign=True)}",
        ),
        (
            "H-c",
            "Median drawdown gap vs buy-and-hold at most 0",
            lambda c: pct(c.drawdown_gap, 1, sign=True),
        ),
    ):
        cells = [code, label]
        for key in (H1, H2):
            check = by_holdout[key]
            passed = {"H-a": check.h_a, "H-b": check.h_b, "H-c": check.h_c}[code]
            cells.append(f"{value(check)}, {_mark(passed)}")
        rows.append(cells)
    pooled = opened.pooled
    parts = []
    if pooled.mean is not None:
        parts.append(f"mean model skill {num(pooled.mean, 4)} over {pooled.mean_rows:,} rows")
    if pooled.har is not None:
        parts.append(f"`har` skill {num(pooled.har, 4)} over {pooled.har_rows:,} rows")
    detail = "; ".join(parts) or "`zero+naive`: nothing fitted to test"
    pooled_cell = f"{detail}, {_mark(pooled.passed)}"
    rows.append(["H-d", "Skill above 0, H1 and H2 pooled", pooled_cell, "(pooled)"])
    lines += table(["Criterion", "Test", H1, H2], rows)
    lines += [
        "",
        "Development criteria D1-D6, from [models.md](models.md): "
        + ", ".join(
            f"{code} {'pass' if passed else 'fail'}"
            for code, passed in opened.record["criteria"].items()
        )
        + ".",
        "",
    ]
    lines += _trials_section(opened)
    lines += _baselines_section(opened)
    lines += _display_section(opened)
    lines += _nvda_section(opened)
    total = registry.verify()
    lines += [
        "## Data",
        "",
        f"- **H1.** U1 ({opened.holdouts[H1].panel.asset.shape[1]} industries), the weeks "
        f"decided from {info['h1_first_decision']} on, to the file's end "
        f"({info['data_end']['U1']}).",
        f"- **H2.** U4 ({', '.join(opened.holdouts[H2].panel.asset.columns)}), every week to "
        f"{info['data_end']['U4']}.",
        f"- **NVDA after 2021.** To {info['data_end']['U3']}; reported only.",
        f"- **Walk-forward.** {info['refits']} fits over U1's whole history; U4 and NVDA use "
        "the U1 models of the latest refit at each date, and their own `har`.",
        f"- **Trial registry.** `{registry.path.as_posix()}` holds {total} entries (hash chain "
        f"verified); this run added {added}.",
        "",
    ]
    return "\n".join(lines)


def _trials_section(opened: Opened) -> list[str]:
    lines = ["## Every trial on the holdouts", ""]
    for key in (H1, H2):
        scored = opened.holdouts[key]
        first, last = scored.span()
        tv = scored.timing_values
        lines += [
            f"### {key}",
            "",
            f"{scored.weeks(mr.HOLD):,} weeks scored, from {first} to {last}, every trial on "
            "the same asset-weeks.",
            "",
        ]
        rows = []
        ranked = sorted(opened.trials, key=lambda t: -tv[t] if math.isfinite(tv[t]) else math.inf)
        for name in ranked:
            exposure, traded = mr.panel_stats(scored.results[name])
            marker = " (selected)" if name == opened.selected.name else ""
            rows.append(
                [
                    f"`{name}`{marker}",
                    pct(tv[name], 2, sign=True),
                    pct(exposure, 0),
                    num(traded),
                    pct(scored.drawdown_gap(name), 1, sign=True),
                ]
            )
        lines += table(
            ["Trial", "Timing value", "Exposure", "Traded / year", "Drawdown vs buy-and-hold"],
            rows,
        )
        lines.append("")
    return lines


def _baselines_section(opened: Opened) -> list[str]:
    lines = [
        "## Route 2: the baselines",
        "",
        "A baseline can drive the recommendations only if it passes D1, D3, D4 and H-a to H-c "
        "in its own right (amendment 2, item 9). D4, H-a and H-b compare it with its constant "
        "position, so for a baseline H-b is the same test as H-a: a timing value above 0. "
        "H-c compares its drawdown with buy-and-hold's. They are checked simplest first.",
        "",
    ]
    columns = list(opened.baselines[0].checks)
    rows = [
        [f"`{b.name}`", *("yes" if b.checks[c] else "no" for c in columns), _mark(b.passed)]
        for b in opened.baselines
    ]
    lines += table(["Baseline", *columns, "Result"], rows)
    return lines + [""]


def _display_section(opened: Opened) -> list[str]:
    lines = [
        "## Displayed probabilities",
        "",
        "Log-loss skill against the training base rate, at the penalty chosen in development "
        "(§8.3, amendment 2, item 8).",
        "",
    ]
    rows = []
    for d in opened.display:
        rows.append(
            [
                f"`{d.target}`",
                f"{d.lam:g}",
                "pass" if d.development_pass else "fail",
                f"{num(d.skill[H1], 4)} ({d.rows[H1]:,} rows)",
                f"{num(d.skill[H2], 4)} ({d.rows[H2]:,} rows)",
                "calibrated forecast" if d.shown else "historical frequency",
            ]
        )
    lines += table(["Target", "Penalty", "Development", H1, H2, "Shown as"], rows)
    return lines + [""]


def _nvda_section(opened: Opened) -> list[str]:
    scored = opened.holdouts[NVDA_AFTER]
    first, last = scored.span()
    tv = scored.timing_values
    lines = [
        "## NVDA after 2021 (reported only)",
        "",
        f"{scored.weeks(mr.HOLD):,} weeks, from {first} to {last}. One asset can't confirm an "
        "edge (§8.2).",
        "",
    ]
    shown = dict.fromkeys([opened.selected.name, "zero+naive", "zero+har", *mr.TIMING_BASELINES])
    rows = []
    for name in shown:
        exposure, traded = mr.panel_stats(scored.results[name])
        rows.append(
            [
                f"`{name}`",
                pct(tv[name], 2, sign=True),
                pct(exposure, 0),
                num(traded),
                pct(scored.drawdown_gap(name), 1, sign=True),
            ]
        )
    lines += table(
        ["Trial", "Timing value", "Exposure", "Traded / year", "Max drawdown vs buy-and-hold"],
        rows,
    )
    return lines + [""]


# --- command line -------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="docs/holdout.md", help="the holdout report")
    parser.add_argument("--json", default="docs/results/holdout.json", help="its results")
    parser.add_argument("--registry", default=str(mr.REGISTRY), help="trial registry file")
    parser.add_argument("--workers", type=int, default=None, help="parallel fitting processes")
    args = parser.parse_args(argv)
    check_repository(Path.cwd(), [DEVELOPMENT_REPORT, DEVELOPMENT_JSON, SNAPSHOT])
    check_data(config.data_dir(), SNAPSHOT)
    registry = TrialRegistry(args.registry)
    registry.verify()
    record = json.loads(DEVELOPMENT_JSON.read_text(encoding="utf-8"))
    opened = open_holdouts(
        load_universes(),
        store.load("fred"),
        record,
        workers=args.workers,
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    text = report(opened, registry=registry)
    Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    results = json.dumps(holdout_record(opened), indent=2, sort_keys=True, allow_nan=False)
    Path(args.json).write_text(results + "\n", encoding="utf-8", newline="\n")
    print(f"route {opened.routing.route}: {opened.routing.chosen}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
