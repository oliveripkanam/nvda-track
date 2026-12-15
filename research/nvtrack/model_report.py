"""Development report for the pre-registered models (docs/PREREGISTRATION.md §7-9; phase 5).

    python -m nvtrack.model_report --out docs/models.md --json docs/results/development.json

Fits the model menu on U1's development data by CPCV and walk-forward, runs the family tests,
selects one strategy, checks it against D1-D6, runs the development checks of the displayed
probabilities and the canary diagnostic, and reports NVDA's development results with the
same models. The report holds summary statistics only, never data; the JSON file holds what
the holdout step reads back (the selection, the pass/fail results, the timing values). Every
trial is recorded in the trial registry unless an identical one is already there, so running
it again adds none.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nvtrack import baselines, dataset, experiment, models, strategies, universes
from nvtrack.backtest import PERIODS_PER_YEAR, Panel, RuleResult, evaluate, weekly_panel
from nvtrack.baseline_report import (
    BASE,
    STRESS,
    Interval,
    Setting,
    annual_mean,
    deflated,
    num,
    pct,
    spa_block,
    table,
    varying,
    weekly_active,
    weekly_gains,
)
from nvtrack.labels import HORIZON
from nvtrack.pit import store
from nvtrack.strategies import Strategy
from nvtrack.validation.cpcv import average_over_splits
from nvtrack.validation.forecast import (
    CWResult,
    calibration_slope,
    clark_west_adjusted,
    mspe_adjusted_test,
)
from nvtrack.validation.metrics import log_loss, max_drawdown
from nvtrack.validation.pbo import probability_of_backtest_overfitting
from nvtrack.validation.registry import TrialRegistry
from nvtrack.validation.spa import spa_test, superior_models

SEED = models.SEED
REPS = 2000
REGISTRY = Path("docs/results/trials.jsonl")
SPLIT = "development"
FAMILY = "model"
STRESS_FAMILY = "model-stress"
DISPLAY_FAMILY = "display"
PARTITIONS = 16  # PBO blocks
FAMILY_BAR = 3.0  # Harvey-Liu-Zhu: t above 3
ALPHA = 0.05
MIN_PATHS = 7  # of 9 CPCV paths
PBO_MAX = 0.2
SLOPE_BAND = (0.8, 1.2)
HOLD = "buy_and_hold"
BENCHMARK = "vol_target"
TIMING_BASELINES = tuple(name for name in baselines.RULES if name != HOLD)
LOG = Callable[[str], None]


# --- data ----------------------------------------------------------------------------------------


def load_universes(root: str | Path | None = None) -> tuple[dataset.Universe, dataset.Universe]:
    """U1 and U3 (NVDA) over the development period, with their market contexts."""
    rf = universes.development(universes.risk_free(root))
    u1 = dataset.Universe(
        "U1",
        "Ken French 49 industry portfolios, value-weighted",
        universes.development(universes.u1_returns(root)),
        rf,
        universes.development(universes.u1_market(root)),
    )
    u3 = dataset.Universe(
        "U3",
        "NVDA",
        universes.development(universes.u3_returns(root)),
        rf,
        universes.development(universes.u3_market(root)),
    )
    return u1, u3


@dataclass(frozen=True)
class Forecasts:
    """A universe's forecasts on one or more paths: paths x rows (x mean models)."""

    means: np.ndarray  # paths x rows x experiment.MEAN_NAMES
    har: np.ndarray  # paths x rows: variance forecasts
    har_log: np.ndarray  # paths x rows: fitted log values


def strategy_exposures(
    data: dataset.Dataset, strategy: Strategy, fc: Forecasts
) -> list[pd.DataFrame]:
    s_hat = strategies.mean_forecast(strategy, fc.means, experiment.MEAN_NAMES)
    sigma2 = data.rows["sigma2_63"].to_numpy(dtype="float64")
    return strategies.exposures(data, strategies.ratios(strategy, s_hat, sigma2, fc.har))


def baseline_exposures(universe: dataset.Universe, panel: Panel) -> dict[str, pd.DataFrame]:
    decisions = panel.schedule.decisions
    return {
        name: baselines.exposures(rule, universe.daily, universe.risk_free, decisions)
        for name, rule in baselines.RULES.items()
    }


def timing_values(results: Mapping[str, RuleResult]) -> dict[str, float]:
    return {
        name: PERIODS_PER_YEAR * float(result.panel_gain().mean())
        for name, result in results.items()
    }


def on_schedule(frame: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """Exposures decided at each decision, on another schedule of the same decisions (lag 2
    trades a session later; the decisions, and so the exposures, are the same)."""
    decisions = panel.schedule.decisions
    if not decisions.isin(frame.index).all():
        raise ValueError("the schedules' decisions differ")
    return frame.reindex(decisions)


# --- forecast tests ----------------------------------------------------------------------------


def cw_by_date(
    actual: np.ndarray, null: np.ndarray, model: np.ndarray, dates: np.ndarray
) -> CWResult:
    """Clark-West on rows with all three values: per-row terms averaged across assets on each
    date, autocorrelation-consistent over 12 lags (13-week labels)."""
    keep = np.isfinite(actual) & np.isfinite(null) & np.isfinite(model)
    adjusted = clark_west_adjusted(actual[keep], null[keep], model[keep])
    by_date = pd.Series(adjusted).groupby(dates[keep]).mean()
    return mspe_adjusted_test(by_date.to_numpy(), horizon=HORIZON)


def path_skills(
    actual: np.ndarray,
    model: np.ndarray,
    reference: np.ndarray,
    loss: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Skill 1 - mean loss / reference's mean loss on each path (rows with all values);
    squared error unless ``loss(forecast, actual)`` is given."""
    out = []
    for p in range(model.shape[0]):
        keep = np.isfinite(actual) & np.isfinite(model[p]) & np.isfinite(reference[p])
        y = actual[keep]
        if loss is None:
            mine, theirs = (y - model[p][keep]) ** 2, (y - reference[p][keep]) ** 2
        else:
            mine, theirs = loss(model[p][keep], y), loss(reference[p][keep], y)
        out.append(1.0 - mine.mean() / theirs.mean())
    return np.array(out)


def log_floor(values: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(values, models.VARIANCE_FLOOR))


# --- results -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Criterion:
    code: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class MeanTest:
    name: str
    cw_zero: CWResult  # walk-forward, against the training mean
    cw_p: CWResult | None  # against the same model on P (K or M models)
    skill_paths: np.ndarray  # CPCV squared-error skill against the training mean


@dataclass(frozen=True)
class DisplayCheck:
    target: str
    lam: float
    cpcv_logloss: dict[float, float]  # mean CPCV log-loss per penalty
    base_logloss: float
    skill_paths: np.ndarray
    cw: CWResult  # walk-forward, Brier, against the training base rate
    slope: float
    rows: int

    @property
    def development_pass(self) -> bool:
        return (
            int((self.skill_paths > 0).sum()) >= MIN_PATHS
            and self.cw.pvalue < ALPHA
            and SLOPE_BAND[0] <= self.slope <= SLOPE_BAND[1]
        )


@dataclass(frozen=True)
class Canary:
    model: str
    n_features: int  # with the canaries
    mean_rank: dict[str, float]  # per canary, over the refits (1 = most important)
    movement: float  # mean |forecast change| / sd of the forecasts


@dataclass(frozen=True)
class Development:
    u1: dataset.Universe
    u3: dataset.Universe
    data: dataset.Dataset
    nvda: dataset.Dataset
    strategies: list[Strategy]  # the 26 trials
    ens_parts: dict[str, tuple[str, str]]
    cpcv_tv: pd.DataFrame  # paths x strategies and baselines
    wf: dict[str, RuleResult]
    wf_panel: Panel
    wf_fc: Forecasts  # walk-forward forecasts (NaN before the first refit)
    stress: dict[str, dict[str, float]]  # setting -> name -> timing value
    family: dict[str, CWResult]
    allowed: tuple[str, ...]
    selected: Strategy
    criteria: list[Criterion]
    tests: dict[str, object]
    mean_tests: list[MeanTest]
    har_test: tuple[CWResult, np.ndarray]
    display: list[DisplayCheck]
    canaries: list[Canary]
    nvda_results: dict[str, RuleResult]
    nvda_panel: Panel
    info: dict[str, object]
    intervals: dict[str, Interval]


def develop(
    u1: dataset.Universe,
    u3: dataset.Universe,
    fred: pd.DataFrame,
    *,
    workers: int | None = None,
    reps: int = REPS,
    seed: int = SEED,
    log: LOG = print,
) -> Development:
    started = time.perf_counter()

    def note(message: str) -> None:
        log(f"[{time.perf_counter() - started:6.0f} s] {message}")

    data = dataset.build(u1, fred)
    nvda = dataset.build(u3, fred)
    n = len(data.rows)
    main = experiment.Arrays.of(data)
    har = experiment.HarArrays.of(data)
    sigma2 = data.rows["sigma2_63"].to_numpy(dtype="float64")
    dates = data.times
    y_sr = data.rows["y_sr"].to_numpy(dtype="float64")
    note(f"U1: {n} rows; NVDA: {len(nvda.rows)} rows")

    # CPCV: every mean model and har on the 45 splits, assembled into 9 paths
    cv, cv_splits = experiment.cpcv(data)
    cv_means = experiment.fit_means(main, cv_splits, workers=workers)
    cv_har = experiment.fit_hars(har, cv_splits)
    cv_fc = Forecasts(
        cv.assemble_paths(cv_splits, cv_means.test, n),
        cv.assemble_paths(cv_splits, cv_har.variance, n),
        cv.assemble_paths(cv_splits, cv_har.log_fit, n),
    )
    note("CPCV fits done")

    # walk-forward on U1; NVDA's rows are forecast by the latest U1 refit at their date
    wf_splits = experiment.walk_forward(data)
    starts = experiment.refit_starts(data, wf_splits)
    nv_arrays = experiment.Arrays.of(nvda)
    nv_split = experiment.latest_refit(starts, nvda.times)
    wf_means = experiment.fit_means(
        main, wf_splits, external=nv_arrays, external_split=nv_split, workers=workers
    )
    wf_har = experiment.fit_hars(har, wf_splits)

    def walk(values: list[np.ndarray], size: int, splits=wf_splits) -> np.ndarray:
        return average_over_splits(splits, values, size, allow_untested=True)

    wf_fc = Forecasts(
        walk(wf_means.test, n)[None],
        walk(wf_har.variance, n)[None],
        walk(wf_har.log_fit, n)[None],
    )
    nv_splits = experiment.walk_forward(nvda)
    nv_har = experiment.fit_hars(experiment.HarArrays.of(nvda), nv_splits)
    m = len(nvda.rows)
    nv_fc = Forecasts(
        wf_means.external[None],
        walk(nv_har.variance, m, nv_splits)[None],
        walk(nv_har.log_fit, m, nv_splits)[None],
    )
    note("walk-forward fits done")

    # family tests (§7.2): ridge at lambda 1, walk-forward
    column = {name: i for i, name in enumerate(experiment.MEAN_NAMES)}
    wf_mean = wf_fc.means[0]
    family = {
        "PK vs P": cw_by_date(
            y_sr, wf_mean[:, column["ridge-1-P"]], wf_mean[:, column["ridge-1-PK"]], dates
        ),
        "PKM vs PK": cw_by_date(
            y_sr, wf_mean[:, column["ridge-1-PK"]], wf_mean[:, column["ridge-1-PKM"]], dates
        ),
    }
    k_allowed = family["PK vs P"].statistic > FAMILY_BAR
    m_allowed = k_allowed and family["PKM vs PK"].statistic > FAMILY_BAR
    allowed = strategies.allowed_sets(k_allowed, m_allowed)

    # CPCV-path timing values; ens takes the best ridge and lgbm of each set
    panel = weekly_panel(u1.daily, u1.risk_free, lag=1)
    if not panel.schedule.decisions.equals(data.schedule.decisions):
        raise RuntimeError("the panel and the dataset have different schedules")
    base_weights = baseline_exposures(u1, panel)
    base = strategies.base_strategies()

    def path_values(chosen: Sequence[Strategy]) -> pd.DataFrame:
        exposures = {s.name: strategy_exposures(data, s, cv_fc) for s in chosen}
        rows = []
        for p in range(cv.n_paths):
            weights = {name: frames[p] for name, frames in exposures.items()} | base_weights
            rows.append(timing_values(evaluate(panel, weights)))
        return pd.DataFrame(rows)

    first_pass = path_values(base)
    medians = first_pass.median()
    ens_list, ens_parts = [], {}
    for features in ("P", "PK", "PKM"):
        ridge, lgbm = strategies.ens_parts(features, base, medians)
        ens_list.append(strategies.ens(features, ridge, lgbm))
        ens_parts[features] = (ridge.name, lgbm.name)
    trials = base + ens_list
    cpcv_tv = path_values(trials)
    if not np.array_equal(
        cpcv_tv[first_pass.columns].to_numpy(), first_pass.to_numpy(), equal_nan=True
    ):
        raise RuntimeError("adding ens changed the other strategies' scored weeks")
    note("CPCV paths scored")

    medians = cpcv_tv.median()
    candidates = strategies.selectable(trials, allowed)
    selected = strategies.choose(candidates, medians)

    # walk-forward scoring of the 33 trials (and buy-and-hold) on common asset-weeks
    wf_weights = {s.name: strategy_exposures(data, s, wf_fc)[0] for s in trials}
    wf = evaluate(panel, wf_weights | base_weights)
    names = [s.name for s in trials] + list(TIMING_BASELINES)
    stress = {}
    panel_lag2 = weekly_panel(u1.daily, u1.risk_free, lag=2)
    lag2_weights = {
        name: on_schedule(frame, panel_lag2) for name, frame in (wf_weights | base_weights).items()
    }
    for setting in STRESS:
        if setting.lag == 2:
            found = evaluate(panel_lag2, lag2_weights, gamma=setting.gamma, cost=setting.cost)
        elif setting.lag == 1:
            found = evaluate(
                panel, wf_weights | base_weights, gamma=setting.gamma, cost=setting.cost
            )
        else:
            raise ValueError(f"no schedule for lag {setting.lag}")
        stress[setting.name] = timing_values(found)
    note("walk-forward scored")

    # D1-D3 on the weekly gains of the 33 trials
    gains = weekly_gains(wf)[names]
    tv = PERIODS_PER_YEAR * gains.mean()
    tested = varying(gains)
    block = spa_block(tested)
    spa1 = spa_test(np.zeros(len(tested)), -tested, block_size=block, reps=reps, seed=seed)
    sup1 = superior_models(
        np.zeros(len(tested)), -tested, size=ALPHA, block_size=block, reps=reps, seed=seed
    )
    others = [name for name in names if name != BENCHMARK]
    relative = varying(gains[others].sub(gains[BENCHMARK], axis=0))
    spa2 = spa_test(np.zeros(len(relative)), -relative, block_size=block, reps=reps, seed=seed)
    sup2 = superior_models(
        np.zeros(len(relative)), -relative, size=ALPHA, block_size=block, reps=reps, seed=seed
    )
    pbo = probability_of_backtest_overfitting(gains.to_numpy(), PARTITIONS)
    active = weekly_active(wf, names)
    note("SPA, StepM and PBO done")

    # D5: the selected strategy's fitted parts, and every mean model for the report
    zero = column["zero"]
    p_ens = next(s for s in ens_list if s.features == "P")

    def mean_paths(strategy: Strategy, fc: Forecasts) -> np.ndarray:
        return strategies.mean_forecast(strategy, fc.means, experiment.MEAN_NAMES)

    def on_p(strategy: Strategy) -> Strategy:
        if strategy.kind == "ens":
            return p_ens
        return Strategy(strategy.kind, "P", strategy.variance, *_shape(strategy))

    mean_tests = []
    for strategy in [s for s in trials if s.kind != "zero"]:
        model_wf = mean_paths(strategy, wf_fc)[0]
        cw_p = None
        if strategy.features != "P":
            cw_p = cw_by_date(y_sr, mean_paths(on_p(strategy), wf_fc)[0], model_wf, dates)
        mean_tests.append(
            MeanTest(
                strategy.mean_name,
                cw_by_date(y_sr, wf_mean[:, zero], model_wf, dates),
                cw_p,
                path_skills(y_sr, mean_paths(strategy, cv_fc), cv_fc.means[..., zero]),
            )
        )
    log_rv = log_floor(data.rows["y_rv"].to_numpy(dtype="float64"))
    log_naive = log_floor(sigma2)
    har_test = (
        cw_by_date(log_rv, log_naive, wf_fc.har_log[0], dates),
        path_skills(log_rv, cv_fc.har_log, np.broadcast_to(log_naive, cv_fc.har_log.shape)),
    )
    note("forecast tests done")

    # the criteria
    sel = selected.name
    paths_up = int((cpcv_tv[sel] > 0).sum())
    criteria = [
        Criterion(
            "D1",
            bool(tv[sel] > 0 and spa1.consistent < ALPHA and sel in sup1),
            f"timing value {pct(tv[sel], 2, sign=True)}; SPA p = {spa1.consistent:.3f} over "
            f"{gains.shape[1]} trials; StepM {'includes' if sel in sup1 else 'does not include'}"
            " it",
        ),
        Criterion(
            "D2",
            bool(tv[sel] > tv[BENCHMARK] and spa2.consistent < ALPHA and sel in sup2),
            f"timing value {pct(tv[sel], 2, sign=True)} vs volatility targeting's "
            f"{pct(tv[BENCHMARK], 2, sign=True)}; SPA p = {spa2.consistent:.3f}; StepM "
            f"{'includes' if sel in sup2 else 'does not include'} it",
        ),
        Criterion(
            "D3", bool(pbo.pbo <= PBO_MAX), f"PBO = {pbo.pbo:.3f} ({PARTITIONS} blocks, 33 trials)"
        ),
    ]
    d4 = []
    for setting in ("costs x2", "lag 2"):
        values = stress[setting]
        d4.append(values[sel] > 0 and values[sel] > values[BENCHMARK])
    criteria.append(
        Criterion(
            "D4",
            bool(all(d4)),
            "; ".join(
                f"{setting}: {pct(stress[setting][sel], 2, sign=True)} vs volatility "
                f"targeting's {pct(stress[setting][BENCHMARK], 2, sign=True)}"
                for setting in ("costs x2", "lag 2")
            ),
        )
    )
    criteria.append(_d5(selected, mean_tests, har_test))
    criteria.append(
        Criterion("D6", paths_up >= MIN_PATHS, f"timing value above 0 on {paths_up} of 9 paths")
    )

    display = display_checks(data, cv, cv_splits, wf_splits, allowed[-1], workers=workers)
    note("displayed probabilities done")
    canaries = canary_diagnostic(data, wf_splits, selected, wf_fc, workers=workers)
    note("canaries done")

    # NVDA, reported only: U1's mean models, NVDA's own har
    nv_panel = weekly_panel(u3.daily, u3.risk_free, lag=1)
    nv_weights = {s.name: strategy_exposures(nvda, s, nv_fc)[0] for s in trials}
    nvda_results = evaluate(nv_panel, nv_weights | baseline_exposures(u3, nv_panel))
    note("NVDA scored")

    intervals = {
        name: annual_mean(gains[name], reps=reps, seed=seed + k) for k, name in enumerate(names)
    }
    first_test = pd.Timestamp(dates[wf_splits[0].test[0]])
    weeks, first_scored, last_scored = scored_span(wf[sel], panel)
    info = {
        "rows": n,
        "assets": int(data.rows["asset"].nunique()),
        "first_row": pd.Timestamp(dates[0]).date(),
        "last_row": pd.Timestamp(dates[-1]).date(),
        "dates": int(np.unique(dates).size),
        "labelled": int(np.isfinite(y_sr).sum()),
        "cv_train_rows": (
            int(min(s.train.size for s in cv_splits)),
            int(max(s.train.size for s in cv_splits)),
        ),
        "cv_har_fitted": (min(cv_har.fitted), max(cv_har.fitted)),
        "wf_refits": len(wf_splits),
        "wf_first_forecast": first_test.date(),
        "wf_har_fitted_first": wf_har.fitted[0],
        "wf_weeks": weeks,
        "wf_first_scored": first_scored,
        "wf_last_scored": last_scored,
        "reps": reps,
        "block": block,
        "spa": spa1,
        "spa_vs_benchmark": spa2,
        "stepm": [str(s) for s in sup1],
        "stepm_vs_benchmark": [str(s) for s in sup2],
        "pbo": pbo.pbo,
        "dsr_gains": deflated(gains, sel),
        "dsr_active": deflated(active, sel),
        "nvda_rows": len(nvda.rows),
        "nvda_har_refits": len(nv_splits),
        "seconds": time.perf_counter() - started,
        "environment": run_environment(),
    }
    return Development(
        u1=u1,
        u3=u3,
        data=data,
        nvda=nvda,
        strategies=trials,
        ens_parts=ens_parts,
        cpcv_tv=cpcv_tv,
        wf=wf,
        wf_panel=panel,
        wf_fc=wf_fc,
        stress=stress,
        family=family,
        allowed=allowed,
        selected=selected,
        criteria=criteria,
        tests={"tv": tv},
        mean_tests=mean_tests,
        har_test=har_test,
        display=display,
        canaries=canaries,
        nvda_results=nvda_results,
        nvda_panel=nv_panel,
        info=info,
        intervals=intervals,
    )


def scored_span(result: RuleResult, panel: Panel) -> tuple[int, object, object]:
    """How many weeks a result scored, the first one's start and the last one's end."""
    scored = result.gain.notna().any(axis=1).to_numpy()
    if not scored.any():
        raise RuntimeError(f"{result.name} scored no weeks")
    starts, ends = panel.schedule.starts[scored], panel.schedule.ends[scored]
    return int(scored.sum()), starts[0].date(), ends[-1].date()


def run_environment() -> str:
    """Where the run happened, for the report."""
    run = os.environ.get("GITHUB_RUN_ID")
    cpus = os.cpu_count()
    if run:
        commit = os.environ.get("GITHUB_SHA", "")[:7]
        return f"GitHub Actions run {run} (commit {commit}, {cpus} CPUs)"
    return f"a local machine ({cpus} CPUs)"


def _shape(strategy: Strategy) -> tuple:
    return (strategy.lam, strategy.leaves, strategy.trees)


def _d5(selected: Strategy, mean_tests: Sequence[MeanTest], har_test) -> Criterion:
    parts, passed = [], True
    if selected.kind != "zero":
        test = next(t for t in mean_tests if t.name == selected.mean_name)
        up = int((test.skill_paths > 0).sum())
        ok = test.cw_zero.pvalue < ALPHA and up >= MIN_PATHS
        detail = f"mean model: Clark-West p = {test.cw_zero.pvalue:.3f} vs the training mean"
        if test.cw_p is not None:
            ok = ok and test.cw_p.pvalue < ALPHA
            detail += f", p = {test.cw_p.pvalue:.3f} vs the same model on P"
        parts.append(detail + f"; skill above 0 on {up} of 9 paths")
        passed = passed and ok
    else:
        parts.append("mean model: the training mean, nothing to test")
    if selected.variance == "har":
        cw, skills = har_test
        up = int((skills > 0).sum())
        passed = passed and cw.pvalue < ALPHA and up >= MIN_PATHS
        parts.append(f"har: Clark-West p = {cw.pvalue:.3g} vs naive; skill above 0 on {up} of 9")
    else:
        parts.append("variance: naive, nothing to test")
    return Criterion("D5", bool(passed), "; ".join(parts))


# --- displayed probabilities -------------------------------------------------------------------


def display_checks(
    data: dataset.Dataset,
    cv,
    cv_splits,
    wf_splits,
    feature_set: str,
    *,
    workers: int | None,
) -> list[DisplayCheck]:
    """§8.3's development checks for ``y_up`` and ``y_dd``, with the penalty chosen by mean
    CPCV log-loss (ties: the larger penalty)."""
    main = experiment.Arrays.of(data)
    n = len(data.rows)
    cv_run = experiment.fit_displays(main, cv_splits, feature_set, workers=workers)
    cv_paths = cv.assemble_paths(cv_splits, cv_run.test, n)
    wf_run = experiment.fit_displays(main, wf_splits, feature_set, workers=workers)
    wf = average_over_splits(wf_splits, wf_run.test, n, allow_untested=True)
    index = {name: i for i, name in enumerate(experiment.DISPLAY_NAMES)}
    dates = data.times
    checks = []
    for target in experiment.DISPLAY_TARGETS:
        y = data.rows[target].to_numpy(dtype="float64")
        known = np.isfinite(y)
        base = cv_paths[..., index[f"{target}-base"]]
        per_lam = {}
        for lam in models.LOGISTIC_LAMBDAS:
            probs = cv_paths[..., index[f"{target}-{lam:g}"]]
            per_lam[lam] = float(
                np.mean([log_loss(probs[p][known], y[known]).mean() for p in range(len(probs))])
            )
        lam = min(models.LOGISTIC_LAMBDAS, key=lambda value: (per_lam[value], -value))
        chosen = cv_paths[..., index[f"{target}-{lam:g}"]]
        skills = path_skills(y, chosen, base, loss=log_loss)
        wf_p = wf[:, index[f"{target}-{lam:g}"]]
        wf_base = wf[:, index[f"{target}-base"]]
        tested = known & np.isfinite(wf_p)
        cw = cw_by_date(y, wf_base, wf_p, dates)
        checks.append(
            DisplayCheck(
                target,
                lam,
                per_lam,
                float(
                    np.mean([log_loss(base[p][known], y[known]).mean() for p in range(len(base))])
                ),
                skills,
                cw,
                calibration_slope(wf_p[tested], y[tested]),
                int(tested.sum()),
            )
        )
    return checks


# --- canaries -------------------------------------------------------------------------------


def canary_diagnostic(
    data: dataset.Dataset,
    wf_splits,
    selected: Strategy,
    wf_fc: Forecasts,
    *,
    workers: int | None,
) -> list[Canary]:
    """§4.3: the selected strategy's fitted mean models refitted in walk-forward with three
    noise columns added. A diagnostic, not a criterion."""
    if selected.kind == "zero":
        return []
    by_name = {spec.name: spec for spec in experiment.MEAN_SPECS}
    specs = [by_name[name] for name in selected.means]
    arrays = experiment.Arrays.of(data, extra=experiment.canary_columns(data))
    found = experiment.fit_canaries(arrays, wf_splits, specs, workers=workers)
    n = len(data.rows)
    out = []
    for j, spec in enumerate(specs):
        ranks = np.array([split_result[j][1] for split_result in found])
        forecasts = average_over_splits(
            wf_splits, [split_result[j][0] for split_result in found], n, allow_untested=True
        )
        original = wf_fc.means[0][:, experiment.MEAN_NAMES.index(spec.name)]
        tested = np.isfinite(forecasts)
        movement = float(
            np.mean(np.abs(forecasts[tested] - original[tested])) / np.std(original[tested])
        )
        out.append(
            Canary(
                spec.name,
                len(experiment.SET_COLUMNS[spec.features]) + 3,
                dict(zip(experiment.CANARIES, ranks.mean(axis=0).tolist(), strict=True)),
                movement,
            )
        )
    return out


# --- trial registry ---------------------------------------------------------------------------


def common_params(setting: Setting = BASE) -> dict[str, object]:
    return {
        **setting.params(),
        "horizon_weeks": HORIZON,
        "cpcv": {
            "groups": experiment.N_GROUPS,
            "test_groups": experiment.N_TEST_GROUPS,
            "embargo_weeks": 4,
        },
        "walk_forward": {
            "initial_dates": experiment.INITIAL_DATES,
            "refit_dates": experiment.REFIT_DATES,
        },
        "har_min_rows": experiment.HAR_MIN_ROWS,
    }


def record_trials(registry: TrialRegistry, dev: Development) -> int:
    """The 26 strategies on U1 (and their stress runs), their NVDA results, and the 6
    displayed-probability models. Returns how many entries were new."""
    added = 0

    def put(family: str, name: str, params: dict, universe: str, metrics: dict, note: str):
        nonlocal added
        known = registry.find(
            family=family, name=name, params=params, universe=universe, split=SPLIT
        )
        if known is None:
            registry.record(
                family=family,
                name=name,
                params=params,
                universe=universe,
                split=SPLIT,
                metrics=metrics,
                note=note,
            )
            added += 1

    end = universes.DEVELOPMENT_END.date()
    tv = timing_values(dev.wf)
    nv_tv = timing_values(dev.nvda_results)
    weeks = dev.info["wf_weeks"]
    for s in dev.strategies:
        paths = dev.cpcv_tv[s.name]
        put(
            FAMILY,
            s.name,
            {**s.params(), **common_params()},
            "U1",
            {
                "cpcv_median_timing_value": float(paths.median()),
                "cpcv_path_timing_values": [float(v) for v in paths],
                "walk_forward_timing_value": tv[s.name],
                "walk_forward_weeks": weeks,
            },
            f"{dev.u1.title}, to {end}",
        )
        for setting in STRESS:
            put(
                STRESS_FAMILY,
                s.name,
                {**s.params(), **common_params(setting)},
                "U1",
                {"walk_forward_timing_value": dev.stress[setting.name][s.name]},
                f"{dev.u1.title}, to {end}, {setting.name}",
            )
        put(
            FAMILY,
            s.name,
            {**s.params(), **common_params(), "mean_models": "U1 walk-forward, latest refit"},
            "U3",
            {"walk_forward_timing_value": nv_tv[s.name]},
            f"NVDA, to {end}; reported only",
        )
    features = list(experiment.SET_COLUMNS[dev.allowed[-1]])
    for check in dev.display:
        for lam in models.LOGISTIC_LAMBDAS:
            put(
                DISPLAY_FAMILY,
                f"logistic-{lam:g}-{check.target}",
                {
                    "target": check.target,
                    "lambda": lam,
                    "features": [experiment.COLUMNS[i] for i in features] + ["vol_level"],
                    **common_params(),
                },
                "U1",
                {"cpcv_mean_log_loss": check.cpcv_logloss[lam]},
                f"{dev.u1.title}, to {end}",
            )
    return added


# --- machine-readable results -------------------------------------------------------------------


def plain(value: object) -> object:
    """``value`` as JSON-ready Python: numpy scalars as numbers, tuples as lists, dates as
    ISO text and non-finite floats as None."""
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, datetime.date):
        return value.isoformat()
    raise TypeError(f"no JSON form for {type(value).__name__}")


def development_record(dev: Development, *, seed: int) -> dict:
    """What the holdout step reads back: the selected strategy and how to rebuild it, the
    allowed feature sets, the displayed probabilities' penalties, every pass/fail result, and
    the timing values that it must reproduce before it opens the holdouts."""
    info = dev.info
    record = {
        "format": 1,
        "development_end": universes.DEVELOPMENT_END.date(),
        "seed": seed,
        "reps": info["reps"],
        "commit": os.environ.get("GITHUB_SHA"),
        "environment": info["environment"],
        "rows": info["rows"],
        "strategies": {s.name: s.params() for s in dev.strategies},
        "ens_parts": dev.ens_parts,
        "family_tests": {
            name: {"t": cw.statistic, "p": cw.pvalue} for name, cw in dev.family.items()
        },
        "allowed_sets": dev.allowed,
        "selected": dev.selected.name,
        "criteria": {c.code: c.passed for c in dev.criteria},
        "development_pass": all(c.passed for c in dev.criteria),
        "display": {
            check.target: {"lambda": check.lam, "development_pass": check.development_pass}
            for check in dev.display
        },
        "cpcv_median_timing_values": dev.cpcv_tv.median().to_dict(),
        "walk_forward": {
            "weeks": info["wf_weeks"],
            "first_scored": info["wf_first_scored"],
            "last_scored": info["wf_last_scored"],
            "timing_values": timing_values(dev.wf),
        },
        "stress_timing_values": dev.stress,
        "tests": {
            "block": info["block"],
            "spa_p": info["spa"].consistent,
            "spa_vs_benchmark_p": info["spa_vs_benchmark"].consistent,
            "stepm": info["stepm"],
            "stepm_vs_benchmark": info["stepm_vs_benchmark"],
            "pbo": info["pbo"],
        },
        "nvda_timing_values": timing_values(dev.nvda_results),
    }
    return plain(record)


def record_json(dev: Development, *, seed: int) -> str:
    record = development_record(dev, seed=seed)
    return json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"


# --- the report -------------------------------------------------------------------------------


def _ci(interval: Interval) -> str:
    return (
        f"{pct(interval.estimate, 2, sign=True)} "
        f"[{pct(interval.low, 2, sign=True)}, {pct(interval.high, 2, sign=True)}]"
    )


def _panel_stats(result: RuleResult) -> tuple[float, float]:
    """Average exposure and exposure traded per year, over the scored asset-weeks."""
    scored = result.gain.notna().to_numpy()
    exposure = float(result.exposure.to_numpy()[scored].mean())
    traded = PERIODS_PER_YEAR * float(result.turnover.to_numpy()[scored].mean())
    return exposure, traded


def _drawdown_gap(result: RuleResult, hold: RuleResult) -> float:
    """Median over assets of the maximum drawdown minus buy-and-hold's, on the same weeks."""
    gaps = []
    for column in result.strategy.columns:
        scored = result.gain[column].notna().to_numpy()
        if scored.sum() < 2:
            continue
        mine = result.strategy[column].to_numpy()[scored]
        theirs = hold.strategy[column].to_numpy()[scored]
        gaps.append(max_drawdown(mine) - max_drawdown(theirs))
    return float(np.median(gaps)) if gaps else float("nan")


def report(dev: Development, *, registry: TrialRegistry, reps: int, seed: int) -> str:
    added = record_trials(registry, dev)
    info = dev.info
    tv = dev.tests["tv"]
    sel = dev.selected
    lines = [
        "# Models on the development period",
        "",
        f"Generated by `python -m nvtrack.model_report` (seed {seed}). Phase 5 of PLAN.md: the "
        "models, tests and rules of [PREREGISTRATION.md](PREREGISTRATION.md), run on U1's "
        f"development data (to {universes.DEVELOPMENT_END.date()}). Summary statistics only; "
        "no data. Software versions: `requirements-lock.txt` at this commit.",
        "",
        f"Run on {info['environment']}, in {info['seconds'] / 60:.0f} minutes.",
        "",
        "**This report is committed before the holdouts are opened** (§2.2, §9). Nothing after "
        f"{universes.DEVELOPMENT_END.date()} and nothing from U4 was read to make it.",
        "",
        "## Outcome",
        "",
        f"- **Selected strategy:** `{sel.name}` (highest median timing value over the 9 CPCV "
        "paths among the selectable strategies).",
        f"- **Development criteria:** {_verdict(dev.criteria)}.",
        "",
    ]
    lines += table(
        ["Criterion", "Result", "Detail"],
        [[c.code, "pass" if c.passed else "**fail**", c.detail] for c in dev.criteria],
    )
    lines += [
        "",
        "If every development criterion passes, the holdouts (§8.2) decide; if any fails, the "
        "selected strategy can't drive the recommendations (§8.4), and the holdout report "
        "checks whether a baseline passes instead.",
        "",
        "## Data and procedure",
        "",
        f"- **Rows.** {info['rows']:,} (asset, week) rows, {info['assets']} industries, "
        f"{info['dates']:,} weekly decisions from {info['first_row']} to {info['last_row']}; "
        f"{info['labelled']:,} have a complete 13-week label.",
        f"- **CPCV.** 10 groups of dates, 2 test groups: 45 splits and 9 paths, purged by label "
        f"end with a 4-week embargo. Training rows per split: {info['cv_train_rows'][0]:,} to "
        f"{info['cv_train_rows'][1]:,}. `har` fitted for {info['cv_har_fitted'][0]} to "
        f"{info['cv_har_fitted'][1]} assets per split.",
        f"- **Walk-forward.** {info['wf_refits']} fits: the first forecasts "
        f"{info['wf_first_forecast']} ({experiment.INITIAL_DATES} dates of training), then a "
        f"refit every {experiment.REFIT_DATES} dates. `har` fitted for "
        f"{info['wf_har_fitted_first']} assets at the first fit.",
        f"- **Scored weeks.** {info['wf_weeks']:,} weeks in walk-forward, from "
        f"{info['wf_first_scored']} to {info['wf_last_scored']}: the decision layer needs 52 "
        "forecasts per asset before its normal exists. Every strategy and baseline is scored on "
        "the same asset-weeks; likewise on each CPCV path.",
        "- **Scoring.** As for the baselines ([baselines.md](baselines.md)): 10 bp per unit "
        "traded, gamma 3, timing value against a constant position at the same average "
        "exposure.",
        "",
        "### Implementation details the pre-registration leaves open",
        "",
        "These were fixed in code before any model was fitted ([§14](PREREGISTRATION.md), "
        "amendment 1):",
        "",
        f"- `har` is fitted for an asset only with at least {experiment.HAR_MIN_ROWS} training "
        "rows: the labels that the walk-forward's 156-date initial window holds (156 - 13).",
        "- A row without a complete label still gets a forecast and a position, scored on its "
        "weekly return. For purging, its label is taken to end at the last session.",
        "- LightGBM's 100-tree models are the first 100 trees of the 300-tree fits: exactly the "
        "same model.",
        "- Ties in selection that §7.3 doesn't settle: `naive` before `har`. The displayed "
        "probabilities' penalty: the larger one on a tie in mean CPCV log-loss.",
        "- The lag-2 stress test keeps each decision's exposure and trades it one session "
        "later; nothing is refitted.",
        "",
    ]
    lines += _family_section(dev)
    lines += _trials_section(dev, tv)
    lines += _selection_section(dev, tv)
    lines += _tests_section(dev)
    lines += _forecast_section(dev)
    lines += _display_section(dev)
    lines += _canary_section(dev)
    lines += _nvda_section(dev)
    total = registry.verify()
    lines += [
        "## Trial registry",
        "",
        f"`{registry.path.as_posix()}` holds {total} entries (hash chain verified); this run "
        f"added {added}. By family:",
        "",
    ]
    counts = []
    for family in (FAMILY, STRESS_FAMILY, DISPLAY_FAMILY):
        for universe in ("U1", "U3"):
            count = registry.count(family=family, universe=universe)
            if count:
                counts.append([family, universe, str(count)])
    lines += table(["Family", "Universe", "Entries"], counts)
    lines += [
        "",
        "SPA, StepM, PBO and the deflated Sharpe ratio count the 33 development trials of §5.3: "
        "the 26 strategies and the 7 timing baselines. Stress runs and NVDA re-score the same "
        "trials; the displayed probabilities are forecasts, not strategies.",
        "",
    ]
    return "\n".join(lines)


def _verdict(criteria: Sequence[Criterion]) -> str:
    failed = [c.code for c in criteria if not c.passed]
    if not failed:
        return "all six pass"
    return "**fail** (" + ", ".join(failed) + ")"


def _family_section(dev: Development) -> list[str]:
    rows = []
    for label, result in dev.family.items():
        rows.append(
            [
                label,
                f"{result.statistic:.2f}",
                f"{result.pvalue:.3g}",
                "yes" if result.statistic > FAMILY_BAR else "no",
                str(result.n),
            ]
        )
    lines = [
        "## Feature families (§7.2)",
        "",
        "Clark-West on walk-forward forecasts of `y_sr` with `ridge` at lambda 1; per-row terms "
        "averaged across assets on each date, autocorrelation-consistent over 12 lags. A family "
        "is allowed with t above 3.",
        "",
    ]
    lines += table(["Comparison", "t", "p", "Above 3", "Dates"], rows)
    lines += [
        "",
        f"**Allowed feature sets:** {', '.join(dev.allowed)}. Every configuration was still run "
        "and counted as a trial.",
        "",
    ]
    return lines


def _trials_section(dev: Development, tv: pd.Series) -> list[str]:
    lines = [
        "## Every trial",
        "",
        "Timing value per year. CPCV: median over the 9 paths, their range, and how many are "
        "above 0. Walk-forward: with a 95% stationary-bootstrap interval. Exposure and traded "
        "/ year are averages over the scored asset-weeks.",
        "",
    ]
    rows = []
    for name in [s.name for s in dev.strategies] + list(TIMING_BASELINES):
        paths = dev.cpcv_tv[name]
        exposure, traded = _panel_stats(dev.wf[name])
        mark = " (selected)" if name == dev.selected.name else ""
        rows.append(
            [
                f"`{name}`{mark}",
                pct(paths.median(), 2, sign=True),
                f"{pct(paths.min(), 2, sign=True)} to {pct(paths.max(), 2, sign=True)}",
                f"{int((paths > 0).sum())} of 9",
                _ci(dev.intervals[name]),
                pct(exposure, 0),
                num(traded),
            ]
        )
    lines += table(
        [
            "Trial",
            "CPCV median",
            "CPCV range",
            "Paths > 0",
            "Walk-forward [95% CI]",
            "Exposure",
            "Traded / year",
        ],
        rows,
    )
    lines += [
        "",
        "**`ens` parts** (the best `ridge` and `lgbm` of each set by median CPCV timing value): "
        + "; ".join(f"{fs}: `{r}` and `{g}`" for fs, (r, g) in dev.ens_parts.items())
        + ".",
        "",
        "### Stress (walk-forward timing value)",
        "",
    ]
    names = [s.name for s in dev.strategies] + list(TIMING_BASELINES)
    rows = [
        [f"`{name}`", pct(tv[name], 2, sign=True)]
        + [pct(dev.stress[s.name][name], 2, sign=True) for s in STRESS]
        for name in names
    ]
    lines += table(["Trial", "Base", *[s.name for s in STRESS]], rows)
    return lines + [""]


def _selection_section(dev: Development, tv: pd.Series) -> list[str]:
    medians = dev.cpcv_tv.median()
    candidates = strategies.selectable(dev.strategies, dev.allowed)
    ranked = sorted(candidates, key=lambda s: (-medians[s.name], s.sort_key()))
    lines = [
        "## Selection (§7.3)",
        "",
        f"Selectable: `zero+naive`, `zero+har` and the strategies on {', '.join(dev.allowed)} "
        f"({len(candidates)} of 26). The top five by median CPCV timing value:",
        "",
    ]
    rows = [
        [
            str(k + 1),
            f"`{s.name}`",
            pct(medians[s.name], 2, sign=True),
            pct(tv[s.name], 2, sign=True),
        ]
        for k, s in enumerate(ranked[:5])
    ]
    lines += table(["Rank", "Strategy", "CPCV median", "Walk-forward"], rows)
    return lines + [""]


def _tests_section(dev: Development) -> list[str]:
    info = dev.info
    sel = dev.selected.name
    lines = [
        "## Tests on the walk-forward gains",
        "",
        f"- **SPA** (H0: no trial beats its constant position): p = "
        f"{info['spa'].consistent:.3f} over 33 trials (mean block {info['block']} weeks, "
        f"{info['reps']} resamples). StepM at 5% flags: "
        + (", ".join(f"`{s}`" for s in info["stepm"]) or "none")
        + ".",
        f"- **SPA against volatility targeting** (its weekly gains as the benchmark, the other "
        f"32 trials as alternatives): p = {info['spa_vs_benchmark'].consistent:.3f}. StepM "
        "flags: " + (", ".join(f"`{s}`" for s in info["stepm_vs_benchmark"]) or "none") + ".",
        f"- **PBO** (CSCV, {PARTITIONS} blocks, Sharpe ratios of the 33 trials' weekly gains): "
        f"{info['pbo']:.3f}.",
        f"- **Deflated Sharpe ratio** of `{sel}` (33 trials; reported, not a criterion): "
        f"{num(info['dsr_gains'], 3)} on its weekly gains, {num(info['dsr_active'], 3)} on its "
        "weekly active returns.",
        "",
    ]
    return lines


def _forecast_section(dev: Development) -> list[str]:
    lines = [
        "## Forecast tests",
        "",
        "Mean models (forecasting `y_sr`): Clark-West on walk-forward forecasts against the "
        "training mean, and against the same model on P for models using K or M; "
        "squared-error skill against the training mean on each CPCV path. D5 applies these to "
        "the selected strategy's mean model; the rest are shown for context.",
        "",
    ]
    rows = []
    for test in dev.mean_tests:
        rows.append(
            [
                f"`{test.name}`",
                f"{test.cw_zero.statistic:.2f}",
                f"{test.cw_zero.pvalue:.3g}",
                "" if test.cw_p is None else f"{test.cw_p.pvalue:.3g}",
                f"{int((test.skill_paths > 0).sum())} of 9",
                f"{np.median(test.skill_paths) * 100:+.3f}%",
            ]
        )
    lines += table(
        [
            "Mean model",
            "CW t vs mean",
            "p",
            "p vs same on P",
            "Skill > 0 (paths)",
            "Median path skill",
        ],
        rows,
    )
    cw, skills = dev.har_test
    lines += [
        "",
        f"**`har` vs `naive`** (log `y_rv`, fitted log values against log sigma2_63): "
        f"Clark-West t = {cw.statistic:.2f}, p = {cw.pvalue:.3g}; skill above 0 on "
        f"{int((skills > 0).sum())} of 9 CPCV paths (median {np.median(skills) * 100:+.1f}%).",
        "",
    ]
    return lines


def _display_section(dev: Development) -> list[str]:
    lines = [
        "## Displayed probabilities (§8.3), development checks",
        "",
        f"Logistic regression on {dev.allowed[-1]} plus `vol_level`; penalty chosen by mean "
        "CPCV log-loss. Shown on the site as calibrated only if these pass and the log-loss "
        "skill is above 0 on both holdouts.",
        "",
    ]
    rows = []
    for check in dev.display:
        rows.append(
            [
                f"`{check.target}`",
                f"{check.lam:g}",
                f"{int((check.skill_paths > 0).sum())} of 9",
                f"{check.cw.pvalue:.3g}",
                f"{check.slope:.2f}",
                "pass" if check.development_pass else "**fail**",
            ]
        )
    lines += table(
        [
            "Target",
            "Lambda",
            "Log-loss skill > 0 (paths)",
            "Clark-West p (Brier)",
            "Calibration slope",
            "Development checks",
        ],
        rows,
    )
    return lines + [""]


def _canary_section(dev: Development) -> list[str]:
    lines = ["## Canaries (§4.3, diagnostic only)", ""]
    if not dev.canaries:
        lines += [
            f"`{dev.selected.name}` fits no features, so there is nothing to test.",
            "",
        ]
        return lines
    lines += [
        "Mean importance rank of each noise column over the walk-forward refits (1 = most "
        "important), and how far the forecasts move when they are added (mean absolute change "
        "over the forecasts' standard deviation).",
        "",
    ]
    rows = [
        [
            f"`{c.model}`",
            *(f"{c.mean_rank[k]:.1f} of {c.n_features}" for k in experiment.CANARIES),
            f"{c.movement:.3f}",
        ]
        for c in dev.canaries
    ]
    lines += table(["Model", "i.i.d.", "AR(1) per asset", "AR(1) shared", "Movement"], rows)
    return lines + [""]


def _nvda_section(dev: Development) -> list[str]:
    results = dev.nvda_results
    tv = timing_values(results)
    hold = results[HOLD]
    weeks, first, last = scored_span(results[dev.selected.name], dev.nvda_panel)
    lines = [
        "## NVDA (reported only)",
        "",
        "Each week's forecast uses the U1 mean model of the latest walk-forward refit; `har` is "
        "fitted on NVDA's own rows (156 dates before its first forecast, a refit every 52). "
        f"{weeks} weeks scored, from {first} to {last}. One asset can't confirm an edge "
        "(§8.2).",
        "",
    ]
    rows = []
    shown = dict.fromkeys([dev.selected.name, "zero+naive", "zero+har", *TIMING_BASELINES])
    for name in shown:
        exposure, traded = _panel_stats(results[name])
        rows.append(
            [
                f"`{name}`",
                pct(tv[name], 2, sign=True),
                pct(exposure, 0),
                num(traded),
                pct(_drawdown_gap(results[name], hold), 1, sign=True),
            ]
        )
    lines += table(
        ["Trial", "Timing value", "Exposure", "Traded / year", "Max drawdown vs buy-and-hold"],
        rows,
    )
    return lines + [""]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", help="write the report to this file (default: print it)")
    parser.add_argument("--json", help="also write the machine-readable results to this file")
    parser.add_argument("--registry", default=str(REGISTRY), help="trial registry file")
    parser.add_argument("--reps", type=int, default=REPS, help="bootstrap and SPA resamples")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=None, help="parallel fitting processes")
    args = parser.parse_args(argv)
    u1, u3 = load_universes()
    dev = develop(
        u1,
        u3,
        store.load("fred"),
        workers=args.workers,
        reps=args.reps,
        seed=args.seed,
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    text = report(dev, registry=TrialRegistry(args.registry), reps=args.reps, seed=args.seed)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    else:
        sys.stdout.buffer.write(text.encode("utf-8"))
    if args.json:
        record = record_json(dev, seed=args.seed)
        Path(args.json).write_text(record, encoding="utf-8", newline="\n")
    print(f"done in {dev.info['seconds']:.0f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
