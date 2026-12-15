"""Fitting the pre-registered models and forecasting with them (docs/PREREGISTRATION.md §5,
§7.1).

Mean models are fitted pooled across a universe's assets; ``har`` is fitted per asset. Each
fit sees only its split's training rows that have the label it needs (``y_sr`` for the mean
models, ``y_rv`` for ``har``, ``y_up`` or ``y_dd`` for the displayed probabilities), with
features standardised by those rows' own means and deviations.

* **CPCV**: 10 groups of dates, 2 test groups (45 splits, 9 paths), purging by label end and
  a 4-week embargo.
* **Walk-forward**: the first 156 dates only train; then a refit every 52 dates, on the rows
  whose labels had ended by the first date it forecasts. Another universe's rows (NVDA, and
  the holdouts once opened) can be forecast by the latest refit at their date.

Implementation details the pre-registration leaves open, fixed before any model was fitted:

* ``har`` is fitted for an asset only with at least ``HAR_MIN_ROWS`` training rows, the
  number of labels the walk-forward's 156-date initial window holds (156 - 13). Where it
  isn't fitted, the asset has no ``har`` forecast in that split.
* LightGBM's 100-tree models are the first 100 trees of the 300-tree fits, which is exactly
  the same model (the tests check this).

Fits run in parallel processes. Each is deterministic, so results don't depend on how the
work is scheduled.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from nvtrack import models
from nvtrack.dataset import Dataset
from nvtrack.features import (
    DISPLAY_FEATURES,
    FEATURE_SETS,
    K_FEATURES,
    M_FEATURES,
    P_FEATURES,
)
from nvtrack.labels import HORIZON
from nvtrack.validation.cpcv import CombinatorialPurgedCV, CVSplit, walk_forward_splits

N_GROUPS = 10
N_TEST_GROUPS = 2
EMBARGO = pd.Timedelta(weeks=4)
INITIAL_DATES = 156
REFIT_DATES = 52
HAR_MIN_ROWS = INITIAL_DATES - HORIZON
COLUMNS = P_FEATURES + K_FEATURES + M_FEATURES + DISPLAY_FEATURES
SET_COLUMNS = {
    name: np.array([COLUMNS.index(c) for c in cols]) for name, cols in FEATURE_SETS.items()
}
MEAN_SPECS = tuple(models.mean_menu())
MEAN_NAMES = tuple(spec.name for spec in MEAN_SPECS)
DISPLAY_TARGETS = ("y_up", "y_dd")
# per target: the training base rate, then one column per penalty
DISPLAY_NAMES = tuple(
    f"{target}-{part}"
    for target in DISPLAY_TARGETS
    for part in ("base", *(f"{lam:g}" for lam in models.LOGISTIC_LAMBDAS))
)
CANARIES = ("canary_iid", "canary_ar_asset", "canary_ar_shared")
CANARY_PERSISTENCE = 0.98


@dataclass(frozen=True)
class Arrays:
    """A dataset's rows as plain arrays, in its row order."""

    x: np.ndarray  # rows x COLUMNS (and the canaries, if added), raw
    y_sr: np.ndarray
    y_up: np.ndarray
    y_dd: np.ndarray

    @classmethod
    def of(cls, data: Dataset, extra: np.ndarray | None = None) -> Arrays:
        x = data.matrix(COLUMNS)
        if extra is not None:
            x = np.column_stack([x, extra])
        rows = data.rows
        return cls(
            x,
            rows["y_sr"].to_numpy(dtype="float64"),
            rows["y_up"].to_numpy(dtype="float64"),
            rows["y_dd"].to_numpy(dtype="float64"),
        )


# --- splits ----------------------------------------------------------------------------------


def cpcv(data: Dataset) -> tuple[CombinatorialPurgedCV, list[CVSplit]]:
    cv = CombinatorialPurgedCV(N_GROUPS, N_TEST_GROUPS, EMBARGO)
    return cv, cv.split(data.times, data.label_end)


def walk_forward(data: Dataset) -> list[CVSplit]:
    return walk_forward_splits(
        data.times, data.label_end, initial_dates=INITIAL_DATES, refit_dates=REFIT_DATES
    )


def refit_starts(data: Dataset, splits: Sequence[CVSplit]) -> np.ndarray:
    """The first date each walk-forward refit forecasts."""
    times = data.times
    return np.array([times[split.test].min() for split in splits])


def latest_refit(starts: np.ndarray, times: np.ndarray) -> np.ndarray:
    """For each time, the latest refit that had started by then; -1 before the first."""
    return np.searchsorted(starts, times, side="right") - 1


# --- running the fits in parallel -----------------------------------------------------------

_STATE: dict[str, Any] = {}


def _init(main: Arrays, external: Arrays | None) -> None:
    _STATE["main"] = main
    _STATE["external"] = external


def run_tasks(
    fn: Callable[[Any], Any],
    tasks: Sequence[Any],
    main: Arrays,
    external: Arrays | None = None,
    *,
    workers: int | None = None,
) -> list[Any]:
    """``fn`` on every task, in order, with ``main`` (and ``external``) loaded once per
    worker process. ``workers=1`` runs here, without processes."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(tasks) <= 1:
        _init(main, external)
        try:
            return [fn(task) for task in tasks]
        finally:
            _STATE.clear()
    # Workers start as fresh interpreters on every platform: a forked copy of a process
    # that has already run LightGBM's OpenMP threads can deadlock (as on Linux CI).
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init,
        initargs=(main, external),
    ) as pool:
        return list(pool.map(fn, tasks))


# --- mean models -------------------------------------------------------------------------------


def mean_forecasts(
    x: np.ndarray, y_sr: np.ndarray, train: np.ndarray, x_pred: np.ndarray
) -> np.ndarray:
    """Forecasts of ``y_sr`` for the rows of ``x_pred`` by every mean model (columns in
    ``MEAN_NAMES`` order), fitted on the rows ``train`` of ``x`` that have a label."""
    usable = train[np.isfinite(y_sr[train])]
    y = models.clip_target(y_sr[usable])
    out = {"zero": np.full(x_pred.shape[0], float(y.mean()))}
    for name, cols in SET_COLUMNS.items():
        raw = x[np.ix_(usable, cols)]
        scaler = models.Standardizer().fit(raw)
        z = scaler.transform(raw)
        z_pred = scaler.transform(x_pred[:, cols])
        for lam in models.RIDGE_LAMBDAS:
            intercept, coef = models.fit_ridge(z, y, lam)
            out[models.MeanSpec("ridge", name, lam=lam).name] = intercept + z_pred @ coef
        for leaves in sorted({shape[0] for shape in models.LGBM_SHAPES}):
            counts = sorted(t for lv, t in models.LGBM_SHAPES if lv == leaves)
            booster = models.fit_lgbm(z, y, leaves, counts[-1])
            for trees in counts:
                spec = models.MeanSpec("lgbm", name, leaves=leaves, trees=trees)
                out[spec.name] = booster.predict(z_pred, num_iteration=trees)
    return np.column_stack([out[name] for name in MEAN_NAMES])


def _mean_task(task: tuple[np.ndarray, np.ndarray, np.ndarray | None]) -> np.ndarray:
    train, test, external = task
    main: Arrays = _STATE["main"]
    x_pred = main.x[test]
    if external is not None:
        x_pred = np.vstack([x_pred, _STATE["external"].x[external]])
    return mean_forecasts(main.x, main.y_sr, train, x_pred)


@dataclass(frozen=True)
class MeanRun:
    """Mean forecasts of one set of splits."""

    test: list[np.ndarray]  # per split: test rows x MEAN_NAMES
    external: np.ndarray | None  # external rows x MEAN_NAMES (NaN before the first refit)


def fit_means(
    main: Arrays,
    splits: Sequence[CVSplit],
    *,
    external: Arrays | None = None,
    external_split: np.ndarray | None = None,
    workers: int | None = None,
) -> MeanRun:
    """Every mean model on every split. ``external_split`` gives, for each external row, the
    split whose models forecast it (-1: none)."""
    tasks = []
    for s, split in enumerate(splits):
        rows = None
        if external is not None and external_split is not None:
            rows = np.flatnonzero(external_split == s)
        tasks.append((split.train, split.test, rows))
    results = run_tasks(_mean_task, tasks, main, external, workers=workers)
    test, ext = [], None
    if external is not None:
        ext = np.full((external.x.shape[0], len(MEAN_NAMES)), np.nan)
    for split, (_, _, rows), result in zip(splits, tasks, results, strict=True):
        test.append(result[: split.test.size])
        if ext is not None and rows is not None:
            ext[rows] = result[split.test.size :]
    return MeanRun(test, ext)


# --- variance model ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HarArrays:
    design: np.ndarray  # rows x 4: intercept, log sigma2_5, log sigma2_21, log sigma2_63
    y_rv: np.ndarray
    asset: np.ndarray

    @classmethod
    def of(cls, data: Dataset) -> HarArrays:
        rows = data.rows
        design = models.har_design(
            rows["sigma2_5"].to_numpy(), rows["sigma2_21"].to_numpy(), rows["sigma2_63"].to_numpy()
        )
        return cls(design, rows["y_rv"].to_numpy(dtype="float64"), data.asset_codes)


def fit_har(
    har: HarArrays, train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per asset: ``har`` fitted on its training rows that have a label, forecasting its test
    rows. Returns the variance forecasts, the fitted log values (NaN where the asset has
    fewer than ``HAR_MIN_ROWS`` training rows) and how many assets were fitted."""
    variance = np.full(test.size, np.nan)
    log_fit = np.full(test.size, np.nan)
    usable = train[np.isfinite(har.y_rv[train]) & np.isfinite(har.design[train]).all(axis=1)]
    fitted = 0
    for code in np.unique(har.asset[test]):
        own = usable[har.asset[usable] == code]
        if own.size < HAR_MIN_ROWS:
            continue
        fit = models.fit_har(har.design[own], har.y_rv[own])
        where = np.flatnonzero(har.asset[test] == code)
        design = har.design[test[where]]
        variance[where] = fit.forecast(design)
        log_fit[where] = fit.log_fit(design)
        fitted += 1
    return variance, log_fit, fitted


@dataclass(frozen=True)
class HarRun:
    variance: list[np.ndarray]  # per split, aligned with split.test
    log_fit: list[np.ndarray]
    fitted: list[int]  # assets fitted per split


def fit_hars(har: HarArrays, splits: Sequence[CVSplit]) -> HarRun:
    found = [fit_har(har, split.train, split.test) for split in splits]
    return HarRun([f[0] for f in found], [f[1] for f in found], [f[2] for f in found])


# --- displayed probabilities ------------------------------------------------------------------


def display_forecasts(
    x: np.ndarray,
    targets: dict[str, np.ndarray],
    train: np.ndarray,
    x_pred: np.ndarray,
    columns: np.ndarray,
) -> np.ndarray:
    """Per target in ``DISPLAY_TARGETS``: the training base rate, then the logistic models'
    probabilities for each penalty (columns in ``DISPLAY_NAMES`` order)."""
    out = []
    for target in DISPLAY_TARGETS:
        y_all = targets[target]
        usable = train[np.isfinite(y_all[train])]
        y = y_all[usable]
        raw = x[np.ix_(usable, columns)]
        scaler = models.Standardizer().fit(raw)
        z = scaler.transform(raw)
        z_pred = scaler.transform(x_pred[:, columns])
        out.append(np.full(x_pred.shape[0], float(y.mean())))
        for lam in models.LOGISTIC_LAMBDAS:
            intercept, coef = models.fit_logistic(z, y, lam)
            out.append(models.predict_logistic(z_pred, intercept, coef))
    return np.column_stack(out)


def _display_task(task: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]):
    train, test, columns, external = task
    main: Arrays = _STATE["main"]
    x_pred = main.x[test]
    if external is not None:
        x_pred = np.vstack([x_pred, _STATE["external"].x[external]])
    return display_forecasts(main.x, {"y_up": main.y_up, "y_dd": main.y_dd}, train, x_pred, columns)


def display_columns(feature_set: str) -> np.ndarray:
    """The displayed probabilities' features: the allowed set plus ``vol_level``."""
    extra = [COLUMNS.index(c) for c in DISPLAY_FEATURES]
    return np.concatenate([SET_COLUMNS[feature_set], extra])


def fit_displays(
    main: Arrays,
    splits: Sequence[CVSplit],
    feature_set: str,
    *,
    external: Arrays | None = None,
    external_split: np.ndarray | None = None,
    workers: int | None = None,
) -> MeanRun:
    columns = display_columns(feature_set)
    tasks = []
    for s, split in enumerate(splits):
        rows = None
        if external is not None and external_split is not None:
            rows = np.flatnonzero(external_split == s)
        tasks.append((split.train, split.test, columns, rows))
    results = run_tasks(_display_task, tasks, main, external, workers=workers)
    test, ext = [], None
    if external is not None:
        ext = np.full((external.x.shape[0], len(DISPLAY_NAMES)), np.nan)
    for split, task, result in zip(splits, tasks, results, strict=True):
        test.append(result[: split.test.size])
        if ext is not None and task[3] is not None:
            ext[task[3]] = result[split.test.size :]
    return MeanRun(test, ext)


# --- canaries ---------------------------------------------------------------------------------


def canary_columns(data: Dataset, seed: int = models.SEED) -> np.ndarray:
    """Three pure-noise features (§4.3), from one generator in this order: i.i.d. normal per
    row; an AR(1) per asset over the weekly decisions with persistence 0.98; one AR(1) over
    the decisions shared by every asset. Each has unit variance."""
    rng = np.random.default_rng(seed)
    n_dates = len(data.schedule)
    n_assets = data.universe.daily.shape[1]
    iid = rng.standard_normal(len(data.rows))
    scale = np.sqrt(1.0 - CANARY_PERSISTENCE**2)

    def ar(shocks: np.ndarray) -> np.ndarray:
        out = np.empty_like(shocks)
        out[0] = shocks[0]
        for t in range(1, shocks.shape[0]):
            out[t] = CANARY_PERSISTENCE * out[t - 1] + scale * shocks[t]
        return out

    per_asset = ar(rng.standard_normal((n_dates, n_assets)))
    shared = ar(rng.standard_normal(n_dates))
    dates, codes = data.decision_codes, data.asset_codes
    return np.column_stack([iid, per_asset[dates, codes], shared[dates]])


def importance_ranks(importance: np.ndarray) -> np.ndarray:
    """Rank of each feature by importance: 1 is the most important; ties share a mean rank."""
    return stats.rankdata(-np.asarray(importance, dtype="float64"), method="average")


def canary_forecasts(
    x: np.ndarray, y_sr: np.ndarray, train: np.ndarray, test: np.ndarray, spec: models.MeanSpec
) -> tuple[np.ndarray, np.ndarray]:
    """``spec`` refitted with the canaries (the last three columns of ``x``) added to its
    features: its forecasts for ``test`` and the canaries' importance ranks among all its
    features (|standardised coefficient| for ridge, total gain for LightGBM)."""
    n_base = len(COLUMNS)
    columns = np.concatenate([SET_COLUMNS[spec.features], np.arange(n_base, n_base + 3)])
    usable = train[np.isfinite(y_sr[train])]
    y = models.clip_target(y_sr[usable])
    raw = x[np.ix_(usable, columns)]
    scaler = models.Standardizer().fit(raw)
    z = scaler.transform(raw)
    z_test = scaler.transform(x[np.ix_(test, columns)])
    if spec.kind == "ridge":
        intercept, coef = models.fit_ridge(z, y, float(spec.lam))
        forecast, importance = intercept + z_test @ coef, np.abs(coef)
    elif spec.kind == "lgbm":
        booster = models.fit_lgbm(z, y, int(spec.leaves), int(spec.trees))
        forecast = booster.predict(z_test)
        importance = booster.feature_importance(importance_type="gain")
    else:
        raise ValueError(f"{spec.name} has no features to test")
    return forecast, importance_ranks(importance)[-3:]


def _canary_task(task: tuple[np.ndarray, np.ndarray, tuple[models.MeanSpec, ...]]):
    train, test, specs = task
    main: Arrays = _STATE["main"]
    return [canary_forecasts(main.x, main.y_sr, train, test, spec) for spec in specs]


def fit_canaries(
    main: Arrays,
    splits: Sequence[CVSplit],
    specs: Sequence[models.MeanSpec],
    *,
    workers: int | None = None,
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Per split, per spec: forecasts with the canaries and their importance ranks.
    ``main.x`` must hold the canaries as its last three columns."""
    if main.x.shape[1] != len(COLUMNS) + 3:
        raise ValueError("add the three canary columns to the features first")
    tasks = [(split.train, split.test, tuple(specs)) for split in splits]
    return run_tasks(_canary_task, tasks, main, workers=workers)
