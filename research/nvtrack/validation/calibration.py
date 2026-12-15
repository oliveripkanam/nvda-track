"""Calibration of the validation harness on synthetic markets (PLAN.md §7.7).

The harness is run many times on synthetic data where the truth is known.

* **Forecasts.** A one-feature linear model is fitted on expanding windows (walk-forward,
  refitted yearly, learning only from labels that have ended) and compared out of sample
  with the training mean, which it nests, by the Clark-West test at the label horizon. The
  per-row terms are averaged across assets on each date. For contrast the same comparison is
  also run on CPCV predictions, and without the Clark-West adjustment (plain DM). Pure noise
  is also run in more settings, to check the spread of the test statistic.
* **Strategies.** Timing rules on a panel of assets are compared with constant positions of
  the same average exposure in each asset, by their per-period mean-variance utility gains:
  SPA and StepM on the gains, PBO across the rules, and the deflated Sharpe ratio of the
  selected rule's gains and of its active returns.

Pure noise must be flagged no more often than the nominal 5% allows, beyond Monte Carlo
error. Injected signals of known strength (IC 0.05 and 0.10) measure the harness's real power.

Run ``python -m nvtrack.validation.calibration`` for the full-size report.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from nvtrack.validation.cpcv import (
    CombinatorialPurgedCV,
    CVSplit,
    average_over_splits,
    walk_forward_splits,
)
from nvtrack.validation.dsr import deflated_sharpe_from_returns
from nvtrack.validation.forecast import clark_west_adjusted, diebold_mariano, mspe_adjusted_test
from nvtrack.validation.metrics import mean_variance_utility, sharpe_ratio, strategy_returns
from nvtrack.validation.pbo import probability_of_backtest_overfitting
from nvtrack.validation.power import effective_observations, power_of
from nvtrack.validation.spa import spa_test, superior_models
from nvtrack.validation.synthetic import ar1_noise, forward_returns, garch_t_returns, inject_signal

WEEKLY_DRIFT = 0.002  # log return, about 10% a year
WEEKLY_VOL = 0.045  # about 32% a year
INITIAL_WEEKS = 156  # walk-forward: three years of training before the first test
REFIT_WEEKS = 52  # and a refit every year
Rule = Literal["graded", "binary"]


def max_false_positives(n_trials: int, alpha: float = 0.05, confidence: float = 0.999) -> int:
    """Largest count of rejections among ``n_trials`` null trials still consistent, at the
    given confidence, with a true false-positive rate of ``alpha``."""
    return int(stats.binom.ppf(confidence, n_trials, alpha))


def _log_returns(
    n_periods: int, n_assets: int, n_markets: int, correlation: float, seed: int
) -> np.ndarray:
    """Weekly GARCH(1,1)-t log returns, n_periods x (n_assets * n_markets); column
    asset * n_markets + market. ``correlation`` is the share of each asset's variance that
    comes from a factor common to its market."""
    if not 0.0 <= correlation < 1.0:
        raise ValueError("correlation must be in [0, 1)")
    shocks = garch_t_returns(
        n_periods, n_assets * n_markets, mean=0.0, daily_vol=WEEKLY_VOL, seed=seed
    )
    if correlation:
        common = garch_t_returns(
            n_periods, n_markets, mean=0.0, daily_vol=WEEKLY_VOL, seed=seed + 1
        )
        shocks = (
            np.sqrt(correlation) * np.tile(common, n_assets) + np.sqrt(1 - correlation) * shocks
        )
    return WEEKLY_DRIFT + shocks


# --- Forecast harness -------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticPanel:
    times: pd.DatetimeIndex  # decision time of each row; rows are date-major
    label_end: pd.DatetimeIndex
    features: np.ndarray  # rows x simulations
    labels: np.ndarray  # forward log returns over ``horizon`` weeks, rows x simulations
    n_dates: int
    n_assets: int
    horizon: int


def synthetic_panel(
    *,
    n_dates: int,
    n_assets: int,
    n_sims: int,
    horizon: int,
    ic: float,
    seed: int,
    persistence: float = 0.9,
    correlation: float = 0.0,
) -> SyntheticPanel:
    """``n_sims`` independent markets of ``n_assets`` assets with weekly GARCH-t returns, and
    a feature per asset whose correlation with the asset's forward return is ``ic``. The
    feature's noise is AR(1) with the given weekly persistence, like a slow-moving real
    feature."""
    returns = _log_returns(n_dates + horizon, n_assets, n_sims, correlation, seed)
    labels = forward_returns(returns, horizon)[:n_dates]
    features = inject_signal(labels, ic, seed=seed + 2, persistence=persistence)
    dates = pd.date_range("2000-01-07", periods=n_dates, freq="W-FRI")
    times = dates.repeat(n_assets)
    return SyntheticPanel(
        times=times,
        label_end=times + pd.Timedelta(weeks=horizon),
        features=features.reshape(n_dates * n_assets, n_sims),
        labels=labels.reshape(n_dates * n_assets, n_sims),
        n_dates=n_dates,
        n_assets=n_assets,
        horizon=horizon,
    )


def _fit_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares line per column; returns (test predictions, training mean of y)."""
    x_mean, y_mean = x_train.mean(axis=0), y_train.mean(axis=0)
    x_dev = x_train - x_mean
    slope = (x_dev * (y_train - y_mean)).sum(axis=0) / (x_dev**2).sum(axis=0)
    return y_mean + slope * (x_test - x_mean), y_mean


def out_of_sample_terms(
    panel: SyntheticPanel, splits: Sequence[CVSplit]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-sample terms on each tested date, averaged over the splits that tested a row
    (in CPCV, the backtest paths) and across assets: the model's squared error, the training
    mean's squared error and the Clark-West adjusted term, each n_tested_dates x n_sims."""
    x, y = panel.features, panel.labels

    def per_split() -> Iterator[np.ndarray]:
        for split in splits:
            prediction, mean = _fit_predict(x[split.train], y[split.train], x[split.test])
            actual = y[split.test]
            null = np.broadcast_to(mean, actual.shape)
            yield np.stack(
                [
                    (actual - prediction) ** 2,
                    (actual - null) ** 2,
                    clark_west_adjusted(actual, null, prediction),
                ],
                axis=1,
            )

    rows = average_over_splits(splits, per_split(), y.shape[0], allow_untested=True)
    per_date = rows.reshape(panel.n_dates, panel.n_assets, 3, -1).mean(axis=1)
    per_date = per_date[~np.isnan(per_date[:, 0, 0])]  # splits test whole dates
    return per_date[:, 0], per_date[:, 1], per_date[:, 2]


@dataclass(frozen=True)
class ForecastScenario:
    walk_forward: np.ndarray  # Clark-West p-values on walk-forward predictions (the test used)
    walk_forward_dm: np.ndarray  # plain Diebold-Mariano on the same squared errors
    cpcv: np.ndarray | None  # Clark-West p-values on CPCV predictions, for contrast
    walk_forward_t: np.ndarray  # the Clark-West statistics behind those p-values
    cpcv_t: np.ndarray | None


def forecast_scenario(
    panel: SyntheticPanel,
    walk_forward: Sequence[CVSplit],
    cpcv: Sequence[CVSplit] | None = None,
) -> ForecastScenario:
    """One-sided tests (the model beats the training mean), one per simulated market."""
    h = panel.horizon
    model, null, adjusted = out_of_sample_terms(panel, walk_forward)
    cw = [mspe_adjusted_test(column, horizon=h) for column in adjusted.T]
    dm = [
        diebold_mariano(m, b, horizon=h, alternative="a_better").pvalue
        for m, b in zip(model.T, null.T, strict=True)
    ]
    crossed = None
    if cpcv is not None:
        _, _, adjusted_cpcv = out_of_sample_terms(panel, cpcv)
        crossed = [mspe_adjusted_test(column, horizon=h) for column in adjusted_cpcv.T]
    return ForecastScenario(
        walk_forward=np.array([r.pvalue for r in cw]),
        walk_forward_dm=np.array(dm),
        cpcv=None if crossed is None else np.array([r.pvalue for r in crossed]),
        walk_forward_t=np.array([r.statistic for r in cw]),
        cpcv_t=None if crossed is None else np.array([r.statistic for r in crossed]),
    )


def null_scenario(
    *,
    n_dates: int,
    n_assets: int,
    n_sims: int,
    horizon: int,
    seed: int = 0,
    persistence: float = 0.9,
    initial_dates: int = INITIAL_WEEKS,
    refit_dates: int = REFIT_WEEKS,
) -> ForecastScenario:
    """Pure noise alone, tested on both walk-forward and CPCV predictions. With the same
    arguments it equals ``calibrate_forecasts(...).noise``."""
    noise = synthetic_panel(
        n_dates=n_dates,
        n_assets=n_assets,
        n_sims=n_sims,
        horizon=horizon,
        ic=0.0,
        seed=seed,
        persistence=persistence,
    )
    walk = walk_forward_splits(
        noise.times, noise.label_end, initial_dates=initial_dates, refit_dates=refit_dates
    )
    cpcv = CombinatorialPurgedCV().split(noise.times, noise.label_end)
    return forecast_scenario(noise, walk, cpcv)


@dataclass(frozen=True)
class ForecastCalibration:
    noise: ForecastScenario
    shuffled: ForecastScenario  # real signal (IC 0.10) with labels shuffled across dates
    signal: dict[float, ForecastScenario]
    effective_observations: float  # independent walk-forward test labels, all assets


def calibrate_forecasts(
    *,
    n_dates: int,
    n_assets: int,
    n_sims: int,
    horizon: int,
    seed: int = 0,
    persistence: float = 0.9,
    correlation: float = 0.0,
    ics: Sequence[float] = (0.05, 0.10),
    initial_dates: int = INITIAL_WEEKS,
    refit_dates: int = REFIT_WEEKS,
    with_cpcv: bool = True,
) -> ForecastCalibration:
    def panel(ic: float, offset: int) -> SyntheticPanel:
        return synthetic_panel(
            n_dates=n_dates,
            n_assets=n_assets,
            n_sims=n_sims,
            horizon=horizon,
            ic=ic,
            seed=seed + offset,
            persistence=persistence,
            correlation=correlation,
        )

    noise = panel(0.0, 0)
    walk = walk_forward_splits(
        noise.times, noise.label_end, initial_dates=initial_dates, refit_dates=refit_dates
    )
    cpcv = CombinatorialPurgedCV().split(noise.times, noise.label_end) if with_cpcv else None

    real = panel(0.10, 100)
    order = np.random.default_rng(seed + 200).permutation(n_dates)
    labels = real.labels.reshape(n_dates, n_assets, n_sims)[order].reshape(real.labels.shape)
    shuffled = SyntheticPanel(
        real.times, real.label_end, real.features, labels, n_dates, n_assets, horizon
    )
    signal = {
        ic: forecast_scenario(panel(ic, 300 + 100 * k), walk, cpcv) for k, ic in enumerate(ics)
    }
    tested = n_dates - initial_dates
    return ForecastCalibration(
        noise=forecast_scenario(noise, walk, cpcv),
        shuffled=forecast_scenario(shuffled, walk, cpcv),
        signal=signal,
        effective_observations=effective_observations(tested, horizon, persistence=persistence)
        * n_assets,
    )


# --- Strategy harness -------------------------------------------------------------------------


def exposure_rule(signal: np.ndarray, rule: Rule) -> np.ndarray:
    """Exposure from a standardised signal: ``binary`` is long when the signal is positive,
    flat otherwise; ``graded`` is 0, 25, 50, 75 or 100% (the decision layer's steps, PLAN.md
    §6.4): 50% for a signal within half a standard deviation of zero, one step per standard
    deviation beyond that."""
    if rule == "binary":
        return (signal > 0).astype("float64")
    if rule == "graded":
        return np.clip(np.round(2.0 + signal) / 4.0, 0.0, 1.0)
    raise ValueError(f"unknown rule: {rule!r}")


@dataclass(frozen=True)
class StrategyTrial:
    spa_pvalue: float  # H0: no rule beats its exposure-matched constant positions
    stepm_hit: bool  # StepM at 5% flags the informed rule (on pure noise: flags any rule)
    dsr_gains: float  # deflated Sharpe ratio of the selected rule's utility gains
    dsr_active: float  # and of its active returns
    pbo: float
    best_is_signal: bool  # whether the selected rule (highest timing value) is the informed one


def _deflated(series: np.ndarray, selected: int) -> float:
    """DSR of column ``selected``, deflated for all the columns as trials."""
    sharpes = np.nan_to_num([sharpe_ratio(series[:, j]) for j in range(series.shape[1])], nan=0.0)
    return deflated_sharpe_from_returns(
        series[:, selected], n_trials=series.shape[1], var_sharpe=float(np.var(sharpes, ddof=1))
    )


def strategy_trial(
    *,
    n_periods: int,
    n_assets: int,
    n_strategies: int,
    ic: float,
    seed: int,
    rule: Rule = "graded",
    gamma: float = 3.0,
    cost: float = 0.001,
    persistence: float = 0.9,
    correlation: float = 0.0,
    block_size: int = 8,
    reps: int = 500,
    n_partitions: int = 16,
) -> StrategyTrial:
    """One synthetic market and ``n_strategies`` timing rules, each applied to every asset
    with its own persistent signal per asset. With ``ic`` > 0 the first rule's signals have
    that correlation with each asset's next-week return; the other rules are pure noise.

    Per period, a rule's utility gain and active return are averaged across assets: its
    mean-variance utility, and its return, minus those of constant positions with the same
    average exposure in each asset. SPA, StepM and PBO use the gains, whose mean is the
    timing value. The rule with the highest timing value is the one selected; its deflated
    Sharpe ratio is computed on both series."""
    returns = np.expm1(_log_returns(n_periods + 1, n_assets, 1, correlation, seed))
    nxt = returns[1:]  # the week each signal row is used for
    signals = ar1_noise((n_periods, n_strategies, n_assets), persistence, seed + 2)
    if ic:
        z = (nxt - nxt.mean(axis=0)) / nxt.std(axis=0)
        signals[:, 0] = ic * z + np.sqrt(1 - ic**2) * signals[:, 0]
    exposures = exposure_rule(signals, rule)

    gain = np.empty((n_periods, n_strategies))
    active = np.empty((n_periods, n_strategies))
    for j in range(n_strategies):
        w = exposures[:, j]
        timed = strategy_returns(nxt, w, cost=cost)
        constant = strategy_returns(nxt, np.broadcast_to(w.mean(axis=0), w.shape))
        utility = mean_variance_utility(timed, gamma) - mean_variance_utility(constant, gamma)
        gain[:, j] = utility.mean(axis=1)
        active[:, j] = (timed - constant).mean(axis=1)

    zero = np.zeros(n_periods)
    spa = spa_test(zero, -gain, block_size=block_size, reps=reps, seed=seed)
    superior = superior_models(zero, -gain, size=0.05, block_size=block_size, reps=reps, seed=seed)
    best = int(np.argmax(gain.mean(axis=0)))
    return StrategyTrial(
        spa_pvalue=spa.consistent,
        stepm_hit=(0 in superior) if ic else bool(superior),
        dsr_gains=_deflated(gain, best),
        dsr_active=_deflated(active, best),
        pbo=probability_of_backtest_overfitting(gain, n_partitions).pbo,
        best_is_signal=bool(ic) and best == 0,
    )


def calibrate_strategies(*, n_sims: int, seed: int = 0, **kwargs) -> list[StrategyTrial]:
    """``n_sims`` independent strategy trials; keyword arguments go to ``strategy_trial``."""
    return [strategy_trial(seed=seed + 7919 * k, **kwargs) for k in range(n_sims)]


# --- Report -----------------------------------------------------------------------------------


def _rate(pvalues: np.ndarray | None, alpha: float = 0.05) -> str:
    if pvalues is None:
        return "n/a"
    hits = int((np.asarray(pvalues) < alpha).sum())
    return f"{hits / len(pvalues):.1%} ({hits}/{len(pvalues)})"


def _null_row(
    n_assets: int, n_dates: int, horizon: int, persistence: float, scenario: ForecastScenario
) -> str:
    cells = [f"{n_assets}", f"{n_dates}", f"{horizon}", f"{persistence:g}"]
    for pvalues, statistics in (
        (scenario.walk_forward, scenario.walk_forward_t),
        (scenario.cpcv, scenario.cpcv_t),
    ):
        if pvalues is None or statistics is None:
            cells += ["n/a", "n/a", "n/a"]
            continue
        cells += [
            _rate(pvalues),
            f"{np.mean(statistics):+.2f}",
            f"{np.std(statistics, ddof=1):.2f}",
        ]
    return "| " + " | ".join(cells) + " |"


def _strategy_rows(trials_by_name: dict[str, list[StrategyTrial]]) -> list[str]:
    lines = [
        "| Scenario | SPA p < 0.05 | StepM flags | DSR >= 0.95, gains "
        "| DSR >= 0.95, active returns | PBO <= 0.2 | Mean PBO "
        "| Selected rule is the informed one |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, trials in trials_by_name.items():
        spa = np.array([t.spa_pvalue for t in trials])
        stepm = np.mean([t.stepm_hit for t in trials])
        gains = np.mean([t.dsr_gains >= 0.95 for t in trials])
        active = np.mean([t.dsr_active >= 0.95 for t in trials])
        pbo = np.array([t.pbo for t in trials])
        informed = f"{np.mean([t.best_is_signal for t in trials]):.0%}" if "IC" in name else "n/a"
        lines.append(
            f"| {name} | {_rate(spa)} | {stepm:.1%} | {gains:.1%} | {active:.1%} "
            f"| {np.mean(pbo <= 0.2):.1%} | {pbo.mean():.2f} | {informed} |"
        )
    return lines


def report(*, n_sims: int, strategy_sims: int, seed: int, quick: bool) -> str:
    """Markdown report of the calibration runs."""
    # null_settings: (assets, weeks, horizon, feature persistence) for the pure-noise table
    if quick:
        f_dates, f_assets, f_horizon = 520, 10, 4
        settings = [("1 asset", 1, 520), ("10 assets", 10, 520)]
        null_settings = [(10, 520, 4, 0.98), (1, 520, 4, 0.9)]
    else:
        f_dates, f_assets, f_horizon = 1040, 20, 13
        settings = [("1 asset", 1, 1200), ("20 assets", 20, 1040)]
        null_settings = [
            (20, 1040, 4, 0.9),
            (20, 1040, 13, 0.98),
            (20, 1040, 13, 0.0),
            (1, 1200, 13, 0.9),
            (1, 1200, 4, 0.9),
            (8, 416, 4, 0.9),
        ]
    started = time.perf_counter()
    limit = max_false_positives(n_sims)
    forecasts = calibrate_forecasts(
        n_dates=f_dates, n_assets=f_assets, n_sims=n_sims, horizon=f_horizon, seed=seed
    )
    n_eff = forecasts.effective_observations
    tested = f_dates - INITIAL_WEEKS
    lines = [
        "# Harness calibration on synthetic markets",
        "",
        f"Generated by `python -m nvtrack.validation.calibration` (seed {seed}"
        + (", --quick" if quick else "")
        + "). Synthetic markets have weekly GARCH(1,1)-t log returns (t with 5 degrees of "
        f"freedom, alpha 0.08, beta 0.90), {WEEKLY_DRIFT:.1%} drift and {WEEKLY_VOL:.1%} "
        "volatility a week.",
        "",
        "## Forecast harness",
        "",
        f"{n_sims} markets of {f_assets} independent assets x {f_dates} weeks. Labels are "
        f"{f_horizon}-week forward returns taken every week (overlapping). Features are AR(1) "
        "noise with weekly persistence 0.9, plus the injected signal. A least-squares line is "
        "compared with the training mean, one-sided at 5%.",
        "",
        f"- **Walk-forward** (the test used): {INITIAL_WEEKS} weeks of training first, then a "
        f"refit every {REFIT_WEEKS} weeks on labels that have ended; {tested} test weeks. "
        "Clark-West test at the label horizon.",
        "- **CPCV**: 10 groups, 2 test groups, purged, 4-week embargo; the Clark-West term "
        "averaged over the 9 paths. Shown for contrast (see the pure-noise table below).",
        "- **Plain DM**: the walk-forward squared errors without the Clark-West adjustment.",
        "",
        "| Scenario | Walk-forward Clark-West | CPCV Clark-West | Walk-forward plain DM "
        "| Expected |",
        "|---|---|---|---|---|",
        f"| Pure noise | {_rate(forecasts.noise.walk_forward)} | {_rate(forecasts.noise.cpcv)} "
        f"| {_rate(forecasts.noise.walk_forward_dm)} | at most 5% (≤ {limit} allowed) |",
        f"| IC 0.10, labels shuffled across dates | {_rate(forecasts.shuffled.walk_forward)} "
        f"| {_rate(forecasts.shuffled.cpcv)} | {_rate(forecasts.shuffled.walk_forward_dm)} "
        "| at most 5% |",
    ]
    for ic, scenario in forecasts.signal.items():
        lines.append(
            f"| IC {ic:.2f} | {_rate(scenario.walk_forward)} | {_rate(scenario.cpcv)} "
            f"| {_rate(scenario.walk_forward_dm)} | power; a one-sided correlation test on the "
            f"~{n_eff:,.0f} independent test labels: "
            f"{power_of(ic, n_eff, two_sided=False):.0%} |"
        )
    lines += [
        "",
        "### Pure noise in more settings",
        "",
        "Clark-West false positives at 5% on pure noise, with the mean and spread (standard "
        f"deviation) of the test statistic across the {n_sims} markets. If the standard error "
        "is right the spread is close to 1. A mean a little below 0 makes the test cautious; "
        "Clark and West's own simulations show the same mild undersizing.",
        "",
        "| Assets | Weeks | Horizon | Feature persistence | Walk-forward false positives "
        "| Mean | Spread | CPCV false positives | Mean | Spread |",
        "|---|---|---|---|---|---|---|---|---|---|",
        _null_row(f_assets, f_dates, f_horizon, 0.9, forecasts.noise),
    ]
    for k, (n_assets, n_dates, horizon, persistence) in enumerate(null_settings):
        scenario = null_scenario(
            n_dates=n_dates,
            n_assets=n_assets,
            n_sims=n_sims,
            horizon=horizon,
            seed=seed + 500 + k,
            persistence=persistence,
        )
        lines.append(_null_row(n_assets, n_dates, horizon, persistence, scenario))
    lines += [
        "",
        "With CPCV predictions the statistic is centred further below 0 and spread too "
        "widely. Each group is test data for some models and training data for others, so "
        "errors on distant dates are linked through the models they share, and the standard "
        "error only allows for links up to h - 1 weeks apart. The two distortions roughly "
        "cancel at 5%, so the false-positive rate looks right there, but the p-values "
        "themselves are off. The formal tests therefore use walk-forward predictions.",
        "",
        "## Strategy harness",
        "",
        f"{strategy_sims} markets per row. 20 rules, each applied to every asset with its own "
        "signal per asset (AR(1) noise, weekly persistence 0.9); in the IC rows the first "
        "rule's signals have that correlation with next week's return. Costs 10 bp per unit "
        "traded; gamma 3. Each rule is compared with constant positions of the same average "
        "exposure in each asset, by its weekly utility gains (whose mean is the timing value). "
        "SPA on the gains: consistent p-value, 500 stationary-bootstrap draws, mean block 8 "
        "weeks. StepM at 5% on the same gains: the share of markets where it flags the "
        "informed rule, or on pure noise any rule. The selected rule is the one with the "
        "highest timing value; its DSR (N = 20) is shown on its gains and on its active "
        "returns (its return minus the constant positions'). PBO of the gains' Sharpe ratios "
        "with S = 16."
        + (
            ""
            if quick
            else " The 1-asset rows run 1200 weeks, about the length of NVDA's development "
            "data (1999-2021), to show what one stock's own history can confirm."
        ),
    ]
    for rule, description in (
        ("graded", "Graded rule: 0-100% in 25% steps, 50% at a zero signal"),
        ("binary", "Binary rule: long when the signal is positive, else flat"),
    ):
        for label, n_assets, n_periods in settings:
            common = {
                "n_periods": n_periods,
                "n_assets": n_assets,
                "n_strategies": 20,
                "rule": rule,
            }
            trials = {
                "Pure noise": calibrate_strategies(
                    n_sims=strategy_sims, seed=seed, ic=0.0, **common
                ),
                "Pure noise, gamma 0, no costs": calibrate_strategies(
                    n_sims=strategy_sims, seed=seed, ic=0.0, gamma=0.0, cost=0.0, **common
                ),
                **{
                    f"IC {ic:.2f} in one rule": calibrate_strategies(
                        n_sims=strategy_sims, seed=seed + 1000 * (k + 1), ic=ic, **common
                    )
                    for k, ic in enumerate((0.05, 0.10))
                },
            }
            lines += ["", f"### {description}; {label}, {n_periods} weeks", ""]
            lines += _strategy_rows(trials)
    lines += ["", f"Run time: {time.perf_counter() - started:.0f} s.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sims", type=int, default=400, help="forecast markets per scenario")
    parser.add_argument("--strategy-sims", type=int, default=200, help="strategy markets per row")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--quick", action="store_true", help="smaller markets, for a fast look")
    parser.add_argument("--out", help="write the report to this file (default: print it)")
    args = parser.parse_args(argv)
    text = report(
        n_sims=args.sims, strategy_sims=args.strategy_sims, seed=args.seed, quick=args.quick
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    else:  # as UTF-8 bytes: a redirected Windows console would otherwise use cp1252
        sys.stdout.buffer.write(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
