"""Baseline report: the fixed rules of PLAN.md §6.3 on the research universes over the
development period, with the statistics of §7.4 and the stress tests of §7.5 (phase 3).

    python -m nvtrack.baseline_report --out docs/baselines.md

The report holds summary statistics only, never data. Every configuration it evaluates is
recorded in the trial registry unless an identical one is already there, so running it again
adds no trials.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nvtrack import baselines, universes
from nvtrack.backtest import (
    PERIODS_PER_YEAR,
    Panel,
    RuleResult,
    evaluate,
    random_timing,
    utility,
    weekly_panel,
)
from nvtrack.validation.bootstrap import optimal_block_size, stationary_bootstrap
from nvtrack.validation.dsr import deflated_sharpe_from_returns
from nvtrack.validation.metrics import cagr, certainty_equivalent, max_drawdown, sharpe_ratio
from nvtrack.validation.pbo import probability_of_backtest_overfitting
from nvtrack.validation.registry import TrialRegistry
from nvtrack.validation.spa import spa_test, superior_models

SEED = 20261215
REGISTRY = Path("docs/results/trials.jsonl")
FAMILY = "baseline"
STRESS_FAMILY = "baseline-stress"
SPLIT = "development"
PARTITIONS = 16  # PBO blocks (PLAN.md §7.4)
HOLD = "buy_and_hold"

DESCRIPTIONS = {
    "buy_and_hold": "100%",
    "sma_200": "100% when the close is above its 200-session average, else 0",
    "sma_10_months": "100% when the close is above the average of the 10 month-end closes "
    "before this month, else 0",
    "tsmom_12_1": "100% when the return from 12 months to 1 month ago beat T-bills over the "
    "same window, else 0",
    "trailing_stop_15": "starts at 100%; checked at each weekly decision, out once the close is "
    "15% below the highest daily close since entering, back in once it is 15% above the "
    "lowest daily close since leaving",
    "trailing_stop_25": "the same at 25%",
    "trailing_stop_35": "the same at 35%",
    "vol_target": "min(100%, typical volatility / volatility of the last 21 sessions), typical "
    "being the median of that 21-session volatility so far",
}


@dataclass(frozen=True)
class Setting:
    name: str
    lag: int = 1
    gamma: float = 3.0
    cost: float = 0.001  # per unit of exposure traded

    def params(self) -> dict[str, object]:
        return {
            "lag": self.lag,
            "gamma": self.gamma,
            "cost": self.cost,
            "warmup_sessions": baselines.WARMUP,
        }


BASE = Setting("base")
STRESS = (
    Setting("costs x2", cost=0.002),
    Setting("costs x5", cost=0.005),
    Setting("lag 2", lag=2),
    Setting("gamma 1", gamma=1.0),
    Setting("gamma 5", gamma=5.0),
)


@dataclass(frozen=True)
class Universe:
    code: str  # as recorded in the trial registry
    title: str
    daily: pd.DataFrame  # daily total returns, development period only
    risk_free: pd.Series  # daily T-bill returns covering those sessions
    focus: str | None = None  # an asset also reported on its own


def load_universes(root: str | Path | None = None) -> list[Universe]:
    """U1 and U3 over the development period. U2 needs Tiingo data, which isn't set up yet."""
    rf = universes.development(universes.risk_free(root))
    return [
        Universe(
            "U1",
            "Ken French 49 industry portfolios, value-weighted",
            universes.development(universes.u1_returns(root)),
            rf,
            focus="Chips",
        ),
        Universe("U3", "NVDA", universes.development(universes.u3_returns(root)), rf),
    ]


def run_setting(
    universe: Universe,
    setting: Setting = BASE,
    prepared: dict[int, tuple[Panel, dict[str, pd.DataFrame]]] | None = None,
) -> tuple[Panel, dict[str, RuleResult]]:
    """Every rule on ``universe`` under ``setting``. ``prepared`` keeps each lag's weeks and
    decided exposures, which don't depend on costs or gamma, for the next setting."""
    prepared = {} if prepared is None else prepared
    if setting.lag not in prepared:
        panel = weekly_panel(universe.daily, universe.risk_free, setting.lag)
        decisions = panel.schedule.decisions
        weights = {
            name: baselines.exposures(rule, universe.daily, universe.risk_free, decisions)
            for name, rule in baselines.RULES.items()
        }
        prepared[setting.lag] = (panel, weights)
    panel, weights = prepared[setting.lag]
    return panel, evaluate(panel, weights, gamma=setting.gamma, cost=setting.cost)


# --- Statistics -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


def annual_mean(series: pd.Series | np.ndarray, *, reps: int, seed: int) -> Interval:
    """52 times the mean of a weekly series, with a 95% stationary-bootstrap interval
    (Politis-White mean block length). A constant series gets a zero-width interval."""
    x = np.asarray(series, dtype="float64")
    value = PERIODS_PER_YEAR * float(x.mean())
    if x.size < 10 or np.ptp(x) == 0:
        return Interval(value, value, value)
    result = stationary_bootstrap(
        lambda rows: PERIODS_PER_YEAR * x[rows].mean(),
        x.size,
        block_size=optimal_block_size(x),
        reps=reps,
        seed=seed,
    )
    return Interval(result.estimate, result.low, result.high)


def _same_weeks(series: Mapping[str, pd.Series]) -> pd.DataFrame:
    frame = pd.DataFrame(dict(series))
    if frame.isna().to_numpy().any():
        raise RuntimeError("the rules were not scored on the same weeks")
    return frame


def weekly_gains(results: Mapping[str, RuleResult]) -> pd.DataFrame:
    """Each rule's weekly utility gain over its constant position, averaged over assets."""
    return _same_weeks({name: r.panel_gain() for name, r in results.items()})


def weekly_active(results: Mapping[str, RuleResult], names: Sequence[str]) -> pd.DataFrame:
    """Each rule's weekly return minus its constant position's, averaged over assets."""
    return _same_weeks({name: results[name].panel_active() for name in names})


def weekly_versus_hold(results: Mapping[str, RuleResult], gamma: float) -> pd.DataFrame:
    """Each rule's weekly utility minus buy-and-hold's in the same asset, averaged over
    assets: its mean is the panel's certainty-equivalent gain over buy-and-hold."""
    hold = utility(results[HOLD].strategy, gamma)
    return _same_weeks(
        {
            name: (utility(r.strategy, gamma) - hold).mean(axis=1).dropna()
            for name, r in results.items()
            if name != HOLD
        }
    )


def asset_stats(result: RuleResult, panel: Panel, gamma: float) -> pd.DataFrame:
    """Per asset, over its scored weeks: average exposure, exposure traded per year, CAGR,
    volatility, Sharpe ratio of excess returns, maximum drawdown, certainty equivalent and
    timing value (all annualised)."""
    rows = {}
    cash = panel.risk_free.to_numpy(dtype="float64")
    for column in result.strategy.columns:
        scored = result.gain[column].notna().to_numpy()
        if scored.sum() < 2:
            continue
        net = result.strategy[column].to_numpy(dtype="float64")[scored]
        rows[column] = {
            "weeks": int(scored.sum()),
            "exposure": float(result.exposure[column].to_numpy()[scored].mean()),
            "turnover": PERIODS_PER_YEAR * float(result.turnover[column].to_numpy()[scored].mean()),
            "cagr": cagr(net, PERIODS_PER_YEAR),
            "volatility": float(net.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR)),
            "sharpe": sharpe_ratio(net - cash[scored], PERIODS_PER_YEAR),
            "max_drawdown": max_drawdown(net),
            "cer": certainty_equivalent(net, gamma, PERIODS_PER_YEAR),
            "timing_value": PERIODS_PER_YEAR * float(result.gain[column].to_numpy()[scored].mean()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


@dataclass(frozen=True)
class Grid:
    volatility: float  # buy-and-hold's annualised volatility, median over the assets
    move: float  # the largest weekly move of any asset
    asset: str
    start: object  # date the week starts (a trade's close)
    end: object  # and ends


def grid_summary(panel: Panel, hold: RuleResult) -> Grid:
    """Buy-and-hold's weekly returns on one schedule's weeks: how volatile, and the most
    extreme week."""
    returns = hold.strategy  # buy-and-hold earns the asset's own weekly return
    volatility = float((returns.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR)).median())
    stacked = returns.stack().dropna()
    week, asset = stacked.abs().idxmax()
    end = panel.schedule.ends[panel.schedule.starts.get_loc(week)]
    return Grid(volatility, float(stacked[(week, asset)]), str(asset), week.date(), end.date())


def spa_block(frame: pd.DataFrame) -> int:
    """Mean block length for SPA: the longest Politis-White estimate among the series."""
    return math.ceil(max(optimal_block_size(frame[c].to_numpy()) for c in frame.columns))


@dataclass(frozen=True)
class Tests:
    spa: float  # H0: no timing rule has positive timing value
    superior: list[str]  # rules StepM finds better than their constant positions at 5%
    spa_hold: float  # H0: no timing rule beats buy-and-hold's certainty equivalent
    blocks: tuple[int, int]
    selected: str  # the timing rule with the highest timing value
    dsr_gains: float  # its deflated Sharpe ratio on its weekly gains (reported, not a criterion)
    dsr_active: float  # and on its weekly active returns
    pbo: float


def deflated(frame: pd.DataFrame, selected: str) -> float:
    """DSR of column ``selected``, with every column as a trial; NaN if it never varies. A
    column that never varies counts as Sharpe ratio 0 among the trials."""
    if np.ptp(frame[selected].to_numpy()) == 0:
        return float("nan")
    sharpes = np.nan_to_num([sharpe_ratio(frame[c].to_numpy()) for c in frame.columns], nan=0.0)
    return deflated_sharpe_from_returns(
        frame[selected].to_numpy(),
        n_trials=frame.shape[1],
        var_sharpe=float(np.var(sharpes, ddof=1)),
    )


def varying(frame: pd.DataFrame) -> pd.DataFrame:
    """The columns that aren't constant. A rule that never trades is identical to its
    benchmark: SPA can't studentise it, and it can't beat anything."""
    return frame.loc[:, (frame.max() - frame.min()) > 0]


def spa_pvalue(gains: pd.DataFrame, *, reps: int, seed: int) -> tuple[float, int]:
    """SPA's consistent p-value for H0: no column has a positive mean, and the block length
    used; (NaN, 0) when no column varies."""
    tested = varying(gains)
    if tested.shape[1] == 0:
        return float("nan"), 0
    block = spa_block(tested)
    result = spa_test(np.zeros(len(tested)), -tested, block_size=block, reps=reps, seed=seed)
    return result.consistent, block


def run_tests(results: Mapping[str, RuleResult], gamma: float, *, reps: int, seed: int) -> Tests:
    """SPA, StepM and PBO over the timing rules (every rule but buy-and-hold, whose utility
    gain is zero) on the weekly utility gains, whose mean is the timing value; and the
    deflated Sharpe ratio of the rule with the highest timing value, on its gains and on its
    active returns."""
    names = [name for name in results if name != HOLD]
    gain = weekly_gains(results)[names]
    spa, block = spa_pvalue(gain, reps=reps, seed=seed)
    tested = varying(gain)
    superior = (
        superior_models(
            np.zeros(len(tested)), -tested, size=0.05, block_size=block, reps=reps, seed=seed
        )
        if block
        else []
    )
    hold = weekly_versus_hold(results, gamma)[names]
    spa_hold, block_hold = spa_pvalue(hold, reps=reps, seed=seed + 1)
    selected = names[int(np.argmax(gain.mean().to_numpy()))]
    active = weekly_active(results, names)
    pbo = probability_of_backtest_overfitting(gain.to_numpy(), PARTITIONS).pbo
    return Tests(
        spa=spa,
        superior=[str(s) for s in superior],
        spa_hold=spa_hold,
        blocks=(block, block_hold),
        selected=selected,
        dsr_gains=deflated(gain, selected),
        dsr_active=deflated(active, selected),
        pbo=pbo,
    )


@dataclass(frozen=True)
class Control:
    mean: float  # average timing value of the random rules
    low: float  # their 5th percentile
    high: float  # their 95th percentile
    pvalue: float  # share at least as good as the rule, counting the rule itself


def random_control(
    panel: Panel, result: RuleResult, setting: Setting, *, n_paths: int, seed: int
) -> Control:
    draws = random_timing(
        panel, result, n_paths=n_paths, seed=seed, gamma=setting.gamma, cost=setting.cost
    )
    observed = PERIODS_PER_YEAR * float(result.panel_gain().mean())
    low, high = np.quantile(draws, [0.05, 0.95])
    pvalue = (1 + int((draws >= observed).sum())) / (1 + n_paths)
    return Control(float(draws.mean()), float(low), float(high), pvalue)


def record_trials(
    registry: TrialRegistry,
    universe: Universe,
    setting: Setting,
    family: str,
    timing_values: Mapping[str, float],
    weeks: int,
) -> int:
    """Record each rule under ``setting`` unless the registry already has it; returns how
    many were new."""
    added = 0
    for name, value in timing_values.items():
        params = {**baselines.PARAMS[name], **setting.params()}
        known = registry.find(
            family=family, name=name, params=params, universe=universe.code, split=SPLIT
        )
        if known is None:
            registry.record(
                family=family,
                name=name,
                params=params,
                universe=universe.code,
                split=SPLIT,
                metrics={"timing_value": float(value), "weeks": weeks},
                note=f"{universe.title}, to {universes.DEVELOPMENT_END.date()}",
            )
            added += 1
    return added


# --- Formatting -------------------------------------------------------------------------------


def pct(value: float, digits: int = 1, *, sign: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:+.{digits}%}" if sign else f"{value:.{digits}%}"


def num(value: float, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def with_interval(interval: Interval) -> str:
    if interval.low == interval.high:
        return pct(interval.estimate, 2, sign=True)
    parts = (pct(v, 2, sign=True) for v in (interval.estimate, interval.low, interval.high))
    estimate, low, high = parts
    return f"{estimate} [{low}, {high}]"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def summary_rows(stats: Mapping[str, pd.DataFrame]) -> list[list[str]]:
    """One row per rule: the asset's figures, or the median over assets for a panel."""
    rows = []
    for name, frame in stats.items():
        m = frame.median()
        rows.append(
            [
                name,
                pct(m["exposure"], 0),
                num(m["turnover"]),
                pct(m["cagr"]),
                pct(m["volatility"]),
                num(m["sharpe"]),
                pct(m["max_drawdown"]),
                pct(m["cer"]),
            ]
        )
    return rows


SUMMARY_HEADER = [
    "Rule",
    "Exposure",
    "Traded / year",
    "CAGR",
    "Volatility",
    "Sharpe",
    "Max drawdown",
    "CER",
]


# --- Report -----------------------------------------------------------------------------------


def universe_report(
    universe: Universe,
    *,
    registry: TrialRegistry,
    reps: int,
    n_paths: int,
    seed: int,
) -> list[str]:
    prepared: dict[int, tuple[Panel, dict[str, pd.DataFrame]]] = {}

    def run(setting: Setting) -> tuple[Panel, dict[str, RuleResult]]:
        return run_setting(universe, setting, prepared)

    panel, results = run(BASE)
    names = [name for name in results if name != HOLD]
    gain = weekly_gains(results)
    hold = weekly_versus_hold(results, BASE.gamma)
    n_weeks = len(gain)
    record_trials(registry, universe, BASE, FAMILY, dict(PERIODS_PER_YEAR * gain.mean()), n_weeks)

    stats = {name: asset_stats(result, panel, BASE.gamma) for name, result in results.items()}
    n_assets = len(stats[HOLD])
    panel_view = n_assets > 1
    tests = run_tests(results, BASE.gamma, reps=reps, seed=seed)
    timing = {
        name: annual_mean(gain[name], reps=reps, seed=seed + 10 + k) for k, name in enumerate(names)
    }
    versus = {
        name: annual_mean(hold[name], reps=reps, seed=seed + 20 + k) for k, name in enumerate(names)
    }
    controls = {
        name: random_control(panel, results[name], BASE, n_paths=n_paths, seed=seed + 30 + k)
        for k, name in enumerate(names)
        if name in baselines.LONG_OR_FLAT
    }

    position = panel.schedule.starts.get_indexer(gain.index)
    first, last = gain.index[0].date(), panel.schedule.ends[position[-1]].date()
    what = f"{n_assets} assets" if panel_view else "one asset"
    lines = [
        f"## {universe.code}: {universe.title}",
        "",
        f"{n_weeks} weeks scored, from {first} to {last}, {what}.",
        "",
    ]

    summary_title = "### Summary" + (" (median over the assets)" if panel_view else "")
    lines += [summary_title, ""]
    lines += table(SUMMARY_HEADER, summary_rows(stats))

    header = ["Rule", "Timing value [95% CI]"]
    if panel_view:
        header.append("Assets above 0")
    header += ["Random timing: mean [5%, 95%]", "p vs random", "CER minus buy-and-hold [95% CI]"]
    rows = []
    for name in names:
        row = [name, with_interval(timing[name])]
        if panel_view:
            values = stats[name]["timing_value"]
            row.append(f"{int((values > 0).sum())} of {len(values)}")
        if name in controls:
            c = controls[name]
            row += [
                f"{pct(c.mean, 2, sign=True)} [{pct(c.low, 2, sign=True)}, "
                f"{pct(c.high, 2, sign=True)}]",
                f"{c.pvalue:.3f}",
            ]
        else:
            row += ["n/a", "n/a"]
        row.append(with_interval(versus[name]))
        rows.append(row)
    lines += ["", "### Timing value", ""]
    lines += table(header, rows)

    superior = ", ".join(tests.superior) if tests.superior else "none"
    best = max(names, key=lambda n: timing[n].estimate)
    lines += [
        "",
        "### Tests",
        "",
        f"- **SPA, timing value** (H0: no timing rule beats its constant position): "
        f"p = {num(tests.spa, 3)} (mean block {tests.blocks[0]} weeks).",
        f"- **StepM** at 5%, rules better than their constant positions: {superior}.",
        f"- **SPA, against buy-and-hold** (H0: no timing rule has a higher certainty "
        f"equivalent): p = {num(tests.spa_hold, 3)} (mean block {tests.blocks[1]} weeks).",
        f"- **PBO** ({PARTITIONS} blocks, Sharpe ratios of the weekly gains, {len(names)} "
        f"rules): {tests.pbo:.2f}.",
        f"- **Best baseline by timing value:** {best} "
        f"({pct(timing[best].estimate, 2, sign=True)} a year).",
        f"- **Deflated Sharpe ratio** of {tests.selected}, {len(names)} trials (reported, "
        f"not a criterion): {num(tests.dsr_gains, 3)} on its weekly gains, "
        f"{num(tests.dsr_active, 3)} on its active returns.",
    ]
    idle = [name for name in names if name not in varying(gain[names]).columns]
    if idle:
        lines.append(f"- Never traded, so left out of SPA and StepM: {', '.join(idle)}.")

    stress_values = {BASE.name: PERIODS_PER_YEAR * gain[names].mean()}
    stress_spa = {BASE.name: tests.spa}
    grids = {BASE.lag: grid_summary(panel, results[HOLD])}
    for k, setting in enumerate(STRESS):
        stress_panel, stress_results = run(setting)
        stress_gain = weekly_gains(stress_results)
        values = PERIODS_PER_YEAR * stress_gain.mean()
        record_trials(registry, universe, setting, STRESS_FAMILY, dict(values), len(stress_gain))
        stress_values[setting.name] = values[names]
        stress_spa[setting.name] = spa_pvalue(stress_gain[names], reps=reps, seed=seed + 40 + k)[0]
        if setting.lag not in grids:
            grids[setting.lag] = grid_summary(stress_panel, stress_results[HOLD])
        del stress_panel, stress_results
    columns = [BASE.name, *(s.name for s in STRESS)]
    rows = [[name] + [pct(stress_values[c][name], 2, sign=True) for c in columns] for name in names]
    rows.append(["SPA p"] + [num(stress_spa[c], 3) for c in columns])
    lines += [
        "",
        "### Stress tests: timing value",
        "",
        "Base: trade at the next close, 10 bp, gamma 3. Each column changes one thing.",
        "",
    ]
    lines += table(["Rule", *columns], rows)
    one, two = grids[1], grids[2]
    lines += [
        "",
        f"Buy-and-hold's volatility{' (median over the assets)' if panel_view else ''} is "
        f"{pct(one.volatility)} a year measured on the lag-1 weeks and {pct(two.volatility)} on "
        "the lag-2 weeks, which start a session later. The largest weekly move is "
        f"{pct(one.move, 1, sign=True)} ({one.asset}, {one.start} to {one.end}) on the first "
        f"and {pct(two.move, 1, sign=True)} ({two.asset}, {two.start} to {two.end}) on the "
        "second. The variance term weighs extreme weeks heavily, so the lag-2 column reflects "
        "this different slicing of the weeks as well as the extra day.",
    ]

    decade = (gain.index.year // 10) * 10
    by_decade = PERIODS_PER_YEAR * gain[names].groupby(decade).mean()
    weeks_by_decade = gain.groupby(decade).size()
    header = ["Rule", *(f"{d}s" for d in by_decade.index)]
    rows = [[name] + [pct(v, 2, sign=True) for v in by_decade[name]] for name in names]
    rows.append(["weeks"] + [str(int(w)) for w in weeks_by_decade])
    lines += [
        "",
        "### Timing value by decade",
        "",
        "52 times the mean weekly gain within each decade (the full-period figure is their "
        "average weighted by weeks).",
        "",
    ]
    lines += table(header, rows)

    if universe.focus is not None and universe.focus in stats[HOLD].index:
        focus = universe.focus
        focus_stats = {name: frame.loc[[focus]] for name, frame in stats.items()}
        lines += ["", f"### {focus} on its own", ""]
        lines += table(SUMMARY_HEADER, summary_rows(focus_stats))
        rows = []
        for k, name in enumerate(names):
            series = results[name].gain[focus].dropna()
            interval = annual_mean(series, reps=reps, seed=seed + 50 + k)
            rows.append([name, with_interval(interval)])
        lines += [""]
        lines += table(["Rule", "Timing value [95% CI]"], rows)

    if panel_view:
        per_asset = pd.DataFrame({name: stats[name]["timing_value"] for name in names})
        weeks = stats[HOLD]["weeks"]
        rows = [
            [asset, str(int(weeks[asset]))] + [pct(v, 2, sign=True) for v in per_asset.loc[asset]]
            for asset in per_asset.index
        ]
        lines += ["", "### Timing value by asset", ""]
        lines += table(["Asset", "Weeks", *names], rows)
    return lines + [""]


def report(
    universe_list: Sequence[Universe],
    *,
    registry: TrialRegistry,
    reps: int = 2000,
    n_paths: int = 500,
    seed: int = SEED,
) -> str:
    """The Markdown report; records the trials in ``registry`` as it goes."""
    lines = [
        "# Baselines on the development period",
        "",
        f"Generated by `python -m nvtrack.baseline_report` (seed {seed}). Phase 3 of PLAN.md: "
        "the fixed rules of §6.3 on the research universes, frozen before the "
        "pre-registration. Summary statistics only; no data.",
        "",
        f"Nothing after {universes.DEVELOPMENT_END.date()}, the end of the development period "
        "(§7.3), is read. U2, the point-in-time semiconductor universe, needs a free Tiingo "
        "account and will be added once it exists.",
        "",
        "## How the rules are scored",
        "",
        "- **Timing.** Each rule decides after the last session of the week, from data up to "
        "that close, and trades at the next session's close. Holding periods run from one "
        "trade to the next.",
        "- **Costs.** 10 bp per unit of exposure traded: going from 100% to 0% costs 0.1% of "
        "the position.",
        "- **Timing value** (the objective, §13). The rule's certainty-equivalent return "
        "(mean minus gamma/2 times the variance of its weekly returns, gamma = 3, annualised) "
        "minus that of a constant position in the same asset over the same weeks at the "
        "rule's average exposure, which pays no costs. For a panel, each week's utility gains "
        "are averaged over the assets scored that week and the timing value is 52 times "
        "their mean.",
        "- **Scored weeks.** All rules are scored on the same asset-weeks: after 252 sessions "
        "of unbroken data (a gap in an asset's data starts the count again), in weeks with a "
        "complete return.",
        f"- **Intervals.** 95% stationary block bootstrap over weeks ({reps} resamples, "
        "Politis-White mean block length), so a panel's assets are resampled together.",
        f"- **Random timing.** For each long-or-flat rule, {n_paths} random rules that switch "
        "in and out with the rule's average exposure and switching rate, asset by asset (a "
        "two-state Markov chain), scored the same way. They show what that much switching "
        "earns without skill; p is the share of them at least as good as the rule.",
        f"- **Tests.** SPA (Hansen's consistent p-value, {reps} resamples, block length the "
        "longest Politis-White estimate among the rules), StepM and PBO use the weekly "
        "utility gains, whose mean is the timing value, of the "
        f"{len(baselines.RULES) - 1} timing rules (buy-and-hold's gains are zero). The "
        "deflated Sharpe ratio of the rule with the highest timing value is shown on its "
        "gains and on its active returns (its return minus its constant position's); it "
        "isn't a pass/fail criterion (PLAN.md §13).",
        "- **Summary columns.** Exposure is the average; traded / year is the exposure "
        "bought plus sold in a year (2.00 = going all out and back in once); Sharpe uses "
        "returns over T-bills; CER is the certainty equivalent at gamma 3. For a panel each "
        "figure is the median over the assets.",
        "",
    ]
    lines += table(["Rule", "Exposure decided each week"], list(DESCRIPTIONS.items()))
    lines += [""]
    for k, universe in enumerate(universe_list):
        lines += universe_report(
            universe, registry=registry, reps=reps, n_paths=n_paths, seed=seed + 1000 * k
        )
    total = registry.verify()
    lines += ["## Trial registry", ""]
    lines += [
        f"`{registry.path.as_posix()}` holds {total} trials (hash chain verified). By family "
        "and universe:",
        "",
    ]
    counts = []
    for universe in universe_list:
        for family in (FAMILY, STRESS_FAMILY):
            n = registry.count(family=family, universe=universe.code)
            counts.append([universe.code, family, str(n)])
    lines += table(["Universe", "Family", "Trials"], counts)
    lines += [
        "",
        "Stress runs re-score the same rules under other assumptions; they aren't "
        "candidates to choose from, so they are kept out of the trial counts that the "
        "deflated Sharpe ratio uses.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", help="write the report to this file (default: print it)")
    parser.add_argument("--registry", default=str(REGISTRY), help="trial registry file")
    parser.add_argument("--reps", type=int, default=2000, help="bootstrap and SPA resamples")
    parser.add_argument("--paths", type=int, default=500, help="random-timing rules per rule")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    text = report(
        load_universes(),
        registry=TrialRegistry(args.registry),
        reps=args.reps,
        n_paths=args.paths,
        seed=args.seed,
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    else:
        sys.stdout.buffer.write(text.encode("utf-8"))
    print(f"done in {time.perf_counter() - started:.0f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
