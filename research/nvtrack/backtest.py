"""Weekly backtests of exposure rules on a panel of assets (PLAN.md §6.1, §7.4, §13).

Each rule's exposure, decided at the end of a week, is held from the next trade to the one
after. Every asset is scored on its own: the rule against a constant position in that asset
with the same average exposure (the timing-value benchmark of §13, charged no costs), with
mean-variance utility at risk aversion ``gamma``. A panel's weekly series average the assets
held that week, so a rule's average weekly utility gain estimates its timing value for one
asset like those in the panel.

All rules in a comparison are scored on the same asset-weeks: those where every rule has an
exposure and the asset has a complete return for the week.

``random_timing`` is the control of §6.3: long-or-flat rules that switch at random, as often
as a given rule and with its average exposure, show what that trading earns with no skill.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nvtrack.baselines import Rule, exposures
from nvtrack.schedule import Schedule, period_returns, weekly_schedule
from nvtrack.validation.metrics import mean_variance_utility, strategy_returns, turnover

PERIODS_PER_YEAR = 52


@dataclass(frozen=True)
class Panel:
    """Weekly inputs shared by every rule in a comparison."""

    schedule: Schedule
    asset: pd.DataFrame  # period returns, periods x assets (rows: schedule.starts)
    risk_free: pd.Series  # period T-bill returns


def weekly_panel(daily: pd.DataFrame, risk_free: pd.Series, lag: int = 1) -> Panel:
    """Weekly periods for the sessions in ``daily``; the risk-free rate must cover them."""
    schedule = weekly_schedule(daily.index, lag)
    cash = risk_free.reindex(daily.index)
    if cash.isna().any():
        raise ValueError("the risk-free rate is missing for some sessions")
    asset = period_returns(daily, schedule.starts, schedule.ends)
    bills = period_returns(cash.to_frame("rf"), schedule.starts, schedule.ends)["rf"]
    return Panel(schedule, asset, bills)


@dataclass(frozen=True)
class RuleResult:
    name: str
    exposure: pd.DataFrame  # periods x assets, NaN where not scored
    strategy: pd.DataFrame  # the rule's returns after costs
    benchmark: pd.DataFrame  # constant average exposure, no costs
    gain: pd.DataFrame  # per-period mean-variance utility gain over the benchmark
    turnover: pd.DataFrame  # exposure traded per period

    def panel_gain(self) -> pd.Series:
        """Average gain across the assets scored each week."""
        return self.gain.mean(axis=1, skipna=True).dropna()

    def panel_active(self) -> pd.Series:
        """Average active return (rule minus benchmark) across the assets scored each week."""
        return (self.strategy - self.benchmark).mean(axis=1, skipna=True).dropna()

    def timing_value(self) -> pd.Series:
        """Per asset: annualised certainty equivalent of the rule minus the benchmark's."""
        return PERIODS_PER_YEAR * self.gain.mean(axis=0, skipna=True)


def runs_of(keep: np.ndarray) -> list[np.ndarray]:
    """Positions within ``keep`` (increasing week numbers), split where the weeks skip a gap."""
    starts = np.concatenate([[0], np.flatnonzero(np.diff(keep) > 1) + 1, [keep.size]])
    return [np.arange(a, b) for a, b in zip(starts[:-1], starts[1:], strict=True)]


def score_asset(
    r: np.ndarray,
    rf: np.ndarray,
    w: np.ndarray,
    runs: list[np.ndarray],
    *,
    gamma: float,
    cost: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One asset's scored weeks, in order: the rule's returns after costs, the benchmark's,
    the utility gain and the exposure traded. ``runs`` split the weeks where they aren't
    consecutive in time; each run is entered afresh at its first exposure, free of cost, as
    the benchmark is. The benchmark holds the average exposure over all the weeks.

    ``w`` may also be two-dimensional (weeks x paths): each column is then scored as its own
    rule on the same weeks, and every output has that shape."""
    w = np.asarray(w, dtype="float64")
    if w.ndim == 2:
        r = np.broadcast_to(r[:, None], w.shape)
        rf = np.broadcast_to(rf[:, None], w.shape)

    def held(run: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if run.size == 1:  # entered and held for one week: nothing traded
            return w[run] * r[run] + (1.0 - w[run]) * rf[run], np.zeros(w[run].shape)
        net = strategy_returns(r[run], w[run], rf[run], cost=cost)
        return net, turnover(r[run], w[run], rf[run])

    pieces = [held(run) for run in runs]
    strategy = np.concatenate([p[0] for p in pieces])
    traded = np.concatenate([p[1] for p in pieces])
    average = w.mean(axis=0)
    benchmark = average * r + (1.0 - average) * rf
    gain = mean_variance_utility(strategy, gamma) - mean_variance_utility(benchmark, gamma)
    return strategy, benchmark, gain, traded


def evaluate(
    panel: Panel,
    weights: Mapping[str, pd.DataFrame],
    *,
    gamma: float = 3.0,
    cost: float = 0.001,
) -> dict[str, RuleResult]:
    """Score each rule's decided exposures (rows: ``panel.schedule.decisions``) on the
    asset-weeks every rule covers. ``cost`` is charged per unit of exposure traded."""
    asset = panel.asset
    rows = panel.schedule.starts
    aligned = {}
    for name, frame in weights.items():
        if not frame.index.equals(panel.schedule.decisions):
            raise ValueError(f"{name}: exposures must be indexed by the schedule's decisions")
        if not frame.columns.equals(asset.columns):
            raise ValueError(f"{name}: exposures must have the panel's assets as columns")
        values = frame.to_numpy(dtype="float64")
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name}: exposures must be between 0 and 1")
        aligned[name] = values
    scored = np.isfinite(asset.to_numpy())
    for values in aligned.values():
        scored &= np.isfinite(values)

    r_all = asset.to_numpy(dtype="float64")
    rf_all = panel.risk_free.to_numpy(dtype="float64")

    def table(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=rows, columns=asset.columns)

    results = {}
    for name, values in aligned.items():
        out = [np.full(r_all.shape, np.nan) for _ in range(4)]
        for j in range(r_all.shape[1]):
            keep = np.flatnonzero(scored[:, j])
            if keep.size < 2:
                continue
            scores = score_asset(
                r_all[keep, j],
                rf_all[keep],
                values[keep, j],
                runs_of(keep),
                gamma=gamma,
                cost=cost,
            )
            for target, result in zip(out, scores, strict=True):
                target[keep, j] = result
        results[name] = RuleResult(
            name=name,
            exposure=table(np.where(scored, values, np.nan)),
            strategy=table(out[0]),
            benchmark=table(out[1]),
            gain=table(out[2]),
            turnover=table(out[3]),
        )
    return results


def run_rules(
    rules: Mapping[str, Rule],
    daily: pd.DataFrame,
    risk_free: pd.Series,
    *,
    lag: int = 1,
    gamma: float = 3.0,
    cost: float = 0.001,
) -> tuple[Panel, dict[str, RuleResult]]:
    """Decide every rule's exposures on ``daily`` and score them together."""
    panel = weekly_panel(daily, risk_free, lag)
    decisions = panel.schedule.decisions
    weights = {name: exposures(rule, daily, risk_free, decisions) for name, rule in rules.items()}
    return panel, evaluate(panel, weights, gamma=gamma, cost=cost)


def utility(returns: pd.DataFrame, gamma: float) -> pd.DataFrame:
    """Each column's per-period mean-variance utility over its own non-missing periods (NaN
    elsewhere, and in columns with fewer than 2), so its mean is that column's certainty
    equivalent per period."""
    values = returns.to_numpy(dtype="float64")
    out = np.full(values.shape, np.nan)
    for j in range(values.shape[1]):
        rows = np.flatnonzero(np.isfinite(values[:, j]))
        if rows.size >= 2:
            out[rows, j] = mean_variance_utility(values[rows, j], gamma)
    return pd.DataFrame(out, index=returns.index, columns=returns.columns)


def markov_paths(
    reference: np.ndarray, runs: list[np.ndarray], n_paths: int, rng: np.random.Generator
) -> np.ndarray:
    """Random long-or-flat exposures (weeks x paths) matching ``reference`` (0s and 1s) in
    expectation: the same average exposure p, and the same share s of week-to-week steps
    within a run that switch. Each path is a two-state Markov chain that leaves "in" with
    probability s / 2p and "out" with probability s / 2(1 - p), so it is in with probability
    p and switches at rate s; it restarts at each run from that stationary distribution."""
    w = np.asarray(reference, dtype="float64")
    p = float(w.mean())
    steps = sum(run.size - 1 for run in runs)
    switches = sum(float(np.abs(np.diff(w[run])).sum()) for run in runs)
    rate = switches / steps if steps else 0.0
    if 0.0 < p < 1.0:
        leave_in, leave_out = min(1.0, rate / (2.0 * p)), min(1.0, rate / (2.0 * (1.0 - p)))
    else:  # always in or always out: nothing to randomise
        leave_in = leave_out = 0.0
    out = np.empty((w.size, n_paths))
    for run in runs:
        state = rng.random(n_paths) < p
        out[run[0]] = state
        for t in run[1:]:
            u = rng.random(n_paths)
            state = np.where(state, u >= leave_in, u < leave_out)
            out[t] = state
    return out


def random_timing(
    panel: Panel,
    reference: RuleResult,
    *,
    n_paths: int,
    seed: int,
    gamma: float = 3.0,
    cost: float = 0.001,
) -> np.ndarray:
    """Panel timing values (annualised, as ``52 * reference.panel_gain().mean()``) of
    ``n_paths`` random long-or-flat rules, each matching ``reference`` asset by asset on the
    weeks it was scored (``markov_paths``): what that much switching earns without skill.
    Score with the reference's ``gamma`` and ``cost``."""
    exposure = reference.exposure.to_numpy(dtype="float64")
    gain = reference.gain.to_numpy(dtype="float64")
    scored = np.isfinite(gain)
    if not np.isin(exposure[scored], (0.0, 1.0)).all():
        raise ValueError(f"{reference.name}: random timing needs a long-or-flat rule")
    r_all = panel.asset.to_numpy(dtype="float64")
    rf_all = panel.risk_free.to_numpy(dtype="float64")
    total = np.zeros((r_all.shape[0], n_paths))
    count = np.zeros(r_all.shape[0])
    for j in range(r_all.shape[1]):
        keep = np.flatnonzero(scored[:, j])
        if keep.size == 0:
            continue
        runs = runs_of(keep)
        paths = markov_paths(exposure[keep, j], runs, n_paths, np.random.default_rng([seed, j]))
        scores = score_asset(r_all[keep, j], rf_all[keep], paths, runs, gamma=gamma, cost=cost)
        total[keep] += scores[2]
        count[keep] += 1
    weeks = count > 0
    return PERIODS_PER_YEAR * (total[weeks] / count[weeks, None]).mean(axis=0)
