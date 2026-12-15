"""The modelling table of docs/PREREGISTRATION.md §3-4: one row per asset per weekly decision
once 252 unbroken sessions of the asset precede it, with its features, the variance model's
inputs and its labels.

Rows are sorted by decision, then by the asset's place in the universe. A row is kept even
when its label is missing (the last 12 decisions, or a gap in the next 13 weeks): it can't
train a model, but it still gets a forecast and a position, scored on its weekly return. For
purging, such a row's label is taken to end at the last session of the data.

Build each universe on data already cut at the end of the period studied, so that no label
reaches past it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nvtrack import features
from nvtrack.labels import make_labels
from nvtrack.schedule import Schedule, weekly_schedule

LABELS = ("y_ret", "y_up", "y_rv", "y_dd")
RISK_SESSIONS = 63  # y_sr scales y_ret by sqrt(63 sigma2_63)


@dataclass(frozen=True)
class Universe:
    code: str  # as recorded in the trial registry
    title: str
    daily: pd.DataFrame  # daily total returns, sessions x assets
    risk_free: pd.Series  # daily T-bill returns covering those sessions
    market: pd.Series  # the market context's daily total returns


@dataclass(frozen=True)
class Dataset:
    universe: Universe
    schedule: Schedule
    rows: pd.DataFrame

    @property
    def times(self) -> np.ndarray:
        return self.rows["decision"].to_numpy()

    @property
    def label_end(self) -> np.ndarray:
        return self.rows["label_end"].to_numpy()

    @property
    def asset_codes(self) -> np.ndarray:
        """Each row's asset as its column position in the universe."""
        return self.rows["code"].to_numpy()

    @property
    def decision_codes(self) -> np.ndarray:
        """Each row's decision as its position in the schedule."""
        return self.schedule.decisions.get_indexer(pd.DatetimeIndex(self.rows["decision"]))

    def matrix(self, columns: tuple[str, ...] | list[str]) -> np.ndarray:
        return self.rows[list(columns)].to_numpy(dtype="float64")


def build(universe: Universe, fred: pd.DataFrame, *, lag: int = 1) -> Dataset:
    """Features, helpers and labels for every asset of ``universe`` at its weekly decisions.
    ``fred`` is the point-in-time FRED dataset (for the M features)."""
    daily = universe.daily
    if universe.risk_free.reindex(daily.index).isna().any():
        raise ValueError(f"{universe.code}: the risk-free rate is missing for some sessions")
    schedule = weekly_schedule(daily.index, lag)
    labels = make_labels(daily, universe.risk_free, schedule)
    macro = features.macro_frame(fred, daily.index)
    pieces = []
    for code, asset in enumerate(daily.columns):
        frame = features.asset_frame(daily[asset], universe.market)
        rows = features.decision_rows(frame, schedule.decisions, macro)
        if rows.empty:
            continue
        rows = rows.reset_index(names="decision")
        rows.insert(1, "asset", str(asset))
        rows.insert(2, "code", code)
        dates = pd.DatetimeIndex(rows["decision"])
        for name in LABELS:
            rows[name] = getattr(labels, name)[asset].reindex(dates).to_numpy()
        rows["label_end"] = labels.label_end.reindex(dates).to_numpy()
        pieces.append(rows)
    if not pieces:
        raise ValueError(f"{universe.code}: no asset has enough history for a row")
    table = pd.concat(pieces, ignore_index=True)
    table = table.sort_values(["decision", "code"], kind="mergesort", ignore_index=True)
    risk = np.sqrt(RISK_SESSIONS * table["sigma2_63"].to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        y_sr = table["y_ret"].to_numpy() / risk
    table["y_sr"] = np.where(np.isfinite(y_sr), y_sr, np.nan)
    table["label_end"] = table["label_end"].fillna(daily.index[-1])
    return Dataset(universe, schedule, table)
