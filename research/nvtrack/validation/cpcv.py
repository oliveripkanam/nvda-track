"""Combinatorial purged cross-validation with embargo (López de Prado, 2018, ch. 7 and 12).

Observations are split, in time order, into G contiguous groups of whole dates (rows that
share a decision time, e.g. several stocks on one date, always fall in the same group). Each
split tests on k groups, giving C(G, k) splits and C(G-1, k-1) complete backtest paths
(G = 10, k = 2: 45 splits, 9 paths). Every observation i has a decision time t_i and a label
that ends at e_i.

For each test group, with span from its first decision time to its last label end:

* **Purging** drops training observations whose label interval [t_j, e_j] overlaps that span,
  so no training label shares returns with a test label.
* **Embargo** also drops training observations whose decision time falls within ``embargo``
  after the span ends, because their features can carry information from the test period.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

DEFAULT_EMBARGO = pd.Timedelta(weeks=4)  # PLAN.md §7.3


@dataclass(frozen=True)
class CVSplit:
    index: int
    test_groups: tuple[int, ...]
    group_rows: tuple[np.ndarray, ...]  # positions of each test group, in test_groups order
    train: np.ndarray  # positions of training observations, ascending
    test: np.ndarray  # positions of test observations, ascending (the groups concatenated)


def _nanoseconds(values: ArrayLike) -> np.ndarray:
    return pd.DatetimeIndex(pd.to_datetime(values)).as_unit("ns").asi8


class CombinatorialPurgedCV:
    def __init__(
        self,
        n_groups: int = 10,
        n_test_groups: int = 2,
        embargo: pd.Timedelta = DEFAULT_EMBARGO,
    ) -> None:
        if not 1 <= n_test_groups < n_groups:
            raise ValueError("need 1 <= n_test_groups < n_groups")
        embargo = pd.Timedelta(embargo)
        if embargo < pd.Timedelta(0):
            raise ValueError("embargo must be non-negative")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo = embargo
        self._combos = list(combinations(range(n_groups), n_test_groups))

    @property
    def n_splits(self) -> int:
        return comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        return comb(self.n_groups - 1, self.n_test_groups - 1)

    def group_positions(self, times: ArrayLike) -> list[np.ndarray]:
        """Positions in each group. Dates are dealt out in order, as evenly as possible."""
        t = _nanoseconds(times)
        if (np.diff(t) < 0).any():
            raise ValueError("times must be sorted")
        dates, codes = np.unique(t, return_inverse=True)
        if dates.size < self.n_groups:
            raise ValueError("fewer distinct times than groups")
        group_of_date = np.repeat(
            np.arange(self.n_groups),
            [part.size for part in np.array_split(np.arange(dates.size), self.n_groups)],
        )
        group_of_row = group_of_date[codes]
        return [np.flatnonzero(group_of_row == g) for g in range(self.n_groups)]

    def split(self, times: ArrayLike, label_end: ArrayLike) -> list[CVSplit]:
        """All splits. ``times`` must be sorted; ``label_end[i] >= times[i]``."""
        t = _nanoseconds(times)
        e = _nanoseconds(label_end)
        if t.shape != e.shape:
            raise ValueError("times and label_end must have the same length")
        if (e < t).any():
            raise ValueError("every label must end at or after its decision time")
        groups = self.group_positions(times)
        embargo = self.embargo.value
        splits = []
        for index, combo in enumerate(self._combos):
            train = np.ones(t.size, dtype=bool)
            for g in combo:
                members = groups[g]
                train[members] = False
                start, end = t[members].min(), e[members].max()
                train &= ~((t <= end) & (e >= start))  # purge overlapping labels
                train &= ~((t > end) & (t <= end + embargo))  # embargo after the span
            rows = tuple(groups[g] for g in combo)
            splits.append(CVSplit(index, combo, rows, np.flatnonzero(train), np.concatenate(rows)))
        return splits

    def paths(self) -> list[list[tuple[int, int]]]:
        """Backtest paths: path p lists (group, split index) for every group, using each
        group's p-th test split, so every test prediction is used exactly once."""
        per_group = [
            [s for s, combo in enumerate(self._combos) if g in combo] for g in range(self.n_groups)
        ]
        return [[(g, per_group[g][p]) for g in range(self.n_groups)] for p in range(self.n_paths)]

    def assemble_paths(
        self, splits: Sequence[CVSplit], predictions: Sequence[ArrayLike], n_obs: int
    ) -> np.ndarray:
        """Stack per-split test predictions (each aligned with ``split.test``; extra trailing
        dimensions allowed) into an (n_paths, n_obs, ...) array of complete backtest paths."""
        if len(splits) != self.n_splits or len(predictions) != self.n_splits:
            raise ValueError("need one prediction array per split")
        if any(split.index != s for s, split in enumerate(splits)):
            raise ValueError("splits must be in index order")
        arrays = [np.asarray(p, dtype="float64") for p in predictions]
        for split, array in zip(splits, arrays, strict=True):
            if array.shape[0] != split.test.size:
                raise ValueError(f"split {split.index}: predictions don't match its test rows")
        out = np.full((self.n_paths, n_obs, *arrays[0].shape[1:]), np.nan)
        for p, path in enumerate(self.paths()):
            for g, s in path:
                offset = 0
                for group, rows in zip(splits[s].test_groups, splits[s].group_rows, strict=True):
                    if group == g:
                        out[p, rows] = arrays[s][offset : offset + rows.size]
                    offset += rows.size
        return out


def walk_forward_splits(
    times: ArrayLike,
    label_end: ArrayLike,
    *,
    initial_dates: int,
    refit_dates: int,
) -> list[CVSplit]:
    """Expanding-window splits: the first ``initial_dates`` distinct dates only train, then
    the model is refitted every ``refit_dates`` dates. Each fit uses only observations whose
    labels were known by the first decision time of its test block (``label_end`` must be
    when a label becomes known, e.g. the availability time of its last price), so nothing it
    learns from overlaps the period it predicts. Rows in the initial window are never tested.

    Models only ever learn from the past here, which is the setting in which the
    Diebold-Mariano and Clark-West tests have their stated sizes. In CPCV each group is
    training data for the others' models as well as test data for its own. Comparing a model
    that learned nothing with the training mean then gives a test statistic spread 1.3 to 1.5
    times wider than its autocorrelation-consistent standard error allows for, and centred
    below zero (docs/calibration.md), so its p-values can't be trusted."""
    t = _nanoseconds(times)
    e = _nanoseconds(label_end)
    if t.shape != e.shape:
        raise ValueError("times and label_end must have the same length")
    if (np.diff(t) < 0).any():
        raise ValueError("times must be sorted")
    if (e < t).any():
        raise ValueError("every label must end at or after its decision time")
    if initial_dates < 1 or refit_dates < 1:
        raise ValueError("initial_dates and refit_dates must be >= 1")
    dates, codes = np.unique(t, return_inverse=True)
    if dates.size <= initial_dates:
        raise ValueError("no dates left to test after the initial window")
    splits = []
    for index, first in enumerate(range(initial_dates, dates.size, refit_dates)):
        test = np.flatnonzero((codes >= first) & (codes < first + refit_dates))
        train = np.flatnonzero((e <= dates[first]) & (t < dates[first]))
        if train.size == 0:
            raise ValueError("no labels end before the first test date; raise initial_dates")
        splits.append(CVSplit(index, (index,), (test,), train, test))
    return splits


def average_over_splits(
    splits: Sequence[CVSplit],
    values: Iterable[ArrayLike],
    n_obs: int,
    *,
    allow_untested: bool = False,
) -> np.ndarray:
    """Per-observation mean of per-split test values (e.g. losses) over the splits that
    tested it. In CPCV every row is tested once per backtest path, by a different split each
    time, so this equals the mean over paths. ``values`` may be a generator, one array per
    split aligned with ``split.test``; extra trailing dimensions are allowed. Rows no split
    tested are an error unless ``allow_untested``, when they are NaN."""
    total: np.ndarray | None = None
    count = np.zeros(n_obs)
    for split, value in zip(splits, values, strict=True):
        array = np.asarray(value, dtype="float64")
        if array.shape[0] != split.test.size:
            raise ValueError(f"split {split.index}: values don't match its test rows")
        if total is None:
            total = np.zeros((n_obs, *array.shape[1:]))
        total[split.test] += array
        count[split.test] += 1
    if total is None:
        raise ValueError("no splits")
    if (count == 0).any() and not allow_untested:
        raise ValueError("some observations were never tested")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count.reshape(-1, *([1] * (total.ndim - 1)))
    mean[count == 0] = np.nan
    return mean
