from collections import Counter

import numpy as np
import pandas as pd
import pytest

from nvtrack.validation.cpcv import (
    CombinatorialPurgedCV,
    average_over_splits,
    walk_forward_splits,
)

WEEK = pd.Timedelta(weeks=1)


def panel(n_dates: int = 300, n_assets: int = 3, horizon: int = 13):
    dates = pd.date_range("2001-01-05", periods=n_dates, freq="W-FRI", tz="UTC")
    times = dates.repeat(n_assets)
    return times, times + horizon * WEEK


def test_counts_of_splits_and_paths():
    cv = CombinatorialPurgedCV()
    assert (cv.n_splits, cv.n_paths) == (45, 9)
    times, ends = panel()
    splits = cv.split(times, ends)
    assert len(splits) == 45
    tested = Counter(g for s in splits for g in s.test_groups)
    assert set(tested.values()) == {9}
    paths = cv.paths()
    assert len(paths) == 9
    # every path covers every group once, and every (group, split) pair is used exactly once
    assert all(sorted(g for g, _ in path) == list(range(10)) for path in paths)
    pairs = [pair for path in paths for pair in path]
    assert len(pairs) == len(set(pairs)) == 90
    assert all(g in splits[s].test_groups for g, s in pairs)


def test_groups_hold_whole_dates_in_time_order():
    times, _ = panel(n_dates=103, n_assets=4)
    groups = CombinatorialPurgedCV().group_positions(times)
    assert sorted(np.concatenate(groups).tolist()) == list(range(412))
    previous_last = None
    for rows in groups:
        dates = times[rows]
        assert (dates == dates.sort_values()).all()
        assert set(dates).isdisjoint(set(times[np.setdiff1d(np.arange(412), rows)]))
        if previous_last is not None:
            assert dates.min() > previous_last
        previous_last = dates.max()


def test_purge_and_embargo_keep_training_labels_away_from_every_test_block():
    cv = CombinatorialPurgedCV(embargo=pd.Timedelta(weeks=4))
    times, ends = panel()
    for split in cv.split(times, ends):
        assert np.intersect1d(split.train, split.test).size == 0
        train_start, train_end = times[split.train], ends[split.train]
        for rows in split.group_rows:
            start, end = times[rows].min(), ends[rows].max()
            overlaps = (train_start <= end) & (train_end >= start)
            assert not overlaps.any()
            embargoed = (train_start > end) & (train_start <= end + 4 * WEEK)
            assert not embargoed.any()
        # nothing else is dropped: every other row stays in training
        dropped = np.setdiff1d(np.arange(len(times)), np.union1d(split.train, split.test))
        for row in dropped:
            near = [
                times[row] <= ends[rows].max() + 4 * WEEK and ends[row] >= times[rows].min()
                for rows in split.group_rows
            ]
            assert any(near)


def test_without_overlap_or_embargo_training_is_everything_else():
    times = pd.date_range("2001-01-05", periods=100, freq="W-FRI", tz="UTC")
    cv = CombinatorialPurgedCV(n_groups=5, n_test_groups=1, embargo=pd.Timedelta(0))
    for split in cv.split(times, times):
        assert split.test.size == 20
        np.testing.assert_array_equal(
            np.sort(np.concatenate([split.train, split.test])), np.arange(100)
        )


def test_assemble_paths_uses_each_split_prediction_once():
    cv = CombinatorialPurgedCV()
    times, ends = panel(n_dates=120, n_assets=2)
    splits = cv.split(times, ends)
    predictions = [s.index * 1000.0 + s.test for s in splits]  # split number, then row
    paths = cv.assemble_paths(splits, predictions, len(times))
    assert paths.shape == (9, 240)
    assert not np.isnan(paths).any()
    groups = cv.group_positions(times)
    for p, path in enumerate(cv.paths()):
        np.testing.assert_array_equal(paths[p] % 1000, np.arange(240))  # each row's own value
        for g, s in path:
            np.testing.assert_array_equal(paths[p, groups[g]] // 1000, s)
    with pytest.raises(ValueError, match="one prediction array per split"):
        cv.assemble_paths(splits, predictions[:-1], len(times))


def test_average_over_splits_and_untested_rows():
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    times, ends = panel(n_dates=60, n_assets=1, horizon=1)
    splits = cv.split(times, ends)
    values = [np.column_stack([s.test, np.full(s.test.size, s.index)]) for s in splits]
    mean = average_over_splits(splits, values, 60)
    np.testing.assert_array_equal(mean[:, 0], np.arange(60))
    walk = walk_forward_splits(times, ends, initial_dates=20, refit_dates=10)
    with pytest.raises(ValueError, match="never tested"):
        average_over_splits(walk, (s.test for s in walk), 60)
    partial = average_over_splits(
        walk, (s.test.astype(float) for s in walk), 60, allow_untested=True
    )
    assert np.isnan(partial[:20]).all()
    np.testing.assert_array_equal(partial[20:], np.arange(20, 60))


def test_walk_forward_learns_only_from_labels_that_have_ended():
    times, ends = panel(n_dates=200, n_assets=2, horizon=13)
    splits = walk_forward_splits(times, ends, initial_dates=52, refit_dates=26)
    tested = np.concatenate([s.test for s in splits])
    assert np.array_equal(np.sort(tested), np.arange(104, 400))  # each later row once
    for split in splits:
        first = times[split.test].min()
        assert (ends[split.train] <= first).all()
        assert split.train.size == np.sum(ends <= first)  # and from all of them
    with pytest.raises(ValueError, match="raise initial_dates"):
        walk_forward_splits(times, ends, initial_dates=5, refit_dates=26)
    with pytest.raises(ValueError, match="no dates left"):
        walk_forward_splits(times, ends, initial_dates=200, refit_dates=26)


def test_rejects_bad_inputs():
    cv = CombinatorialPurgedCV()
    times, ends = panel(n_dates=50)
    with pytest.raises(ValueError, match="sorted"):
        cv.split(times[::-1], ends[::-1])
    with pytest.raises(ValueError, match="at or after"):
        cv.split(times, times - WEEK)
    with pytest.raises(ValueError, match="fewer distinct times"):
        cv.split(times[:27], ends[:27])
    with pytest.raises(ValueError, match="n_test_groups"):
        CombinatorialPurgedCV(n_groups=3, n_test_groups=3)
    with pytest.raises(ValueError, match="non-negative"):
        CombinatorialPurgedCV(embargo=pd.Timedelta(days=-1))
