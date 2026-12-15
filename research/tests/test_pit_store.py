import numpy as np
import pandas as pd
import pytest

from nvtrack.pit import store


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def frame(rows) -> pd.DataFrame:
    """rows: (entity, field, period_end, value, available_at, source_ref)."""
    return store.normalize(
        pd.DataFrame(
            [
                {
                    "entity": entity,
                    "field": field,
                    "period_start": None,
                    "period_end": period_end,
                    "value": value,
                    "available_at": ts(available_at),
                    "source": "test",
                    "source_ref": ref,
                }
                for entity, field, period_end, value, available_at, ref in rows
            ]
        )
    )


REVISED = [
    ("X", "sales", "2026-01-31", 100.0, "2026-02-10 21:00", "first"),
    ("X", "sales", "2026-01-31", 90.0, "2026-03-10 21:00", "restated"),
    ("X", "sales", "2026-04-30", 120.0, "2026-05-10 21:00", "second"),
]


def random_frame(rng: np.random.Generator, n: int = 400) -> pd.DataFrame:
    start = pd.Timestamp("2020-01-01")
    return store.normalize(
        pd.DataFrame(
            {
                "entity": rng.choice(["A", "B", "C"], n),
                "field": rng.choice(["f1", "f2"], n),
                "period_start": pd.NaT,
                "period_end": start + pd.to_timedelta(rng.integers(0, 10, n) * 30, unit="D"),
                "value": rng.normal(size=n),
                "available_at": start.tz_localize("UTC")
                + pd.to_timedelta(rng.integers(0, 600, n), unit="D"),
                "source": "test",
                "source_ref": [f"r{i:04d}" for i in range(n)],
            }
        )
    )


def test_as_of_returns_the_revision_public_at_the_time():
    df = frame(REVISED)
    assert store.as_of(df, ts("2026-02-10 20:59:59")).empty
    assert store.as_of(df, ts("2026-02-10 21:00"))["value"].tolist() == [100.0]  # inclusive
    assert store.as_of(df, ts("2026-03-11"))["value"].tolist() == [90.0]
    later = store.as_of(df, ts("2026-06-01")).sort_values("period_end")
    assert later["value"].tolist() == [90.0, 120.0]


def test_latest_picks_the_most_recent_public_period():
    df = frame(REVISED)
    assert store.latest(df, ts("2026-03-11"))["value"].tolist() == [90.0]
    assert store.latest(df, ts("2026-06-01"))["value"].tolist() == [120.0]
    assert store.latest(df, ts("2026-01-01")).empty


@pytest.mark.parametrize("seed", range(5))
def test_as_of_matches_brute_force_and_never_sees_the_future(seed):
    rng = np.random.default_rng(seed)
    df = random_frame(rng)
    for days in rng.integers(0, 700, 10):
        t = ts("2020-01-01") + pd.Timedelta(days=int(days))
        snapshot = store.as_of(df, t)
        assert (snapshot["available_at"] <= t).all()
        expected: dict = {}
        for row in df.loc[df["available_at"] <= t].itertuples(index=False):
            key = (row.entity, row.field, row.period_end)
            rank = (row.available_at, row.source_ref, row.value)
            if key not in expected or rank > expected[key][0]:
                expected[key] = (rank, row.value)
        got = {(r.entity, r.field, r.period_end): r.value for r in snapshot.itertuples()}
        assert got == {key: value for key, (_, value) in expected.items()}


@pytest.mark.parametrize("seed", range(5))
def test_rows_published_later_cannot_change_an_earlier_answer(seed):
    df = random_frame(np.random.default_rng(seed))
    t = ts("2020-10-01")
    past_only = df.loc[df["available_at"] <= t]
    pd.testing.assert_frame_equal(store.as_of(df, t), store.as_of(past_only, t))


def test_query_time_must_be_timezone_aware():
    with pytest.raises(ValueError, match="timezone-aware"):
        store.as_of(frame(REVISED), pd.Timestamp("2026-06-01"))


def test_normalize_sets_canonical_dtypes():
    df = frame(REVISED)
    assert str(df["available_at"].dtype) == "datetime64[us, UTC]"
    assert str(df["period_end"].dtype) == "datetime64[us]"
    assert str(df["period_start"].dtype) == "datetime64[us]"
    assert df["value"].dtype == np.float64


def test_normalize_rejects_bad_frames():
    good = frame(REVISED[:1])
    with pytest.raises(ValueError, match="missing columns"):
        store.normalize(good.drop(columns="source"))
    with pytest.raises(ValueError, match="timezone-aware"):
        store.normalize(good.assign(available_at=pd.Timestamp("2026-01-01")))
    with pytest.raises(ValueError, match="available_at has missing"):
        store.normalize(good.assign(available_at=pd.Series([pd.NaT], dtype="datetime64[us, UTC]")))
    with pytest.raises(ValueError, match="finite"):
        store.normalize(good.assign(value=np.nan))
    with pytest.raises(ValueError, match="period_end has missing"):
        store.normalize(good.assign(period_end=pd.NaT))


def test_empty_frame_is_typed_and_queryable():
    empty = store.empty()
    assert list(empty.columns) == store.REQUIRED_COLUMNS
    assert str(empty["available_at"].dtype) == "datetime64[us, UTC]"
    assert store.as_of(empty, ts("2026-01-01")).empty


def test_save_and_load_round_trip(tmp_path):
    df = frame(REVISED)
    path = store.save(df, "demo", root=tmp_path)
    assert path == tmp_path / "pit" / "demo.parquet"
    pd.testing.assert_frame_equal(store.load("demo", root=tmp_path), df)


def test_upsert_is_idempotent_and_keeps_revisions(tmp_path):
    store.upsert(frame(REVISED[:2]), "demo", root=tmp_path)
    store.upsert(frame(REVISED[:2]), "demo", root=tmp_path)
    assert len(store.load("demo", root=tmp_path)) == 2
    store.upsert(frame(REVISED[1:]), "demo", root=tmp_path)
    assert len(store.load("demo", root=tmp_path)) == 3


def test_dataset_names_and_missing_files():
    with pytest.raises(ValueError, match="invalid dataset name"):
        store.dataset_path("../outside", root="x")
    with pytest.raises(FileNotFoundError):
        store.load("does_not_exist", root="nowhere")


# --- values a source changes after publishing -------------------------------------------------

SEEN = ts("2026-12-15 10:00")


def fred_row(value: float, available_at: str = "2026-11-25 22:00", ref: str = "fred:VIXCLS"):
    return ("FRED", "VIXCLS", "2026-11-24", value, available_at, ref)


def test_unchanged_redownload_adds_nothing(tmp_path):
    store.upsert(frame([fred_row(20.5)]), "fred", root=tmp_path, seen_at=SEEN)
    fresh = store.stamp_silent_revisions(
        store.load("fred", tmp_path), frame([fred_row(20.5)]), SEEN
    )
    assert fresh.empty
    assert len(store.upsert(frame([fred_row(20.5)]), "fred", root=tmp_path, seen_at=SEEN)) == 1


def test_silently_changed_value_is_dated_when_first_seen(tmp_path):
    store.upsert(frame([fred_row(20.5)]), "fred", root=tmp_path, seen_at=ts("2026-11-26"))
    stored = store.upsert(frame([fred_row(21.0)]), "fred", root=tmp_path, seen_at=SEEN)
    assert len(stored) == 2
    assert store.as_of(stored, ts("2026-12-01"))["value"].tolist() == [20.5]
    assert store.as_of(stored, SEEN)["value"].tolist() == [21.0]


def test_a_value_changed_back_is_recorded_again(tmp_path):
    store.upsert(frame([fred_row(20.5)]), "fred", root=tmp_path, seen_at=ts("2026-11-26"))
    store.upsert(frame([fred_row(21.0)]), "fred", root=tmp_path, seen_at=ts("2026-12-01"))
    stored = store.upsert(frame([fred_row(20.5)]), "fred", root=tmp_path, seen_at=SEEN)
    assert store.as_of(stored, ts("2026-12-02"))["value"].tolist() == [21.0]
    assert store.as_of(stored, SEEN)["value"].tolist() == [20.5]


def test_a_later_rule_time_is_kept_and_new_keys_keep_their_rule_time(tmp_path):
    store.upsert(frame([fred_row(20.5)]), "fred", root=tmp_path, seen_at=ts("2026-11-26"))
    later = fred_row(21.0, available_at="2026-12-20 22:00")  # rule time after the download
    other_day = ("FRED", "VIXCLS", "2026-11-25", 19.0, "2026-11-27 22:00", "fred:VIXCLS")
    fresh = store.stamp_silent_revisions(
        store.load("fred", tmp_path), frame([later, other_day]), SEEN
    )
    assert sorted(fresh["available_at"]) == [ts("2026-11-27 22:00"), ts("2026-12-20 22:00")]


def test_a_new_source_ref_is_a_new_report_not_a_revision(tmp_path):
    # e.g. a later SEC filing re-reporting a value: it carries its own publication time
    store.upsert(frame([fred_row(20.5, ref="filing-1")]), "x", root=tmp_path, seen_at=SEEN)
    refiled = fred_row(19.0, available_at="2026-12-10 21:00", ref="filing-2")
    fresh = store.stamp_silent_revisions(store.load("x", tmp_path), frame([refiled]), SEEN)
    assert fresh["available_at"].tolist() == [ts("2026-12-10 21:00")]


def test_conflicting_values_in_one_download_collapse_to_the_largest():
    fresh = store.stamp_silent_revisions(store.empty(), frame([fred_row(1.0), fred_row(2.0)]), SEEN)
    assert fresh["value"].tolist() == [2.0]
