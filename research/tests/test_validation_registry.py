import json

import numpy as np
import pandas as pd
import pytest

from nvtrack.validation.registry import GENESIS, RegistryError, TrialRegistry

NOW = pd.Timestamp("2026-12-15 12:00", tz="UTC")


def record(registry: TrialRegistry, name: str, family: str = "baseline", **metrics):
    return registry.record(
        family=family,
        name=name,
        params={"window": 200},
        universe="U1",
        split="cpcv-dev",
        metrics=metrics,
        now=NOW,
    )


def test_entries_form_a_hash_chain(tmp_path):
    registry = TrialRegistry(tmp_path / "trials.jsonl")
    first = record(registry, "trend-200", sharpe=0.4)
    second = record(registry, "momentum-12-1", sharpe=np.float64(0.3), trades=np.int64(12))
    assert first["id"] == 1 and first["prev_hash"] == GENESIS
    assert second["id"] == 2 and second["prev_hash"] == first["hash"]
    assert second["metrics"] == {"sharpe": 0.3, "trades": 12}  # stored as plain numbers
    assert registry.verify() == 2
    assert registry.entries() == [first, second]
    assert (tmp_path / "trials.jsonl").read_bytes().count(b"\r") == 0


def test_editing_or_deleting_a_past_trial_is_detected(tmp_path):
    path = tmp_path / "trials.jsonl"
    registry = TrialRegistry(path)
    for k in range(3):
        record(registry, f"rule-{k}", sharpe=0.1 * k)
    lines = path.read_text(encoding="utf-8").splitlines()

    edited = json.loads(lines[1])
    edited["metrics"]["sharpe"] = 0.9
    path.write_bytes(("\n".join([lines[0], json.dumps(edited), lines[2]]) + "\n").encode())
    with pytest.raises(RegistryError, match="modified"):
        registry.verify()
    with pytest.raises(RegistryError):
        record(registry, "rule-3")  # nothing more is recorded on a broken chain

    path.write_bytes(("\n".join([lines[0], lines[2]]) + "\n").encode())
    with pytest.raises(RegistryError, match="id"):
        registry.verify()

    path.write_bytes(("\n".join(lines[1:]) + "\n").encode())
    with pytest.raises(RegistryError):
        registry.verify()

    path.write_bytes(b"not json\n")
    with pytest.raises(RegistryError, match="malformed"):
        registry.verify()


def test_counts_and_bad_records(tmp_path):
    registry = TrialRegistry(tmp_path / "nested" / "trials.jsonl")
    assert registry.count() == 0
    record(registry, "a")
    record(registry, "b", family="m1")
    record(registry, "c", family="m1")
    assert registry.count() == 3
    assert registry.count(family="m1") == 2
    assert registry.count(universe="U2") == 0
    with pytest.raises(ValueError):
        record(registry, "bad", sharpe=float("nan"))
    with pytest.raises(ValueError, match="timezone"):
        registry.record(
            family="x",
            name="y",
            params={},
            universe="U1",
            split="s",
            now=pd.Timestamp("2026-01-01"),
        )
    assert registry.verify() == 3  # failed records left nothing behind


def test_find_matches_a_trial_by_its_settings(tmp_path):
    registry = TrialRegistry(tmp_path / "trials.jsonl")
    stored = registry.record(
        family="baseline",
        name="trailing_stop_15",
        params={"stop": 0.15, "lag": 1, "gamma": 3.0},
        universe="U1",
        split="development",
        now=NOW,
    )
    query = {
        "family": "baseline",
        "name": "trailing_stop_15",
        "universe": "U1",
        "split": "development",
    }
    # numpy numbers and key order don't matter: parameters compare as stored JSON
    found = registry.find(params={"gamma": np.float64(3.0), "lag": 1, "stop": 0.15}, **query)
    assert found == stored
    assert registry.find(params={"stop": 0.25, "lag": 1, "gamma": 3.0}, **query) is None
    other = {**query, "universe": "U3"}
    assert registry.find(params={"stop": 0.15, "lag": 1, "gamma": 3.0}, **other) is None
