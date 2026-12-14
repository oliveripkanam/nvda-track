"""The repository is public and must never contain data or secrets."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA_SUFFIXES = (
    ".parquet",
    ".feather",
    ".duckdb",
    ".csv",
    ".tsv",
    ".zip",
    ".gz",
    ".xlsx",
    ".xls",
    ".db",
    ".sqlite",
    ".pkl",
    ".pickle",
)


def tracked_files() -> list[str]:
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in result.stdout.decode("utf-8").split("\0") if p]


def test_no_data_files_are_tracked():
    bad = [
        path
        for path in tracked_files()
        if path.startswith("data/") or path.lower().endswith(DATA_SUFFIXES)
    ]
    assert bad == []


def test_no_env_files_are_tracked():
    bad = [
        path
        for path in tracked_files()
        if Path(path).name == ".env"
        or (Path(path).name.startswith(".env.") and not path.endswith(".example"))
    ]
    assert bad == []
