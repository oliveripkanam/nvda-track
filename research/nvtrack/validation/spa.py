"""Tests for whether any of several strategies beats a benchmark, allowing for having tried
many: Hansen's (2005) Superior Predictive Ability test and Romano and Wolf's (2005) StepM,
via the ``arch`` package.

Both work on per-period *losses* (lower is better). For strategies, pass the negative of a
per-period performance measure, e.g. minus the return, or minus a per-period utility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch.bootstrap import SPA, StepM
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class SPAResult:
    lower: float
    consistent: float  # Hansen's recommended p-value
    upper: float


def _frames(benchmark: ArrayLike, models: ArrayLike) -> tuple[pd.Series, pd.DataFrame]:
    bench = pd.Series(np.asarray(benchmark, dtype="float64"))
    frame = models if isinstance(models, pd.DataFrame) else pd.DataFrame(np.asarray(models))
    frame = frame.astype("float64").reset_index(drop=True)
    if frame.ndim != 2 or len(frame) != len(bench):
        raise ValueError("models must be a T x M matrix with the benchmark's length")
    if not (np.isfinite(bench).all() and np.isfinite(frame.to_numpy()).all()):
        raise ValueError("losses must be finite")
    return bench, frame


def spa_test(
    benchmark_losses: ArrayLike,
    model_losses: ArrayLike,
    *,
    block_size: int,
    reps: int = 1000,
    seed: int = 0,
) -> SPAResult:
    """p-values for H0: no model has lower expected loss than the benchmark."""
    bench, frame = _frames(benchmark_losses, model_losses)
    test = SPA(bench, frame, block_size=block_size, reps=reps, seed=seed)
    test.compute()
    p = test.pvalues
    return SPAResult(float(p["lower"]), float(p["consistent"]), float(p["upper"]))


def superior_models(
    benchmark_losses: ArrayLike,
    model_losses: ArrayLike,
    *,
    size: float = 0.05,
    block_size: int,
    reps: int = 1000,
    seed: int = 0,
) -> list:
    """Columns of ``model_losses`` that StepM finds better than the benchmark, controlling
    the familywise error rate at ``size``."""
    bench, frame = _frames(benchmark_losses, model_losses)
    test = StepM(bench, frame, size=size, block_size=block_size, reps=reps, seed=seed)
    test.compute()
    return list(test.superior_models)
