"""Probability of backtest overfitting via combinatorially symmetric cross-validation
(Bailey, Borwein, López de Prado and Zhu, 2017).

The T x N matrix holds the per-period returns of N strategy configurations. Its rows are cut
into S contiguous blocks (sizes differ by at most one row when S does not divide T). Every
choice of S/2 blocks is an in-sample set and the rest the out-of-sample set. For each choice,
the configuration that did best in-sample is ranked out-of-sample; PBO is the share of
choices where it lands at or below the median.

Each set's mean and variance are combined from per-block means and sums of squared
deviations, which is exact and keeps an all-zero stretch (a strategy out of the market)
exactly zero, so its Sharpe ratio is 0 rather than rounding noise. Out-of-sample values
within a relative 1e-12 of the selection's count as ties, so identical configurations share
a rank whatever order the platform's linear algebra adds things up in.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

TIE_TOLERANCE = 1e-12  # relative: closer than this to the selection counts as a tie


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    probability_of_loss: float  # share of choices where the selection's OOS metric is < 0
    logits: np.ndarray  # one per choice of blocks; <= 0 means at or below the OOS median
    in_sample_best: np.ndarray  # in-sample metric of the selected configuration
    out_of_sample_best: np.ndarray  # its out-of-sample metric
    n_combinations: int


def _set_metric(
    mask: np.ndarray,
    counts: np.ndarray,
    sums: np.ndarray,
    square_sums: np.ndarray,
    deviations: np.ndarray,
    metric: str,
) -> np.ndarray:
    n = (mask @ counts)[:, None]
    total = mask @ sums
    mean = total / n
    if metric == "mean":
        return mean
    between = np.clip(mask @ square_sums - total**2 / n, 0.0, None)
    sd = np.sqrt((mask @ deviations + between) / (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = mean / sd
    flat = sd <= 1e-9 * np.abs(mean)  # no variation: Sharpe is 0, or infinite if mean != 0
    return np.where(flat, np.where(mean > 0, np.inf, np.where(mean < 0, -np.inf, 0.0)), ratio)


def probability_of_backtest_overfitting(
    performance: ArrayLike,
    n_partitions: int = 16,
    metric: Literal["sharpe", "mean"] = "sharpe",
    *,
    chunk_size: int = 2048,
) -> PBOResult:
    """PBO for a T x N matrix of per-period returns (rows in time order)."""
    m = np.asarray(performance, dtype="float64")
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("performance must be a T x N matrix with N >= 2 configurations")
    if not np.isfinite(m).all():
        raise ValueError("performance must be finite")
    if n_partitions < 2 or n_partitions % 2:
        raise ValueError("n_partitions must be an even number >= 2")
    t, n_configs = m.shape
    if t < 2 * n_partitions:
        raise ValueError("need at least 2 rows per partition")
    if metric not in ("sharpe", "mean"):
        raise ValueError(f"unknown metric: {metric!r}")

    blocks = np.array_split(np.arange(t), n_partitions)
    counts = np.array([b.size for b in blocks], dtype="float64")
    means = np.stack([m[b].mean(axis=0) for b in blocks])
    deviations = np.stack(
        [((m[b] - mu) ** 2).sum(axis=0) for b, mu in zip(blocks, means, strict=True)]
    )
    sums = counts[:, None] * means
    square_sums = counts[:, None] * means**2

    chosen = np.array(list(combinations(range(n_partitions), n_partitions // 2)))
    logits, is_best, oos_best = [], [], []
    for begin in range(0, len(chosen), chunk_size):
        part = chosen[begin : begin + chunk_size]
        rows = np.arange(len(part))
        mask = np.zeros((len(part), n_partitions))
        mask[rows[:, None], part] = 1.0
        in_sample = _set_metric(mask, counts, sums, square_sums, deviations, metric)
        out_sample = _set_metric(1.0 - mask, counts, sums, square_sums, deviations, metric)
        best = np.argmax(in_sample, axis=1)
        selected = out_sample[rows, best][:, None]
        with np.errstate(invalid="ignore"):  # inf - inf
            gap = np.abs(out_sample - selected)
        near = np.isfinite(selected) & (gap <= TIE_TOLERANCE * np.abs(selected))
        tied = (out_sample == selected) | near
        below = ((out_sample < selected) & ~tied).sum(axis=1)
        ties = tied.sum(axis=1)  # includes the selection itself
        rank = below + (ties + 1) / 2.0  # average rank; 1 = worst out-of-sample
        omega = rank / (n_configs + 1)
        logits.append(np.log(omega / (1.0 - omega)))
        is_best.append(in_sample[rows, best])
        oos_best.append(selected[:, 0])
    logit = np.concatenate(logits)
    oos = np.concatenate(oos_best)
    return PBOResult(
        pbo=float(np.mean(logit <= 0)),
        probability_of_loss=float(np.mean(oos < 0)),
        logits=logit,
        in_sample_best=np.concatenate(is_best),
        out_of_sample_best=oos,
        n_combinations=len(chosen),
    )
