"""The model menu of docs/PREREGISTRATION.md §5, with its preprocessing (§4.2).

Mean models forecast ``y_sr`` (the 13-week excess return in units of its risk) from
standardised features: ``zero`` (the training mean), ``ridge`` and ``lgbm``. Every one is
fitted on rows pooled across a universe's assets. The variance model ``har`` is fitted per
asset; ``naive`` needs no fitting. Displayed probabilities use L2-penalised logistic
regression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import lightgbm
import numpy as np
from scipy import optimize

SEED = 20261215
FEATURE_CLIP = 5.0  # standardised features are clipped to +-5
TARGET_CLIP = 4.0  # training targets y_sr are clipped to +-4
VARIANCE_FLOOR = 1e-12  # before logs, in the HAR model
RIDGE_LAMBDAS = (0.1, 1.0, 10.0)
LGBM_SHAPES = ((4, 100), (4, 300), (8, 100), (8, 300))  # (leaves, trees)
LOGISTIC_LAMBDAS = (0.001, 0.01, 0.1)


class Standardizer:
    """Training mean and standard deviation per column (over its finite values); transformed
    values are clipped to +-``FEATURE_CLIP``, and missing values and columns that never vary
    in training become 0 (the training mean)."""

    def __init__(self, clip: float = FEATURE_CLIP) -> None:
        self.clip = clip

    def fit(self, x: np.ndarray) -> Standardizer:
        x = np.asarray(x, dtype="float64")
        finite = np.isfinite(x)
        count = finite.sum(axis=0)
        filled = np.where(finite, x, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = filled.sum(axis=0) / count
            square = (np.where(finite, x - mean, 0.0) ** 2).sum(axis=0)
            sd = np.sqrt(square / (count - 1))
        self.usable = (count >= 2) & np.isfinite(sd) & (sd > 0)
        self.mean = np.where(self.usable, mean, 0.0)
        self.sd = np.where(self.usable, sd, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype="float64")
        z = np.clip((x - self.mean) / self.sd, -self.clip, self.clip)
        z[~np.isfinite(z)] = 0.0
        z[:, ~self.usable] = 0.0
        return z


# --- mean models -------------------------------------------------------------------------


@dataclass(frozen=True)
class MeanSpec:
    kind: str  # "zero", "ridge" or "lgbm"
    features: str = ""  # "P", "PK" or "PKM" ("" for zero)
    lam: float | None = None
    leaves: int | None = None
    trees: int | None = None

    @property
    def name(self) -> str:
        if self.kind == "zero":
            return "zero"
        if self.kind == "ridge":
            return f"ridge-{self.lam:g}-{self.features}"
        if self.kind == "lgbm":
            return f"lgbm-{self.leaves}x{self.trees}-{self.features}"
        raise ValueError(f"unknown model kind {self.kind!r}")

    def params(self) -> dict[str, object]:
        out: dict[str, object] = {"kind": self.kind, "features": self.features}
        if self.kind == "ridge":
            out["lambda"] = self.lam
        if self.kind == "lgbm":
            out.update(lgbm_params(self.leaves, 0) | {"n_estimators": self.trees})
            out.pop("min_data_in_leaf")
            out["min_data_in_leaf"] = "max(200, 1% of training rows)"
        return out


def mean_menu() -> list[MeanSpec]:
    """Every mean model of §5.1 except ``ens``, which is built from the selected ones."""
    menu = [MeanSpec("zero")]
    for features in ("P", "PK", "PKM"):
        menu += [MeanSpec("ridge", features, lam=lam) for lam in RIDGE_LAMBDAS]
        menu += [
            MeanSpec("lgbm", features, leaves=leaves, trees=trees) for leaves, trees in LGBM_SHAPES
        ]
    return menu


def fit_ridge(z: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
    """Minimise mean((y - b0 - z b)^2) + lam |b|^2; the intercept isn't penalised."""
    n = z.shape[0]
    mean_z = z.mean(axis=0)
    centred = z - mean_z
    mean_y = float(y.mean())
    gram = centred.T @ centred / n + lam * np.eye(z.shape[1])
    coef = np.linalg.solve(gram, centred.T @ (y - mean_y) / n)
    return mean_y - float(mean_z @ coef), coef


def lgbm_params(leaves: int, n_rows: int) -> dict[str, object]:
    return {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": leaves,
        "max_depth": 3,
        "min_data_in_leaf": max(200, math.ceil(0.01 * n_rows)),
        "feature_fraction": 0.7,
        "bagging_fraction": 0.5,
        "bagging_freq": 1,
        "lambda_l2": 10.0,
        "seed": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 1,
        "verbose": -1,
    }


def fit_lgbm(z: np.ndarray, y: np.ndarray, leaves: int, trees: int) -> lightgbm.Booster:
    """LightGBM with the pre-registered settings. Its first k trees are exactly the model
    with k trees (same seed, one thread), so one fit of 300 trees also gives the 100-tree
    model: predict with ``num_iteration=100``."""
    params = lgbm_params(leaves, z.shape[0])
    return lightgbm.train(params, lightgbm.Dataset(z, y), num_boost_round=trees)


def fit_predict_mean(
    spec: MeanSpec, z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray
) -> tuple[np.ndarray, object]:
    """Fit ``spec`` on standardised training rows (targets already clipped) and forecast the
    test rows; also returns the fitted model (for importances)."""
    if spec.kind == "zero":
        mean = float(y_train.mean())
        return np.full(z_test.shape[0], mean), mean
    if spec.kind == "ridge":
        intercept, coef = fit_ridge(z_train, y_train, float(spec.lam))
        return intercept + z_test @ coef, coef
    if spec.kind == "lgbm":
        booster = fit_lgbm(z_train, y_train, int(spec.leaves), int(spec.trees))
        return booster.predict(z_test), booster
    raise ValueError(f"unknown model kind {spec.kind!r}")


def clip_target(y: np.ndarray) -> np.ndarray:
    return np.clip(y, -TARGET_CLIP, TARGET_CLIP)


# --- displayed probabilities -------------------------------------------------------------


def fit_logistic(z: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
    """Minimise mean log-loss + lam |b|^2 (the intercept isn't penalised)."""
    n, k = z.shape

    def loss(params: np.ndarray) -> tuple[float, np.ndarray]:
        b0, b = params[0], params[1:]
        eta = b0 + z @ b
        # log(1 + e^eta) - y eta, computed stably
        value = np.mean(np.logaddexp(0.0, eta) - y * eta) + lam * float(b @ b)
        p = 0.5 * (1.0 + np.tanh(0.5 * eta))
        residual = (p - y) / n
        grad = np.concatenate([[residual.sum()], z.T @ residual + 2.0 * lam * b])
        return float(value), grad

    base = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    start = np.concatenate([[np.log(base / (1 - base))], np.zeros(k)])
    result = optimize.minimize(loss, start, jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"logistic fit failed: {result.message}")
    return float(result.x[0]), result.x[1:]


def predict_logistic(z: np.ndarray, intercept: float, coef: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * (intercept + z @ coef)))


# --- variance models ---------------------------------------------------------------------


def har_design(sigma2_5: np.ndarray, sigma2_21: np.ndarray, sigma2_63: np.ndarray) -> np.ndarray:
    """Intercept and the logs of the weekly, monthly and quarterly variances."""
    parts = [
        np.log(np.maximum(np.asarray(v, dtype="float64"), VARIANCE_FLOOR))
        for v in (sigma2_5, sigma2_21, sigma2_63)
    ]
    return np.column_stack([np.ones(parts[0].size), *parts])


@dataclass(frozen=True)
class HarFit:
    coef: np.ndarray
    residual_variance: float

    def log_fit(self, design: np.ndarray) -> np.ndarray:
        return design @ self.coef

    def forecast(self, design: np.ndarray) -> np.ndarray:
        """exp(fit + s^2/2): the mean squared daily log return expected over the label."""
        return np.exp(self.log_fit(design) + 0.5 * self.residual_variance)


def fit_har(design: np.ndarray, y_rv: np.ndarray) -> HarFit:
    """Least squares of log y_rv on the design; s^2 with 4 degrees of freedom used."""
    target = np.log(np.maximum(np.asarray(y_rv, dtype="float64"), VARIANCE_FLOOR))
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coef
    dof = max(design.shape[0] - design.shape[1], 1)
    return HarFit(coef, float(residual @ residual / dof))
