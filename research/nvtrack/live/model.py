"""The displayed drawdown probability for NVDA (docs/PREREGISTRATION.md §5.4, §8.3 and §10).

The holdouts found the ``y_dd`` model skilful (docs/holdout.md), so the website shows its
forecast as a calibrated probability: the chance that NVDA's close falls more than 20% below
its running peak within the next 13 weeks, the peak starting at the next session's close. The
model was validated on 49 US industries and three regions, never on NVDA alone.

* ``python -m nvtrack.live.model --verify`` fits the model of the holdout run's latest
  walk-forward refit and writes its parameters to ``docs/results/display_model.json``. It
  first reproduces the holdout's skill on H1 exactly, then checks that the saved parameters
  give the very forecasts the walk-forward made. It runs once, on the holdout run's data.
* ``python -m nvtrack.live.model`` (no ``--verify``) is the yearly refit of §10: when the
  walk-forward schedule says the next refit starts, it fits on every row whose label had ended
  by then, from freshly downloaded data. With ``--due`` it only prints whether that refit is
  due, which the research workflow checks each Saturday.
* :class:`DisplayModel` gives the daily job NVDA's probability at a weekly decision, from
  Yahoo's adjusted closes, with the research code's own features and standardising.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nvtrack import config, dataset, experiment, features, models
from nvtrack.baselines import WARMUP
from nvtrack.marketcal import UNIT, nyse, to_date
from nvtrack.schedule import weekly_decisions
from nvtrack.validation.cpcv import average_over_splits

MODEL_FILE = Path("docs/results/display_model.json")
DEVELOPMENT_JSON = Path("docs/results/development.json")
HOLDOUT_JSON = Path("docs/results/holdout.json")
TARGET = "y_dd"
TOLERANCE = 1e-9  # as for the holdout's reproduction (amendment 2, item 6)
REFERENCE_WEEKS = 8  # NVDA forecasts kept to check the daily job's features against
FORMAT = 1


class ModelRefused(RuntimeError):
    """The model can't be fitted or saved under the pre-registered rules."""


@dataclass(frozen=True)
class DisplayModel:
    target: str
    lam: float
    features: tuple[str, ...]
    mean: np.ndarray
    sd: np.ndarray
    usable: np.ndarray
    clip: float
    intercept: float
    coef: np.ndarray
    first_forecast: pd.Timestamp  # the refit's first decision
    next_refit: pd.Timestamp  # the first decision of the next refit, on the same schedule
    training_rows: int
    refit: int  # its number on the walk-forward schedule, counting from 1
    reference: dict[pd.Timestamp, float]  # NVDA's probabilities from the research code

    def scaler(self) -> models.Standardizer:
        scaler = models.Standardizer(self.clip)
        scaler.mean, scaler.sd, scaler.usable = self.mean, self.sd, self.usable
        return scaler

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Probabilities for rows of raw features in ``features`` order."""
        z = self.scaler().transform(np.atleast_2d(np.asarray(x, dtype="float64")))
        return models.predict_logistic(z, self.intercept, self.coef)

    def nvda_probability(self, adjclose: pd.Series, at: pd.Timestamp) -> float:
        """The forecast at the decision after the close of session ``at``."""
        return float(self.predict(nvda_features(adjclose, at, self.features))[0])

    def to_json(self) -> dict:
        return {
            "format": FORMAT,
            "target": self.target,
            "lambda": self.lam,
            "features": list(self.features),
            "scaler": {
                "mean": self.mean.tolist(),
                "sd": self.sd.tolist(),
                "usable": [bool(u) for u in self.usable],
                "clip": self.clip,
            },
            "intercept": self.intercept,
            "coef": self.coef.tolist(),
            "first_forecast": self.first_forecast.strftime("%Y-%m-%d"),
            "next_refit": self.next_refit.strftime("%Y-%m-%d"),
            "training_rows": self.training_rows,
            "refit": self.refit,
            "nvda_reference": {
                t.strftime("%Y-%m-%d"): p for t, p in sorted(self.reference.items())
            },
        }

    @classmethod
    def from_json(cls, data: dict) -> DisplayModel:
        if data.get("format") != FORMAT:
            raise ModelRefused(f"unknown display model format {data.get('format')!r}")
        names = tuple(data["features"])
        scaler = data["scaler"]
        arrays = {
            "mean": np.array(scaler["mean"], dtype="float64"),
            "sd": np.array(scaler["sd"], dtype="float64"),
            "coef": np.array(data["coef"], dtype="float64"),
        }
        usable = np.array(scaler["usable"], dtype=bool)
        if any(a.shape != (len(names),) for a in (*arrays.values(), usable)):
            raise ModelRefused("the display model's arrays don't match its features")
        values = [*arrays["mean"], *arrays["sd"], *arrays["coef"], data["intercept"]]
        if not all(math.isfinite(v) for v in values) or (arrays["sd"] <= 0).any():
            raise ModelRefused("the display model has an unusable number")
        return cls(
            target=str(data["target"]),
            lam=float(data["lambda"]),
            features=names,
            mean=arrays["mean"],
            sd=arrays["sd"],
            usable=usable,
            clip=float(scaler["clip"]),
            intercept=float(data["intercept"]),
            coef=arrays["coef"],
            first_forecast=to_date(data["first_forecast"]),
            next_refit=to_date(data["next_refit"]),
            training_rows=int(data["training_rows"]),
            refit=int(data["refit"]),
            reference={to_date(t): float(p) for t, p in data["nvda_reference"].items()},
        )

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> DisplayModel:
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def nvda_features(adjclose: pd.Series, at: pd.Timestamp, names: Sequence[str]) -> np.ndarray:
    """The features of NVDA's row at decision session ``at``, computed as the research
    datasets compute them: from daily total returns (``adjclose``'s changes) up to ``at``."""
    at = to_date(at)
    closes = adjclose.loc[:at]
    if len(closes) == 0 or closes.index[-1] != at:
        raise ModelRefused(f"no adjusted close for {at.date()}")
    values = closes.to_numpy(dtype="float64")
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ModelRefused("adjusted closes must be positive")
    returns = closes.pct_change().iloc[1:]
    frame, position = features._by_stretch(returns)
    if position[-1] < WARMUP:
        raise ModelRefused(f"fewer than {WARMUP} unbroken sessions before {at.date()}")
    return frame.loc[at, list(names)].to_numpy(dtype="float64")[None, :]


# --- fitting -----------------------------------------------------------------------------------


def training_rows(data: dataset.Dataset, first: pd.Timestamp) -> np.ndarray:
    """The rows a refit whose first decision is ``first`` learns from: decided before it, with
    a label that had ended by it (the walk-forward's rule, cpcv.walk_forward_splits)."""
    times = pd.DatetimeIndex(data.times)
    ends = pd.DatetimeIndex(data.label_end)
    return np.flatnonzero(np.asarray((ends <= first) & (times < first)))


def fit(
    data: dataset.Dataset,
    first: pd.Timestamp,
    lam: float,
    feature_set: str,
    *,
    next_refit: pd.Timestamp,
    refit: int,
) -> DisplayModel:
    """The ``y_dd`` model of the refit starting at ``first``, as experiment.display_forecasts
    fits it."""
    main = experiment.Arrays.of(data)
    columns = experiment.display_columns(feature_set)
    train = training_rows(data, first)
    y_all = getattr(main, TARGET)
    usable = train[np.isfinite(y_all[train])]
    if usable.size == 0:
        raise ModelRefused(f"no labelled rows before {first.date()}")
    raw = main.x[np.ix_(usable, columns)]
    scaler = models.Standardizer().fit(raw)
    intercept, coef = models.fit_logistic(scaler.transform(raw), y_all[usable], lam)
    return DisplayModel(
        target=TARGET,
        lam=lam,
        features=tuple(experiment.COLUMNS[c] for c in columns),
        mean=scaler.mean,
        sd=scaler.sd,
        usable=scaler.usable,
        clip=scaler.clip,
        intercept=intercept,
        coef=np.asarray(coef, dtype="float64"),
        first_forecast=first,
        next_refit=next_refit,
        training_rows=int(usable.size),
        refit=refit,
        reference={},
    )


def nyse_decisions() -> pd.DatetimeIndex:
    """Every weekly decision on the NYSE calendar (from 1990 to about a year ahead)."""
    return weekly_decisions(nyse().sessions.as_unit(UNIT))


def next_refit_after(first: pd.Timestamp) -> pd.Timestamp:
    """The first decision of the refit after the one starting at ``first``: 52 weekly
    decisions later, on the NYSE calendar."""
    decisions = nyse_decisions()
    position = decisions.get_indexer([first])[0]
    if position < 0:
        raise ModelRefused(f"{first.date()} isn't a weekly decision")
    if position + experiment.REFIT_DATES >= len(decisions):
        raise ModelRefused("the calendar doesn't reach the next refit yet")
    return decisions[position + experiment.REFIT_DATES]


def check_schedule(starts: Sequence[pd.Timestamp]) -> None:
    """The walk-forward's refits must be 52 NYSE weekly decisions apart wherever the calendar
    covers them, or ``next_refit_after`` wouldn't continue the same schedule."""
    decisions = nyse_decisions()
    covered = [pd.Timestamp(s) for s in starts if pd.Timestamp(s) >= decisions[0]]
    positions = decisions.get_indexer(covered)
    if len(covered) < 2 or (positions < 0).any():
        raise ModelRefused("the walk-forward's refit dates aren't NYSE weekly decisions")
    if (np.diff(positions) != experiment.REFIT_DATES).any():
        raise ModelRefused("the walk-forward's refits aren't 52 NYSE weekly decisions apart")


def nvda_reference(model: DisplayModel, nvda: dataset.Dataset) -> dict[pd.Timestamp, float]:
    """NVDA's probabilities at its last decisions, from the research dataset's rows: the daily
    job's features, computed from freshly downloaded prices, must reproduce them."""
    rows = nvda.rows.iloc[-REFERENCE_WEEKS:]
    probabilities = model.predict(rows[list(model.features)].to_numpy(dtype="float64"))
    dates = pd.DatetimeIndex(rows["decision"])
    return {t: float(p) for t, p in zip(dates, probabilities, strict=True)}


@dataclass(frozen=True)
class Verified:
    """The one-time export's checks against the holdout run."""

    skill: dict[str, float]  # target -> H1 log-loss skill, reproduced
    recorded: dict[str, float]  # target -> as docs/results/holdout.json has it
    forecasts_difference: float  # saved parameters vs the walk-forward's last-refit forecasts
    refits: int


def verify_and_fit(
    data: dataset.Dataset,
    nvda: dataset.Dataset,
    development: dict,
    holdout: dict,
    *,
    workers: int | None = None,
) -> tuple[DisplayModel, Verified]:
    """Reproduce the holdout's H1 display skills, then fit the latest refit's ``y_dd`` model
    and check its saved parameters reproduce that refit's forecasts."""
    from nvtrack.holdout import log_loss_skill  # the holdout's own skill function

    if not holdout["display"][TARGET]["shown_as_calibrated"]:
        raise ModelRefused(f"the holdouts didn't validate {TARGET}; nothing to show")
    feature_set = development["allowed_sets"][-1]
    main = experiment.Arrays.of(data)
    splits = experiment.walk_forward(data)
    if len(splits) != holdout["info"]["refits"]:
        raise ModelRefused(
            f"{len(splits)} walk-forward refits, but the holdout run had "
            f"{holdout['info']['refits']}: this isn't the holdout run's data"
        )
    starts = experiment.refit_starts(data, splits)
    check_schedule([pd.Timestamp(s) for s in starts])
    displays = experiment.fit_displays(main, splits, feature_set, workers=workers)
    walked = average_over_splits(splits, displays.test, len(data.rows), allow_untested=True)
    first_h1 = to_date(holdout["info"]["h1_first_decision"])
    in_h1 = np.asarray(pd.DatetimeIndex(data.times) >= first_h1)
    index = {name: i for i, name in enumerate(experiment.DISPLAY_NAMES)}
    skill, recorded = {}, {}
    for target in experiment.DISPLAY_TARGETS:
        lam = float(development["display"][target]["lambda"])
        y = data.rows[target].to_numpy(dtype="float64")[in_h1]
        skill[target], _ = log_loss_skill(
            y, walked[in_h1, index[f"{target}-{lam:g}"]], walked[in_h1, index[f"{target}-base"]]
        )
        recorded[target] = float(holdout["display"][target]["skill"]["H1"])
        if not abs(skill[target] - recorded[target]) <= TOLERANCE:
            raise ModelRefused(
                f"{target}: H1 skill {skill[target]!r} doesn't reproduce the holdout's "
                f"{recorded[target]!r}"
            )

    lam = float(development["display"][TARGET]["lambda"])
    first = pd.Timestamp(starts[-1])
    model = fit(
        data,
        first,
        lam,
        feature_set,
        next_refit=next_refit_after(first),
        refit=len(splits),
    )
    last = splits[-1]
    expected = displays.test[-1][:, index[f"{TARGET}-{lam:g}"]]
    columns = experiment.display_columns(feature_set)
    found = model.predict(main.x[np.ix_(last.test, columns)])
    difference = float(np.max(np.abs(found - expected))) if found.size else 0.0
    if not difference <= TOLERANCE:
        raise ModelRefused(
            f"the saved parameters' forecasts differ from the walk-forward's by {difference:.3g}"
        )
    model = dataclasses.replace(model, reference=nvda_reference(model, nvda))
    return model, Verified(skill, recorded, difference, len(splits))


def refit_due(
    previous: DisplayModel, data: dataset.Dataset, nvda: dataset.Dataset, development: dict
) -> DisplayModel:
    """The yearly refit (§10): the next scheduled refit, on every row whose label had ended by
    its first decision."""
    first = previous.next_refit
    model = fit(
        data,
        first,
        previous.lam,
        development["allowed_sets"][-1],
        next_refit=next_refit_after(first),
        refit=previous.refit + 1,
    )
    if model.features != previous.features:
        raise ModelRefused("the refit's features differ from the previous model's")
    return dataclasses.replace(model, reference=nvda_reference(model, nvda))


# --- the command ---------------------------------------------------------------------------------


def _write(model: DisplayModel, path: Path, extra: dict) -> None:
    text = json.dumps({**model.to_json(), **extra}, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> int:
    from nvtrack import universes
    from nvtrack.holdout import SNAPSHOT, U1_TITLE, _until, check_data, check_repository
    from nvtrack.pit import store

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=str(MODEL_FILE), help="where to write the parameters")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="the one-time export: reproduce the holdout run first (needs its data)",
    )
    parser.add_argument("--workers", type=int, default=None, help="parallel fitting processes")
    parser.add_argument(
        "--due",
        action="store_true",
        help="only print whether the yearly refit is due (true or false), reading no data",
    )
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.due:
        due = to_date(pd.Timestamp.now(tz="UTC")) >= DisplayModel.load(out).next_refit
        print("true" if due else "false")
        return 0
    if args.verify:  # before reading any data
        if out.exists():
            raise ModelRefused(f"{out} exists: the one-time export has run")
        check_repository(Path.cwd(), [DEVELOPMENT_JSON, HOLDOUT_JSON, SNAPSHOT])
        check_data(config.data_dir(), SNAPSHOT)
    development = json.loads(DEVELOPMENT_JSON.read_text(encoding="utf-8"))
    # U1 and NVDA exactly as the holdout run loaded them (holdout.load_universes), without U4
    rf = universes.risk_free()
    end = rf.index[-1]
    u1 = dataset.Universe(
        "U1", U1_TITLE, _until(universes.u1_returns(), end), rf, universes.u1_market()
    )
    u3 = dataset.Universe(
        "U3", "NVDA", _until(universes.u3_returns(), end), rf, _until(universes.u3_market(), end)
    )
    fred = store.load("fred")
    data = dataset.build(u1, fred)
    nvda = dataset.build(u3, fred)

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    if args.verify:
        holdout = json.loads(HOLDOUT_JSON.read_text(encoding="utf-8"))
        model, verified = verify_and_fit(data, nvda, development, holdout, workers=args.workers)
        log(f"H1 skill reproduced: {verified.skill} (holdout: {verified.recorded})")
        extra = {
            "verified": {
                "h1_skill": verified.skill,
                "holdout_h1_skill": verified.recorded,
                "forecasts_difference": verified.forecasts_difference,
            },
            "data_end": end.strftime("%Y-%m-%d"),
        }
    else:
        previous = DisplayModel.load(out)
        today = to_date(pd.Timestamp.now(tz="UTC"))
        if today < previous.next_refit:
            raise ModelRefused(
                f"the next refit starts on {previous.next_refit.date()}, not yet: nothing to do"
            )
        model = refit_due(previous, data, nvda, development)
        extra = {"data_end": end.strftime("%Y-%m-%d")}
    _write(model, out, extra)
    log(
        f"refit {model.refit}: first forecast {model.first_forecast.date()}, next refit "
        f"{model.next_refit.date()}, {model.training_rows} training rows"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
