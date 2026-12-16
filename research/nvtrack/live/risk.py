"""What the site shows in "no validated edge" mode (docs/PREREGISTRATION.md §8.3 and §8.4).

No buy-or-sell rule passed the holdouts, so the site shows risk, not recommendations:

* **Risk now.** Volatility over the last ``VOL_SESSIONS`` sessions, annualised, and the fall
  from the highest close of the last ``YEAR_SESSIONS``, from the published closes in today's
  shares.
* **The chance of a big fall** (``y_dd``): the validated model's forecast at a weekly decision
  (:mod:`nvtrack.live.model`), from Yahoo's adjusted closes. First the job recomputes the NVDA
  forecasts the research code saved with the model. If any differs by more than
  ``REFERENCE_TOLERANCE``, today's data or the job's features no longer match the research's,
  and no forecast is made.
* **How often it happened.** The share of NVDA's weekly decisions since 1999 whose next 13
  weeks beat T-bills (``y_up``: its model showed no skill, so this frequency is all the site
  shows) or held a fall of more than 20% (``y_dd``). The labels are the research code's
  (:mod:`nvtrack.labels`), with Ken French's monthly T-bill return spread over each month's
  sessions, on the same rows: decisions with ``WARMUP`` sessions of history.
* **What followed each forecast.** Once a forecast's 13 weeks have passed, whether the fall it
  gave a chance of happened: its label, worked out the same way.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nvtrack.baselines import WARMUP
from nvtrack.connectors import french
from nvtrack.features import SESSIONS_PER_YEAR, _by_stretch
from nvtrack.labels import make_labels
from nvtrack.live.model import DisplayModel, ModelRefused, nvda_features
from nvtrack.live.prices import adjusted
from nvtrack.marketcal import UNIT, nyse, to_date
from nvtrack.schedule import weekly_schedule

VOL_SESSIONS = 63
YEAR_SESSIONS = 252
REFERENCE_TOLERANCE = 1e-4


def _day(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%d")


@dataclass(frozen=True)
class Risk:
    session: pd.Timestamp
    close_usd: float  # as traded
    volatility: float  # annualised, from the last VOL_SESSIONS daily log returns
    from_high: float  # the close over the year's highest close, minus one (0 or less)
    high_usd: float  # the year's highest close, in today's shares
    high_on: pd.Timestamp

    def to_json(self) -> dict:
        return {
            "session": _day(self.session),
            "close_usd": self.close_usd,
            "volatility": self.volatility,
            "from_high": self.from_high,
            "high_usd": self.high_usd,
            "high_on": _day(self.high_on),
        }


def risk(closes: pd.Series, splits: pd.Series) -> Risk | None:
    """At the last of ``closes`` (published, as traded, in session order); None without
    ``VOL_SESSIONS`` daily moves."""
    if len(closes) <= VOL_SESSIONS:
        return None
    level = adjusted(closes, splits)
    moves = np.diff(np.log(level.to_numpy()[-(VOL_SESSIONS + 1) :]))
    year = level.iloc[-YEAR_SESSIONS:]
    high_on = pd.Timestamp(year.idxmax())
    return Risk(
        session=pd.Timestamp(level.index[-1]),
        close_usd=float(closes.iloc[-1]),
        volatility=float(math.sqrt(np.mean(moves**2) * SESSIONS_PER_YEAR)),
        from_high=float(level.iloc[-1] / year.max() - 1.0),
        high_usd=float(year.max()),
        high_on=high_on,
    )


# --- the drawdown model's forecast -----------------------------------------------------------


@dataclass(frozen=True)
class Forecast:
    decided_on: pd.Timestamp  # the weekly decision's session
    probability: float
    features: dict[str, float]  # raw, before standardising
    model_version: str
    refit: int
    valid_until: pd.Timestamp  # the model's next refit
    reference_difference: float

    def to_json(self) -> dict:
        return {
            "decided_on": _day(self.decided_on),
            "p_dd": self.probability,
            "features": self.features,
            "model_version": self.model_version,
            "refit": self.refit,
            "valid_until": _day(self.valid_until),
            "reference_difference": self.reference_difference,
        }


def model_version(model: DisplayModel, text: bytes) -> str:
    """The model's refit number and the start of its file's SHA-256."""
    return f"{model.target}-r{model.refit}-{hashlib.sha256(text).hexdigest()[:12]}"


def covers(model: DisplayModel, decided_on: pd.Timestamp) -> bool:
    """Whether the model makes the forecast at this decision: its refit's turn on the
    walk-forward schedule."""
    return model.first_forecast <= to_date(decided_on) < model.next_refit


def check_reference(model: DisplayModel, adjclose: pd.Series) -> float:
    """The largest difference between the forecasts the research code saved with the model
    and the same forecasts from ``adjclose``. Raises ModelRefused past the tolerance."""
    worst = 0.0
    for at, saved in sorted(model.reference.items()):
        worst = max(worst, abs(model.nvda_probability(adjclose, at) - saved))
    if not worst <= REFERENCE_TOLERANCE:
        raise ModelRefused(
            f"today's data give NVDA forecasts up to {worst:.2e} away from the ones saved with "
            f"the model (tolerance {REFERENCE_TOLERANCE:g})"
        )
    return worst


def forecast(
    model: DisplayModel,
    version: str,
    adjclose: pd.Series,
    decided_on: pd.Timestamp,
    reference_difference: float,
) -> Forecast:
    """The forecast at ``decided_on``, a decision the model covers."""
    decided_on = to_date(decided_on)
    if not covers(model, decided_on):
        raise ModelRefused(f"the model doesn't cover the decision of {decided_on.date()}")
    x = nvda_features(adjclose, decided_on, model.features)
    return Forecast(
        decided_on=decided_on,
        probability=float(model.predict(x)[0]),
        features={name: float(v) for name, v in zip(model.features, x[0], strict=True)},
        model_version=version,
        refit=model.refit,
        valid_until=model.next_refit,
        reference_difference=reference_difference,
    )


# --- how often it happened -------------------------------------------------------------------


@dataclass(frozen=True)
class Frequencies:
    y_up: float
    y_dd: float
    weeks: int  # decisions whose labels are known
    first: pd.Timestamp  # the first and last of those decisions
    last: pd.Timestamp

    def to_json(self) -> dict:
        return {
            "y_up": self.y_up,
            "y_dd": self.y_dd,
            "weeks": self.weeks,
            "first": _day(self.first),
            "last": _day(self.last),
        }


def daily_bills(monthly_rf: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """The daily T-bill return at ``sessions``: each month's rate spread over every NYSE
    session of that month."""
    days = pd.DatetimeIndex(sessions)
    calendar = nyse().sessions.as_unit(UNIT)
    first = days[0].to_period("M").to_timestamp()
    last = (days[-1].to_period("M") + 1).to_timestamp()
    months = calendar[(calendar >= first) & (calendar < last)]
    return french.daily_risk_free(monthly_rf, months).reindex(days)


def frequencies(adjclose: pd.Series, monthly_rf: pd.Series) -> Frequencies | None:
    """NVDA's historical frequencies of ``y_up`` and ``y_dd``; None if no label is known."""
    returns = adjclose.astype("float64").pct_change().iloc[1:]
    if returns.empty:
        return None
    _, position = _by_stretch(returns)
    days = pd.DatetimeIndex(returns.index)
    schedule = weekly_schedule(days)
    labels = make_labels(returns.to_frame("NVDA"), daily_bills(monthly_rf, days), schedule)
    rows = pd.Series(position, index=days).reindex(schedule.decisions).to_numpy() >= WARMUP
    up = labels.y_up["NVDA"].to_numpy()[rows]
    dd = labels.y_dd["NVDA"].to_numpy()[rows]
    known = np.isfinite(up) & np.isfinite(dd)
    if not known.any():
        return None
    decided = schedule.decisions[rows][known]
    return Frequencies(
        y_up=float(up[known].mean()),
        y_dd=float(dd[known].mean()),
        weeks=int(known.sum()),
        first=pd.Timestamp(decided[0]),
        last=pd.Timestamp(decided[-1]),
    )


@dataclass(frozen=True)
class Outcome:
    fell: bool  # y_dd: a close more than 20% below its running peak within the 13 weeks
    ends: pd.Timestamp  # the close the 13 weeks end at

    def to_json(self) -> dict:
        return {"fell": self.fell, "ends": _day(self.ends)}


def outcomes(adjclose: pd.Series, decided: Iterable[pd.Timestamp]) -> dict[pd.Timestamp, Outcome]:
    """What followed the forecasts made after the closes of ``decided``, for those whose 13
    weeks have passed: the label they forecast (``y_dd``), worked out by the research code
    (:mod:`nvtrack.labels`) on the same adjusted closes as the forecasts."""
    returns = adjclose.astype("float64").pct_change().iloc[1:]
    if returns.empty:
        return {}
    days = pd.DatetimeIndex(returns.index)
    schedule = weekly_schedule(days)
    no_bills = pd.Series(0.0, index=days)  # y_dd doesn't use the T-bill rate
    labels = make_labels(returns.to_frame("NVDA"), no_bills, schedule)
    fell = labels.y_dd["NVDA"]
    found: dict[pd.Timestamp, Outcome] = {}
    for d in decided:
        day = to_date(d)
        if day not in fell.index:
            continue
        value, end = fell.loc[day], labels.label_end.loc[day]
        if np.isfinite(value) and not pd.isna(end):
            found[day] = Outcome(fell=bool(value == 1.0), ends=pd.Timestamp(end))
    return found
