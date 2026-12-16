"""The daily job (PLAN.md §8), run twice each evening by .github/workflows/daily.yml:

1. reads what the website's database has published: closes, splits, your lots, the ledger's
   recent entries and the alert log;
2. fetches NVDA's closes from Tiingo, Yahoo and Alpaca, decides what to publish
   (:mod:`nvtrack.live.prices`) and adds the pound's rate from FRED;
3. checks your rules on each lot and the market events (:mod:`nvtrack.live.rules`);
4. once a week has closed, makes the drawdown model's forecast, records it with the risk
   numbers in the ledger (:mod:`nvtrack.live.ledger`) and sends it to your phone;
5. sends the alerts not yet delivered, logs them, checks the ledger's chain against the
   anchor, publishes its status and writes the new anchor.

Every step can run again: a second run in a day finds everything done and sends nothing new.
The public log shows counts and statuses only, never your lots, your alerts or the prices.

    python -m nvtrack.live.daily [--dry-run] [--now TIME] [--accept-move DATE] [--anchor FILE]
    python -m nvtrack.live.daily --test-alert   # only a test message to your Telegram chat
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from nvtrack import config
from nvtrack.config import ConfigError, setting
from nvtrack.connectors.alpaca import AlpacaClient, AlpacaError
from nvtrack.connectors.fred import FredClient, FredError
from nvtrack.connectors.french import FrenchClient
from nvtrack.connectors.tiingo import TiingoClient, TiingoError
from nvtrack.connectors.yahoo import YahooClient, YahooError
from nvtrack.live import ledger, prices, risk, rules
from nvtrack.live.days import written
from nvtrack.live.ledger import LedgerBroken
from nvtrack.live.model import MODEL_FILE, DisplayModel, ModelRefused, nyse_decisions
from nvtrack.live.notify import Heartbeat, Telegram, fit
from nvtrack.live.prices import Notice
from nvtrack.live.supabase import Supabase, SupabaseError
from nvtrack.marketcal import UNIT, to_date

KINDS = ("rule", "event", "weekly", "data", "error")  # also the order alerts go out in
ALERT_MEMORY = pd.Timedelta(days=60)  # how far back the alert log is read
LOOKBACK = 40  # sessions before the last published close that the keyed sources resend
SOURCE_ALERT_AFTER = 2  # a source that fails on this many runs in a row raises an alert
REFIT_GRACE = pd.Timedelta(days=3)  # after the refit date, before its delay is alerted
# errors whose messages are ours and safe for the public log
SAFE_ERRORS = (
    ConfigError,
    SupabaseError,
    ModelRefused,
    LedgerBroken,
    TiingoError,
    AlpacaError,
    YahooError,
    FredError,
)


# --- settings and clients --------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    supabase_url: str
    supabase_key: str
    tiingo: str | None
    alpaca: tuple[str, str] | None
    telegram: tuple[str, str] | None

    @classmethod
    def from_env(cls) -> Settings:
        url = setting(config.ENV_SUPABASE_URL)
        key = setting(config.ENV_SUPABASE_SECRET_KEY)
        if not (url and key):
            raise ConfigError(
                f"Set {config.ENV_SUPABASE_URL} and {config.ENV_SUPABASE_SECRET_KEY}: the job "
                "publishes to your Supabase project."
            )
        tiingo = setting(config.ENV_TIINGO_TOKEN)
        key_id = setting(config.ENV_ALPACA_KEY_ID)
        secret = setting(config.ENV_ALPACA_SECRET_KEY)
        if bool(key_id) != bool(secret):
            raise ConfigError("Set both of Alpaca's keys, or neither.")
        if not (tiingo or key_id):
            raise ConfigError(
                "Set a Tiingo token or Alpaca's keys: a close is published only when two "
                "sources agree, and Yahoo is one."
            )
        token = setting(config.ENV_TELEGRAM_BOT_TOKEN)
        chat = setting(config.ENV_TELEGRAM_CHAT_ID)
        if bool(token) != bool(chat):
            raise ConfigError("Set both the Telegram bot's token and your chat ID, or neither.")
        return cls(
            supabase_url=url,
            supabase_key=key,
            tiingo=tiingo,
            alpaca=(key_id, secret) if key_id and secret else None,
            telegram=(token, chat) if token and chat else None,
        )


Fetchers = Mapping[str, Callable[[], object]]


@dataclass(frozen=True)
class Clients:
    db: Any  # Supabase, or a stand-in with the same methods
    telegram: Telegram | None
    fetchers: Callable[[pd.Timestamp, pd.Timestamp], Fetchers]  # (start, now) -> fetchers
    usd_per_gbp: Callable[[], pd.Series]  # FRED's DEXUSUK by date
    bills: Callable[[], pd.Series]  # Ken French's monthly T-bill return by month

    @classmethod
    def real(cls, settings: Settings, telegram: Telegram | None) -> Clients:
        def fetchers(start: pd.Timestamp, now: pd.Timestamp) -> Fetchers:
            found: dict[str, Callable[[], object]] = {"yahoo": partial(yahoo_chart, now)}
            if settings.tiingo:
                found["tiingo"] = partial(tiingo_closes, settings.tiingo, start)
            if settings.alpaca:
                found["alpaca"] = partial(alpaca_closes, settings.alpaca, start)
            return found

        return cls(
            db=Supabase(settings.supabase_url, settings.supabase_key),
            telegram=telegram,
            fetchers=fetchers,
            usd_per_gbp=lambda: usd_per_gbp(FredClient()),
            bills=lambda: FrenchClient().factors_monthly()["RF"],
        )


def yahoo_chart(now: pd.Timestamp) -> object:
    """Yahoo's whole NVDA history: its closes, adjusted closes and splits."""
    return YahooClient().daily(prices.TICKER, prices.FIRST_SESSION, now=now)


def tiingo_closes(token: str, start: pd.Timestamp) -> pd.Series:
    return TiingoClient(token).closes(prices.TICKER, start)


def alpaca_closes(keys: tuple[str, str], start: pd.Timestamp) -> pd.Series:
    return AlpacaClient(*keys).closes(prices.TICKER, max(start, prices.ALPACA_START))


def usd_per_gbp(client: FredClient) -> pd.Series:
    """FRED's daily DEXUSUK: US dollars per pound, noon buying rates in New York."""
    observations = client.fetch("DEXUSUK").dropna(subset=["value"])
    index = pd.DatetimeIndex(observations["date"]).as_unit(UNIT)
    values = observations["value"].to_numpy(dtype="float64")
    return pd.Series(values, index=index, name="usd_per_gbp").sort_index()


# --- what the database has -------------------------------------------------------------------


def _dates(values: Iterable[Any]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([to_date(v) for v in values], dtype=f"datetime64[{UNIT}]")


def _float(value: Any) -> float:
    return math.nan if value is None else float(value)


def load_prices(db: Any) -> pd.DataFrame:
    rows = db.select(
        "prices", ["session", "close_usd", "sources", "usd_per_gbp"], order="session.asc"
    )
    return pd.DataFrame(
        {
            "close_usd": [float(r["close_usd"]) for r in rows],
            "sources": [tuple(r["sources"]) for r in rows],
            "usd_per_gbp": [_float(r["usd_per_gbp"]) for r in rows],
        },
        index=_dates(r["session"] for r in rows),
    )


def load_splits(db: Any) -> pd.Series:
    rows = db.select("splits", ["ex_date", "ratio"], order="ex_date.asc")
    return pd.Series(
        [float(r["ratio"]) for r in rows],
        index=_dates(r["ex_date"] for r in rows),
        name="ratio",
        dtype="float64",
    )


def load_status(db: Any) -> dict[str, Any]:
    """The previous run's summary ({} before the first run)."""
    rows = db.select("status", ["summary"], order="id.asc")
    summary = rows[0].get("summary") if rows else None
    return summary if isinstance(summary, dict) else {}


def fetch_start(published: pd.DatetimeIndex) -> pd.Timestamp:
    """Where the keyed sources' downloads start: NVDA's first session before anything is
    published, else ``LOOKBACK`` sessions before the last published close."""
    if len(published) == 0:
        return prices.FIRST_SESSION
    days = prices.sessions_through(published[-1])
    return days[max(0, len(days) - LOOKBACK)]


# --- what to write ---------------------------------------------------------------------------


def _same_rate(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9


def price_rows(
    closes: pd.DataFrame, published: pd.DataFrame, fx: pd.Series | None
) -> list[dict[str, Any]]:
    """The sessions to write: new ones, and those whose close, sources or pound rate changed.
    A known pound rate is never removed."""
    rows = []
    for t, row in closes.iterrows():
        rate = math.nan if fx is None else _float(fx.get(t))
        if t in published.index:
            old = published.loc[t]
            if math.isnan(rate):
                rate = float(old["usd_per_gbp"])
            unchanged = (
                abs(row["close_usd"] / old["close_usd"] - 1.0) <= prices.SAME
                and tuple(row["sources"]) == tuple(old["sources"])
                and _same_rate(rate, float(old["usd_per_gbp"]))
            )
            if unchanged:
                continue
        rows.append(
            {
                "session": f"{t:%Y-%m-%d}",
                "close_usd": float(row["close_usd"]),
                "usd_per_gbp": None if math.isnan(rate) else rate,
                "sources": list(row["sources"]),
            }
        )
    return rows


def split_rows(splits: pd.Series, published: pd.Series) -> list[dict[str, Any]]:
    return [
        {"ex_date": f"{t:%Y-%m-%d}", "ratio": float(ratio)}
        for t, ratio in splits.items()
        if t not in published.index or not math.isclose(published.loc[t], ratio, rel_tol=1e-12)
    ]


# --- alerts ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Alert:
    kind: str
    key: str
    text: str
    lot_id: int | None = None

    @classmethod
    def of(cls, notice: Notice) -> Alert:
        kind = notice.key.split(":", 1)[0]
        if kind not in KINDS:
            raise ValueError(f"no alert kind for the key {notice.key!r}")
        return cls(kind, notice.key, notice.text)


def deliver(
    db: Any, telegram: Telegram | None, alerts: Sequence[Alert], now: pd.Timestamp
) -> dict[str, int]:
    """Send each alert not yet delivered, and log it: every delivered one, and a failed one
    only the first time. Without Telegram, each alert is logged once, undelivered."""
    recent = {"sent_at": f"gte.{(now - ALERT_MEMORY).isoformat()}"}
    log = db.select("alerts", ["key", "delivered"], order="id.asc", filters=recent)
    delivered = {r["key"] for r in log if r["delivered"]}
    logged = {r["key"] for r in log}
    counts = {"sent": 0, "failed": 0, "already_sent": 0}
    seen: set[str] = set()
    for alert in sorted(alerts, key=lambda a: KINDS.index(a.kind)):
        if alert.key in seen:
            continue
        seen.add(alert.key)
        if alert.key in delivered:
            counts["already_sent"] += 1
            continue
        ok = telegram.send(alert.text)[0] if telegram is not None else False
        counts["sent" if ok else "failed"] += 1
        if ok or alert.key not in logged:
            row = {
                "kind": alert.kind,
                "key": alert.key,
                "lot_id": alert.lot_id,
                "message": fit(alert.text),
                "delivered": ok,
            }
            db.insert("alerts", [row])
    return counts


def weekly_text(
    forecast: risk.Forecast, at: risk.Risk | None, frequencies: Mapping[str, Any] | None
) -> str:
    lines = [
        f"NVDA, the week to {written(forecast.decided_on, weekday=True)}.",
        f"Chance of a fall of more than 20% from its peak within 13 weeks: "
        f"{forecast.probability:.0%}. The model passed its tests on 49 US industries and 3 "
        "regions; it wasn't tested on NVDA alone.",
    ]
    if frequencies:
        since = str(frequencies["first"])[:4]
        lines.append(
            f"Since {since}, {frequencies['y_dd']:.0%} of NVDA's weeks were followed by such a "
            f"fall. No model could say whether NVDA will beat T-bills over 13 weeks; it did "
            f"after {frequencies['y_up']:.0%} of weeks."
        )
    if at is not None:
        lines.append(
            f"Close ${at.close_usd:,.2f}, {abs(at.from_high):.1%} below the year's highest close "
            f"(${at.high_usd:,.2f} on {written(at.high_on)}). Volatility over 3 months: "
            f"{at.volatility:.0%} a year."
        )
    lines.append(rules.NOT_A_SIGNAL)
    return "\n".join(lines)


# --- the run ---------------------------------------------------------------------------------


def _finite(value: Any) -> Any:
    """``value`` with every NaN or infinite float replaced by None, for JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {str(error)[:300]}"


def run(
    clients: Clients,
    now: pd.Timestamp,
    *,
    model_path: Path = MODEL_FILE,
    accepted: Sequence[pd.Timestamp] = (),
    anchor_path: Path | None = None,
    dry_run: bool = False,
) -> list[str]:
    """One run of the job. Returns the lines for the public log."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    db = clients.db
    model_text = Path(model_path).read_bytes()
    model = DisplayModel.from_json(json.loads(model_text))
    version = risk.model_version(model, model_text)
    before = load_status(db)

    # 1-2. the closes
    published = load_prices(db)
    published_splits = load_splits(db)
    start = fetch_start(pd.DatetimeIndex(published.index))
    fetched = prices.fetch(clients.fetchers(start, now), now)
    splits = prices.merge_splits(published_splits, fetched.splits)
    plan = prices.plan(fetched, published[["close_usd", "sources"]], splits, now, accepted)
    notices = list(plan.notices)
    sources: dict[str, Any] = {}
    sources_before = before.get("sources") if isinstance(before.get("sources"), dict) else {}
    for name in prices.SOURCES:
        if name not in fetched.closes and name not in fetched.failures:
            continue  # not configured
        failed = name in fetched.failures
        earlier = sources_before.get(name)
        failures_before = earlier.get("failures") if isinstance(earlier, dict) else None
        count = (failures_before if type(failures_before) is int else 0) + 1 if failed else 0
        sources[name] = {"ok": not failed, "failures": count}
        if failed:
            sources[name]["error"] = fetched.failures[name]
        if count >= SOURCE_ALERT_AFTER:
            notices.append(
                Notice(
                    f"data:source:{name}:{plan.expected:%Y-%m-%d}",
                    f"{name.capitalize()} has failed on {count} runs in a row: "
                    f"{fetched.failures[name]}",
                )
            )
    try:
        fx: pd.Series | None = clients.usd_per_gbp()
        sources["fred"] = {"ok": True, "latest": f"{fx.index[-1]:%Y-%m-%d}" if len(fx) else None}
    except Exception as error:  # the pound's rate is for display: the run goes on without it
        fx = None
        sources["fred"] = {"ok": False, "error": _describe(error)}
    closes = plan.closes["close_usd"].astype("float64")
    new_prices = price_rows(plan.closes, published, fx)
    new_splits = split_rows(splits, published_splits)
    window = list(closes.index[-prices.RECENT :])

    # 3. your rules and the market's events
    lots = [rules.Lot.from_row(r) for r in db.select("lots", rules.LOT_COLUMNS, order="id.asc")]
    alerts = [
        Alert("rule", c.key, c.text(), c.lot.id)
        for c in rules.crossings(lots, closes, splits, window)
    ]
    if fetched.splits is not None:
        since = window[0] if window else plan.expected
        notices += rules.split_notices(fetched.splits, published_splits, since)
    notices += rules.events(closes, splits, window)

    # 4. the weekly forecast
    adjclose = fetched.adjclose
    latest: risk.Forecast | None = None
    entries: list[dict[str, Any]] = []
    recorded_rows = db.select(
        "ledger", ["decided_on"], order="id.asc", filters={"config": f"eq.{ledger.CONFIG}"}
    )
    if adjclose is not None and plan.as_of is not None:
        try:
            difference = risk.check_reference(model, adjclose)
        except ModelRefused as error:
            notices.append(
                Notice(
                    f"error:model-check:{plan.expected:%Y-%m-%d}",
                    f"The drawdown forecast is withheld: {error}.",
                )
            )
        else:
            decisions = nyse_decisions()
            recent = decisions[decisions <= plan.as_of][-ledger.BACKFILL :]
            coverable = [
                pd.Timestamp(d)
                for d in recent
                if risk.covers(model, d) and d in adjclose.index and d in closes.index
            ]
            if coverable:
                latest = risk.forecast(model, version, adjclose, coverable[-1], difference)
                recorded = [r["decided_on"] for r in recorded_rows]
                for d in ledger.to_record(coverable, recorded, empty=not recorded_rows):
                    made = (
                        latest
                        if d == latest.decided_on
                        else risk.forecast(model, version, adjclose, d, difference)
                    )
                    entries.append(ledger.entry(made, risk.risk(closes.loc[:d], splits)))
    today = to_date(now)
    refit_due = today >= model.next_refit
    if now >= pd.Timestamp(model.next_refit).tz_localize("UTC") + REFIT_GRACE:
        notices.append(
            Notice(
                f"data:refit-due:{model.next_refit:%Y-%m-%d}",
                f"The drawdown model's yearly refit was due on {written(model.next_refit)} and "
                "hasn't happened: forecasts for later weeks wait for it. The research "
                "workflow's scheduled run does it.",
            )
        )
    frequencies: dict[str, Any] | None = None
    if adjclose is not None:
        try:
            found = risk.frequencies(adjclose, clients.bills())
            frequencies = found.to_json() if found is not None else None
            sources["french"] = {"ok": True}
        except Exception as error:  # history for display: the previous run's numbers stand
            sources["french"] = {"ok": False, "error": _describe(error)}
    if frequencies is None:
        frequencies = before.get("frequencies")
    outcomes: dict[str, Any] | None = None
    if adjclose is not None:
        try:
            decided = [to_date(r["decided_on"]) for r in recorded_rows]
            found_outcomes = risk.outcomes(adjclose, decided)
        except Exception as error:  # a bug, not the data: say so, and keep the last run's
            notices.append(
                Notice(
                    f"error:outcomes:{plan.expected:%Y-%m-%d}",
                    f"What followed the past forecasts couldn't be worked out: {_describe(error)}.",
                )
            )
        else:
            outcomes = {f"{d:%Y-%m-%d}": o.to_json() for d, o in sorted(found_outcomes.items())}
    if outcomes is None:
        outcomes = before.get("outcomes")
    now_risk = risk.risk(closes, splits)
    if latest is not None:
        then = risk.risk(closes.loc[: latest.decided_on], splits)
        text = weekly_text(latest, then, frequencies)
        alerts.append(Alert("weekly", f"weekly:{latest.decided_on:%Y-%m-%d}", text))
    alerts += [Alert.of(n) for n in notices]

    lines = [
        f"as of {plan.as_of:%Y-%m-%d}" if plan.as_of is not None else "nothing published yet",
        f"expected {plan.expected:%Y-%m-%d}: {'stale' if plan.stale else 'up to date'}",
        "sources: " + ", ".join(f"{k} {'ok' if v['ok'] else 'failed'}" for k, v in sources.items()),
        f"{len(new_prices)} closes and {len(new_splits)} splits to write, "
        f"{len(entries)} ledger entries, {len(alerts)} alerts considered",
    ]
    if dry_run:
        return [*lines, "dry run: nothing written or sent"]

    # 5. write, send, check
    db.upsert("prices", new_prices, on_conflict="session")
    db.upsert("splits", new_splits, on_conflict="ex_date")
    db.insert("ledger", entries)
    counts = deliver(db, clients.telegram, alerts, now)
    previous = ledger.read_anchor(anchor_path) if anchor_path is not None else None
    hash_at: dict[int, str] = {}
    if previous is not None and previous.entries > 0:
        at = {"id": f"eq.{previous.entries}"}
        rows = db.select("ledger", ["id", "hash"], order="id.asc", filters=at)
        hash_at = {int(r["id"]): str(r["hash"]) for r in rows}
    anchor = ledger.check(db.rpc("ledger_check"), previous, hash_at)

    summary = {
        "expected": f"{plan.expected:%Y-%m-%d}",
        "missing": {f"{t:%Y-%m-%d}": why for t, why in sorted(plan.missing.items())},
        "held": {f"{t:%Y-%m-%d}": why for t, why in sorted(plan.held.items())},
        "sources": sources,
        "risk": now_risk.to_json() if now_risk is not None else None,
        "forecast": latest.to_json() if latest is not None else before.get("forecast"),
        "frequencies": frequencies,
        "outcomes": outcomes,
        "model": {
            "version": version,
            "refit": model.refit,
            "first_forecast": f"{model.first_forecast:%Y-%m-%d}",
            "next_refit": f"{model.next_refit:%Y-%m-%d}",
            "refit_due": refit_due,
        },
        "alerts": counts,
        "ledger": {"entries": anchor.entries, "recorded": len(entries)},
    }
    if plan.stale:
        why = {**plan.missing, **plan.held}.get(plan.expected, "not published yet")
        message = f"Waiting for the close on {written(plan.expected, weekday=True)}: {why}."
    else:
        message = f"Up to date with the close on {written(plan.expected, weekday=True)}."
    status = {
        "id": 1,
        "as_of": f"{plan.as_of:%Y-%m-%d}" if plan.as_of is not None else None,
        "checked_at": now.isoformat(),
        "stale": plan.stale,
        "message": message,
        "summary": _finite(summary),
    }
    db.upsert("status", [status], on_conflict="id")
    if anchor_path is not None:
        ledger.write_anchor(anchor_path, anchor)
    return [
        *lines,
        f"alerts: {counts['sent']} sent, {counts['failed']} not delivered, "
        f"{counts['already_sent']} sent before",
        f"ledger: {anchor.entries} entries, chain intact",
    ]


# --- the command -----------------------------------------------------------------------------


def _now(text: str) -> pd.Timestamp:
    moment = pd.Timestamp(text)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError("give the time with its offset, e.g. 2026-12-15T23:00Z")
    return moment.tz_convert("UTC")


def public(error: BaseException) -> str:
    """What the public log may say about an error."""
    if isinstance(error, SAFE_ERRORS):
        return _describe(error)
    return type(error).__name__


TEST_ALERT = "NVDA tracker: a test alert. The daily job's alerts will reach you here."


def send_test_alert() -> int:
    """Send one message to your Telegram chat and do nothing else: no prices, no database and
    no heartbeat, which would tell healthchecks.io that the job had run."""
    names = f"{config.ENV_TELEGRAM_BOT_TOKEN} and {config.ENV_TELEGRAM_CHAT_ID}"
    try:
        token = setting(config.ENV_TELEGRAM_BOT_TOKEN)
        chat = setting(config.ENV_TELEGRAM_CHAT_ID)
    except ConfigError as error:
        print(f"The test alert wasn't sent: {public(error)}", file=sys.stderr)
        return 1
    if not (token and chat):
        print(f"The test alert wasn't sent: set {names}.", file=sys.stderr)
        return 1
    sent, why = Telegram(token, chat).send(TEST_ALERT)
    if not sent:
        print(f"The test alert wasn't sent: {why}", file=sys.stderr)
        return 1
    print("The test alert was sent: it should be on your phone.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="read and decide, but write nothing")
    parser.add_argument("--now", type=_now, default=None, help="the time to run as (with offset)")
    parser.add_argument(
        "--accept-move",
        type=to_date,
        action="append",
        default=[],
        metavar="DATE",
        help="publish this session's big move even though a split would explain it",
    )
    parser.add_argument("--anchor", type=Path, default=None, help="the ledger anchor's file")
    parser.add_argument(
        "--test-alert",
        action="store_true",
        help="only send a test message to your Telegram chat, to check that alerts reach you",
    )
    args = parser.parse_args(argv)
    if args.test_alert:
        return send_test_alert()
    now = args.now if args.now is not None else pd.Timestamp.now(tz="UTC")

    try:
        heartbeat = Heartbeat(None if args.dry_run else setting(config.ENV_HEALTHCHECK_URL))
    except ConfigError as error:
        print(f"The daily job failed: {public(error)}", file=sys.stderr)
        return 1
    heartbeat.start()
    telegram: Telegram | None = None
    try:
        settings = Settings.from_env()
        if settings.telegram is not None:
            telegram = Telegram(*settings.telegram)
        lines = run(
            Clients.real(settings, None if args.dry_run else telegram),
            now,
            accepted=args.accept_move,
            anchor_path=args.anchor,
            dry_run=args.dry_run,
        )
    except Exception as error:
        print(f"The daily job failed: {public(error)}", file=sys.stderr)
        for frame in traceback.extract_tb(error.__traceback__):
            where = f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}"
            print(f"  at {where}", file=sys.stderr)
        if telegram is not None and not args.dry_run:
            telegram.send(
                f"NVDA tracker: the daily job failed at {now:%Y-%m-%d %H:%M} UTC.\n"
                f"{_describe(error)}"
            )
        heartbeat.fail()
        return 1
    for line in lines:
        print(line)
    heartbeat.success()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
