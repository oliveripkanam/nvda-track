"""The daily job end to end, on made-up prices, with the database and Telegram stood in for."""

import dataclasses
import json
import math
from collections.abc import Collection
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nvtrack import config
from nvtrack.config import ConfigError
from nvtrack.connectors.yahoo import ChartData
from nvtrack.features import DISPLAY_FEATURES, P_FEATURES
from nvtrack.live import daily, ledger, prices
from nvtrack.live.ledger import LedgerBroken
from nvtrack.live.model import DisplayModel
from nvtrack.live.prices import Notice
from nvtrack.live.supabase import SupabaseError
from nvtrack.marketcal import UNIT

NOW = pd.Timestamp("2026-12-15T23:30:00Z")  # 18:30 in New York, after Tuesday's close
LATER = NOW + pd.Timedelta(hours=2)  # the evening's second run
NEXT_WEEK = pd.Timestamp("2026-12-22T23:30:00Z")
DAYS = prices.sessions_through(pd.Timestamp("2026-12-31"), pd.Timestamp("2021-01-04"))
ALL = ("tiingo", "yahoo", "alpaca")
NAMES = (*P_FEATURES, *DISPLAY_FEATURES)
REFERENCE = pd.date_range("2026-08-28", periods=8, freq="7D")  # Fridays to 16 Oct 2026
ENV = {
    config.ENV_SUPABASE_URL: "https://abcdefghijklmnopqrst.supabase.co",
    config.ENV_SUPABASE_SECRET_KEY: "sb_secret_" + "a1B2c3D4e5" * 3,
    config.ENV_TIINGO_TOKEN: "0123456789abcdef0123456789abcdef01234567",
    config.ENV_ALPACA_KEY_ID: "PK0123456789ABCDEFGH",
    config.ENV_ALPACA_SECRET_KEY: "abcdefghijklmnopqrstuvwxyz0123456789ABCD",
    config.ENV_TELEGRAM_BOT_TOKEN: "123456789:ABCdefGHIjklMNOpqrSTUvwxYZ012345678",
    config.ENV_TELEGRAM_CHAT_ID: "987654321",
    config.ENV_HEALTHCHECK_URL: "https://hc-ping.com/0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0",
}


def make_level() -> pd.Series:
    """NVDA in today's shares: 1% up and down in turn (up on 15 Dec 2026), a slow wave and a
    small drift, so no move or fall is big enough to report."""
    t = np.arange(len(DAYS))
    anchor = DAYS.get_loc(pd.Timestamp("2026-12-15"))
    sign = np.where((anchor - t) % 2 == 0, 1.0, -1.0)
    moves = 0.0005 + 0.01 * sign + 0.004 * np.sin(t / 5)
    moves[0] = 0.0
    return pd.Series(40.0 * np.exp(np.cumsum(moves)), index=DAYS)


LEVEL = make_level()
SPLIT = pd.Series([10.0], index=pd.DatetimeIndex(["2024-06-10"]).as_unit(UNIT))
TRADED = prices.as_traded(LEVEL, SPLIT)  # what Tiingo and Alpaca send: 10x before the split
FX = pd.Series(1.25, index=DAYS[DAYS <= "2026-12-11"], name="usd_per_gbp")
BILLS = pd.Series(0.003, index=pd.date_range("2020-01-01", "2026-10-01", freq="MS").as_unit(UNIT))


# --- stand-ins -------------------------------------------------------------------------------


class FakeDB:
    """The tables and the function the daily job uses, kept in memory and passed through JSON
    as PostgREST would, with the migration's main rules."""

    def __init__(self) -> None:
        self.tables: dict[str, list[dict]] = {
            name: [] for name in ("prices", "splits", "status", "lots", "ledger", "alerts")
        }
        self.now = NOW
        self.writes: list[tuple[str, int]] = []

    def select(self, table, columns, *, order, filters=None):
        column, direction = order.split(".")
        conditions = (filters or {}).items()
        rows = [r for r in self.tables[table] if all(_match(r[k], c) for k, c in conditions)]
        rows.sort(key=lambda r: r[column], reverse=direction == "desc")
        return json.loads(json.dumps([{c: r[c] for c in columns} for r in rows]))

    def upsert(self, table, rows, *, on_conflict):
        rows = json.loads(json.dumps(list(rows), allow_nan=False))
        if not rows:
            return
        self.writes.append((table, len(rows)))
        merged = {r[on_conflict]: r for r in self.tables[table]}
        for row in rows:
            _check(table, row)
            merged.setdefault(row[on_conflict], {}).update(row)
        self.tables[table] = list(merged.values())

    def insert(self, table, rows):
        rows = json.loads(json.dumps(list(rows), allow_nan=False))
        if not rows:
            return
        self.writes.append((table, len(rows)))
        for row in rows:
            _check(table, row)
            if table == "ledger":
                self._chain(row)
            else:
                self._log(row)

    def _chain(self, row):
        entries = self.tables["ledger"]
        decision = (row["decided_on"], row["config"])
        if any((e["decided_on"], e["config"]) == decision for e in entries):
            raise SupabaseError("POST ledger failed (HTTP 409 23505)", "23505")
        entry = {
            **row,
            "id": len(entries) + 1,
            "recorded_at": self.now.isoformat(),
            "prev_hash": entries[-1]["hash"] if entries else ledger.GENESIS,
        }
        entries.append({**entry, "hash": entry_hash(entry)})

    def _log(self, row):
        alerts = self.tables["alerts"]
        if row["delivered"] and any(a["delivered"] and a["key"] == row["key"] for a in alerts):
            raise SupabaseError("POST alerts failed (HTTP 409 23505)", "23505")
        alerts.append({**row, "id": len(alerts) + 1, "sent_at": self.now.isoformat()})

    def rpc(self, name, args=None):
        assert name == "ledger_check" and not args
        entries, head, intact = 0, ledger.GENESIS, True
        for entry in self.tables["ledger"]:
            good = entry["id"] == entries + 1 and entry["prev_hash"] == head
            if not (good and entry["hash"] == entry_hash(entry)):
                intact = False
                break
            entries, head = entries + 1, entry["hash"]
        return [{"entries": entries, "intact": intact, "head": head}]

    def alert_keys(self) -> list[str]:
        return [a["key"] for a in self.tables["alerts"]]


def _match(value, condition: str) -> bool:
    operator, _, operand = condition.partition(".")
    if operator == "eq":
        return str(value) == operand
    assert operator == "gte"
    return pd.Timestamp(value) >= pd.Timestamp(operand)


def _check(table: str, row: dict) -> None:
    """The migration's checks that the job's rows could break."""
    if table == "prices":
        assert row["close_usd"] > 0 and len(row["sources"]) >= 2
        assert row["usd_per_gbp"] is None or row["usd_per_gbp"] > 0
    elif table == "splits":
        assert row["ratio"] > 0
    elif table == "status":
        assert row["id"] == 1 and isinstance(row["summary"], dict)
    elif table == "ledger":
        assert row["target_pct"] is None and row["position_pct"] is None
        assert ledger._is_hash(row["inputs_sha256"]) and isinstance(row["details"], dict)
    else:
        assert table == "alerts" and row["kind"] in daily.KINDS
        assert 1 <= len(row["key"]) <= 200 and len(row["message"]) <= 4096


def entry_hash(entry: dict) -> str:
    return ledger.sha256(ledger.canonical({k: v for k, v in entry.items() if k != "hash"}))


class FakeTelegram:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.sent: list[str] = []

    def send(self, text: str) -> tuple[bool, str]:
        if not self.ok:
            return False, "HTTP 502"
        self.sent.append(text)
        return True, ""


def yahoo_chart(failing: Collection[str]) -> ChartData:
    if "yahoo" in failing:
        raise RuntimeError("Yahoo is down")
    level = LEVEL.to_numpy()
    bars = pd.DataFrame({"date": DAYS, "close": level, "adjclose": level})
    splits = pd.DataFrame({"date": SPLIT.index, "numerator": [10.0], "denominator": [1.0]})
    return ChartData(bars, pd.DataFrame(), splits)


def keyed_closes(name: str, start: pd.Timestamp, failing: Collection[str]) -> pd.Series:
    if name in failing:
        raise RuntimeError(f"{name.capitalize()} is down")
    return TRADED[TRADED.index >= start]


def clients(db: FakeDB, telegram, failing: Collection[str] = ()) -> daily.Clients:
    def fetchers(start, now):
        return {
            "yahoo": partial(yahoo_chart, failing),
            "tiingo": partial(keyed_closes, "tiingo", start, failing),
            "alpaca": partial(keyed_closes, "alpaca", start, failing),
        }

    return daily.Clients(db, telegram, fetchers, lambda: FX, lambda: BILLS)


def write_model(path: Path, *, next_refit: str = "2027-01-08", shift: float = 0.0) -> Path:
    """A drawdown model on the 12 features, with NVDA's saved forecasts from these prices."""
    k = len(NAMES)
    model = DisplayModel(
        target="y_dd",
        lam=0.001,
        features=NAMES,
        mean=np.zeros(k),
        sd=np.full(k, 0.5),
        usable=np.ones(k, dtype=bool),
        clip=5.0,
        intercept=-1.5,
        coef=np.linspace(-0.4, 0.4, k),
        first_forecast=pd.Timestamp("2026-01-09"),
        next_refit=pd.Timestamp(next_refit),
        training_rows=1000,
        refit=97,
        reference={},
    )
    saved = {t: model.nvda_probability(LEVEL, t) + shift for t in REFERENCE}
    model = dataclasses.replace(model, reference=saved)
    path.write_text(json.dumps(model.to_json(), allow_nan=False), encoding="utf-8")
    return path


def lot_row(**changes) -> dict:
    """A lot bought in June whose 10% take-profit level the close on 15 Dec crosses."""
    middle = (LEVEL[pd.Timestamp("2026-12-14")] + LEVEL[pd.Timestamp("2026-12-15")]) / 2
    return {
        "id": 1,
        "account": "isa",
        "bought_on": "2026-06-01",
        "shares": 10,
        "price_usd": round(middle / 1.1, 6),
        "stop_loss_pct": None,
        "trailing_stop_pct": None,
        "take_profit_pct": 10,
        "sold_on": None,
        "created_at": "2026-12-15T15:00:00+00:00",  # that morning
        **changes,
    }


@dataclasses.dataclass
class Job:
    db: FakeDB
    telegram: FakeTelegram | None
    model: Path
    anchor: Path

    def run(self, now: pd.Timestamp = NOW, **options) -> list[str]:
        self.db.now = now
        failing = options.pop("failing", ())
        found = clients(self.db, self.telegram, failing)
        return daily.run(found, now, model_path=self.model, anchor_path=self.anchor, **options)


@pytest.fixture
def job(tmp_path) -> Job:
    db = FakeDB()
    db.tables["lots"].append(lot_row())
    return Job(db, FakeTelegram(), write_model(tmp_path / "model.json"), tmp_path / "anchor.json")


def test_the_made_up_prices():
    assert LEVEL[pd.Timestamp("2026-12-15")] > LEVEL[pd.Timestamp("2026-12-14")]
    level = LEVEL[LEVEL.index <= "2026-12-22"]
    assert (level / level.cummax()).min() > 0.9  # no fall from a high to report
    friday = pd.Timestamp("2024-06-07")  # the last session before the split
    assert TRADED[friday] == pytest.approx(10 * LEVEL[friday])


# --- the job's runs --------------------------------------------------------------------------


def test_an_evening_then_a_quiet_second_run_then_the_next_week(job):
    sessions = len(DAYS[DAYS <= "2026-12-15"])
    assert job.run() == [
        "as of 2026-12-15",
        "expected 2026-12-15: up to date",
        "sources: tiingo ok, yahoo ok, alpaca ok, fred ok, french ok",
        f"{sessions} closes and 1 splits to write, 1 ledger entries, 2 alerts considered",
        "alerts: 2 sent, 0 not delivered, 0 sent before",
        "ledger: 1 entries, chain intact",
    ]
    db = job.db
    assert db.alert_keys() == ["rule:1:take_profit:2026-12-15", "weekly:2026-12-11"]
    assert all(a["delivered"] for a in db.tables["alerts"])
    assert job.telegram.sent[0].startswith(
        "NVDA: the take-profit level on your lot 1 was crossed at the close on Tue 15 Dec 2026."
    )
    assert job.telegram.sent[1].startswith("NVDA, the week to Fri 11 Dec 2026.\n")
    assert job.telegram.sent[1].endswith(daily.rules.NOT_A_SIGNAL)
    entries = db.tables["ledger"]
    assert [(e["decided_on"], e["config"]) for e in entries] == [("2026-12-11", "no-edge")]

    closes = {r["session"]: r for r in db.tables["prices"]}
    assert len(closes) == sessions and min(closes) == "2021-01-04" and max(closes) == "2026-12-15"
    assert closes["2024-06-07"]["close_usd"] == pytest.approx(TRADED[pd.Timestamp("2024-06-07")])
    assert closes["2026-12-11"]["sources"] == list(ALL)
    assert closes["2026-12-11"]["usd_per_gbp"] == 1.25
    assert closes["2026-12-14"]["usd_per_gbp"] is None  # FRED hasn't published it yet
    assert db.tables["splits"] == [{"ex_date": "2024-06-10", "ratio": 10.0}]

    status = db.tables["status"][0]
    assert (status["as_of"], status["stale"]) == ("2026-12-15", False)
    assert status["message"] == "Up to date with the close on Tue 15 Dec 2026."
    summary = status["summary"]
    assert summary["ledger"] == {"entries": 1, "recorded": 1}
    assert summary["forecast"]["decided_on"] == "2026-12-11"
    assert summary["forecast"]["p_dd"] == db.tables["ledger"][0]["details"]["p_dd"]
    assert summary["model"]["refit_due"] is False and summary["frequencies"]["weeks"] > 100
    assert summary["risk"]["session"] == "2026-12-15"
    assert summary["outcomes"] == {}  # 11 Dec's forecast has 13 weeks to run
    assert json.loads(job.anchor.read_text(encoding="utf-8"))["entries"] == 1

    second = job.run(LATER)
    assert second[3] == "0 closes and 0 splits to write, 0 ledger entries, 2 alerts considered"
    assert second[4] == "alerts: 0 sent, 0 not delivered, 2 sent before"
    assert len(job.telegram.sent) == 2 and len(db.tables["alerts"]) == 2
    assert [w for w in db.writes if w[0] != "status"] == [
        ("prices", sessions),
        ("splits", 1),
        ("ledger", 1),
        ("alerts", 1),
        ("alerts", 1),
    ]

    db.tables["lots"][0]["sold_on"] = "2026-12-16"  # sold: its rules are no longer checked
    week = job.run(NEXT_WEEK)
    assert week[3] == "5 closes and 0 splits to write, 1 ledger entries, 1 alerts considered"
    assert db.alert_keys()[2:] == ["weekly:2026-12-18"]
    assert [e["decided_on"] for e in db.tables["ledger"]] == ["2026-12-11", "2026-12-18"]
    assert json.loads(job.anchor.read_text(encoding="utf-8"))["entries"] == 2
    assert db.tables["status"][0]["as_of"] == "2026-12-22"


def test_a_dry_run_reads_and_decides_but_writes_and_sends_nothing(job):
    lines = job.run(dry_run=True)
    assert lines[0] == "as of 2026-12-15" and lines[-1] == "dry run: nothing written or sent"
    assert job.db.writes == [] and job.telegram.sent == [] and not job.anchor.exists()


def past_forecast(decided_on: str) -> dict:
    """A ledger entry from an earlier week, as the daily job wrote it then."""
    return {
        "decided_on": decided_on,
        "config": ledger.CONFIG,
        "model_version": "y_dd-r97-000000000000",
        "target_pct": None,
        "position_pct": None,
        "inputs_sha256": "0" * 64,
        "details": {"p_dd": 0.2},
    }


def test_each_past_forecast_gets_what_followed_once_its_13_weeks_are_over(job):
    job.db.insert("ledger", [past_forecast("2026-08-21"), past_forecast("2026-09-18")])
    job.run()
    outcomes = job.db.tables["status"][0]["summary"]["outcomes"]
    # the made-up closes never fall 20%; 21 Aug's 13 weeks end at 20 Nov's trade, on Monday
    # 23 Nov, and 18 Sep's run past 15 Dec
    assert outcomes == {"2026-08-21": {"fell": False, "ends": "2026-11-23"}}
    job.run(LATER, failing={"yahoo"})  # without Yahoo's closes, the last run's outcomes stand
    assert job.db.tables["status"][0]["summary"]["outcomes"] == outcomes


def test_an_undelivered_alert_is_logged_once_and_sent_on_a_later_run(job):
    job.telegram.ok = False
    assert job.run()[4] == "alerts: 0 sent, 2 not delivered, 0 sent before"
    job.run(LATER)
    logged = [(a["key"], a["delivered"]) for a in job.db.tables["alerts"]]
    assert logged == [("rule:1:take_profit:2026-12-15", False), ("weekly:2026-12-11", False)]
    job.telegram.ok = True
    third = job.run(LATER + pd.Timedelta(hours=1))
    assert third[4] == "alerts: 2 sent, 0 not delivered, 0 sent before"
    assert [a["delivered"] for a in job.db.tables["alerts"]] == [False, False, True, True]


def test_without_telegram_each_alert_is_logged_once_undelivered(job):
    job.telegram = None
    job.run()
    job.run(LATER)
    assert [a["delivered"] for a in job.db.tables["alerts"]] == [False, False]


def test_a_source_that_fails_twice_in_a_row_raises_an_alert(job):
    assert job.run(failing={"tiingo"})[2].startswith("sources: tiingo failed, yahoo ok, alpaca ok")
    tiingo = job.db.tables["status"][0]["summary"]["sources"]["tiingo"]
    assert tiingo == {"ok": False, "failures": 1, "error": "RuntimeError: Tiingo is down"}
    assert job.db.tables["prices"][-1]["sources"] == ["yahoo", "alpaca"]
    assert not [k for k in job.db.alert_keys() if k.startswith("data:")]
    job.run(LATER, failing={"tiingo"})
    assert "data:source:tiingo:2026-12-15" in job.db.alert_keys()
    job.run(LATER + pd.Timedelta(hours=1))
    sources = job.db.tables["status"][0]["summary"]["sources"]
    assert sources["tiingo"] == {"ok": True, "failures": 0}


def test_without_yahoo_the_closes_go_on_and_the_forecast_waits(job):
    lines = job.run(failing={"yahoo"})
    assert lines[0] == "as of 2026-12-15" and "yahoo failed" in lines[2]
    assert job.db.alert_keys() == ["rule:1:take_profit:2026-12-15"]
    assert job.db.tables["ledger"] == [] and job.db.tables["splits"] == []
    assert job.db.tables["prices"][-1]["sources"] == ["tiingo", "alpaca"]


def test_a_model_that_doesn_t_reproduce_its_forecasts_is_withheld(job, tmp_path):
    job.model = write_model(tmp_path / "shifted.json", shift=1e-3)
    job.run()
    assert job.db.alert_keys() == ["rule:1:take_profit:2026-12-15", "error:model-check:2026-12-15"]
    assert job.db.tables["ledger"] == []
    message = job.db.tables["alerts"][1]["message"]
    assert message.startswith("The drawdown forecast is withheld: today's data give NVDA")


def test_a_late_refit_is_reported_and_only_its_weeks_are_forecast(job, tmp_path):
    job.model = write_model(tmp_path / "old.json", next_refit="2026-12-04")
    job.run()
    expected = ["rule:1:take_profit:2026-12-15", "weekly:2026-11-27", "data:refit-due:2026-12-04"]
    assert job.db.alert_keys() == expected
    assert [e["decided_on"] for e in job.db.tables["ledger"]] == ["2026-11-27"]
    assert job.db.tables["status"][0]["summary"]["model"]["refit_due"] is True


def test_a_changed_entry_stops_the_job(job):
    job.run()
    entry = job.db.tables["ledger"][0]
    entry["details"]["p_dd"] = 0.5
    with pytest.raises(LedgerBroken, match="breaks after entry 0"):
        job.run(LATER)


def test_a_rewritten_chain_stops_the_job(job):
    job.run()
    entry = job.db.tables["ledger"][0]
    entry["details"]["p_dd"] = 0.5
    entry["hash"] = entry_hash(entry)
    with pytest.raises(LedgerBroken, match="isn't the one anchored"):
        job.run(LATER)


def test_a_deleted_ledger_stops_the_job(job):
    job.run()
    job.db.tables["ledger"].clear()
    with pytest.raises(LedgerBroken):
        job.run(LATER)


def test_the_time_must_have_its_zone(job):
    with pytest.raises(ValueError, match="timezone"):
        job.run(pd.Timestamp("2026-12-15 23:30"))


# --- the pieces ------------------------------------------------------------------------------


def test_the_keyed_sources_resend_the_last_40_sessions():
    assert daily.fetch_start(pd.DatetimeIndex([])) == prices.FIRST_SESSION
    days = prices.sessions_through(pd.Timestamp("2026-12-15"))
    assert daily.fetch_start(days[-5:]) == days[-40]


def test_a_known_pound_rate_is_never_removed():
    days = DAYS[(DAYS >= "2026-12-14") & (DAYS <= "2026-12-15")]
    published = pd.DataFrame(
        {"close_usd": [100.0, 101.0], "sources": [ALL, ALL], "usd_per_gbp": [1.25, math.nan]},
        index=days,
    )
    closes = published[["close_usd", "sources"]]
    assert daily.price_rows(closes, published, None) == []
    assert daily.price_rows(closes, published, pd.Series([1.25], index=days[:1])) == []
    assert daily.price_rows(closes, published, pd.Series([1.26, 1.27], index=days)) == [
        {"session": "2026-12-14", "close_usd": 100.0, "usd_per_gbp": 1.26, "sources": list(ALL)},
        {"session": "2026-12-15", "close_usd": 101.0, "usd_per_gbp": 1.27, "sources": list(ALL)},
    ]


def test_every_notice_has_an_alert_kind():
    notice = Notice("data:stale:2026-12-15", "late")
    assert daily.Alert.of(notice) == daily.Alert("data", "data:stale:2026-12-15", "late")
    with pytest.raises(ValueError):
        daily.Alert.of(Notice("news:2026-12-15", "?"))


def test_the_public_log_names_unexpected_errors_by_type_only():
    assert daily.public(KeyError("price_usd")) == "KeyError"
    assert daily.public(ConfigError("Set X.")) == "ConfigError: Set X."
    assert daily.public(LedgerBroken("entry 3 isn't the one anchored")).startswith("LedgerBroken")


@pytest.fixture
def env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)

    def use(*names: str) -> None:
        for name in names:
            monkeypatch.setenv(name, ENV[name])

    return use


def test_the_settings_need_supabase_and_a_second_price_source(env):
    with pytest.raises(ConfigError, match="Supabase"):
        daily.Settings.from_env()
    env(config.ENV_SUPABASE_URL, config.ENV_SUPABASE_SECRET_KEY)
    with pytest.raises(ConfigError, match="Tiingo token or Alpaca's keys"):
        daily.Settings.from_env()
    env(config.ENV_ALPACA_KEY_ID)
    with pytest.raises(ConfigError, match="both of Alpaca's keys"):
        daily.Settings.from_env()
    env(config.ENV_ALPACA_SECRET_KEY, config.ENV_TELEGRAM_BOT_TOKEN)
    with pytest.raises(ConfigError, match="Telegram"):
        daily.Settings.from_env()
    env(config.ENV_TELEGRAM_CHAT_ID)
    found = daily.Settings.from_env()
    assert found.tiingo is None
    assert found.alpaca == (ENV[config.ENV_ALPACA_KEY_ID], ENV[config.ENV_ALPACA_SECRET_KEY])
    assert found.telegram == (ENV[config.ENV_TELEGRAM_BOT_TOKEN], "987654321")
    env(config.ENV_TIINGO_TOKEN)
    assert daily.Settings.from_env().tiingo == ENV[config.ENV_TIINGO_TOKEN]


def test_a_failed_start_says_why_without_quoting_secrets(env, monkeypatch, capsys):
    env(config.ENV_SUPABASE_URL, config.ENV_SUPABASE_SECRET_KEY)
    leaked = "Token " + ENV[config.ENV_TIINGO_TOKEN]  # pasted with its prefix
    monkeypatch.setenv(config.ENV_TIINGO_TOKEN, leaked)
    assert daily.main(["--now", "2026-12-15T23:30Z"]) == 1
    err = capsys.readouterr().err
    assert err.startswith(
        "The daily job failed: ConfigError: NVTRACK_TIINGO_TOKEN doesn't look right"
    )
    assert ENV[config.ENV_TIINGO_TOKEN] not in err
    assert ENV[config.ENV_SUPABASE_SECRET_KEY] not in err
    assert "  at daily.py:" in err


def test_the_time_given_needs_its_offset(env):
    with pytest.raises(SystemExit):
        daily.main(["--dry-run", "--now", "2026-12-15T23:30"])


def test_a_test_alert_sends_one_message_and_nothing_else(env, monkeypatch, capsys):
    env(config.ENV_TELEGRAM_BOT_TOKEN, config.ENV_TELEGRAM_CHAT_ID, config.ENV_HEALTHCHECK_URL)
    telegram = FakeTelegram()
    made = []

    def make(token: str, chat: str) -> FakeTelegram:
        made.append((token, chat))
        return telegram

    monkeypatch.setattr(daily, "Telegram", make)
    monkeypatch.setattr(daily, "Heartbeat", None)  # a ping would say the job had run
    assert daily.main(["--test-alert"]) == 0
    assert made == [(ENV[config.ENV_TELEGRAM_BOT_TOKEN], "987654321")]
    assert telegram.sent == [daily.TEST_ALERT]
    assert capsys.readouterr().out == "The test alert was sent: it should be on your phone.\n"


def test_a_test_alert_says_why_it_was_not_sent(env, monkeypatch, capsys):
    env(config.ENV_TELEGRAM_BOT_TOKEN, config.ENV_TELEGRAM_CHAT_ID)
    monkeypatch.setattr(daily, "Telegram", lambda token, chat: FakeTelegram(ok=False))
    assert daily.main(["--test-alert"]) == 1
    assert capsys.readouterr().err == "The test alert wasn't sent: HTTP 502\n"


def test_a_test_alert_needs_both_telegram_settings_without_quoting_them(env, monkeypatch, capsys):
    env(config.ENV_TELEGRAM_CHAT_ID)
    assert daily.main(["--test-alert"]) == 1
    assert "set NVTRACK_TELEGRAM_BOT_TOKEN and NVTRACK_TELEGRAM_CHAT_ID." in capsys.readouterr().err
    monkeypatch.setenv(config.ENV_TELEGRAM_BOT_TOKEN, "bot" + ENV[config.ENV_TELEGRAM_BOT_TOKEN])
    assert daily.main(["--test-alert"]) == 1
    err = capsys.readouterr().err
    assert "ConfigError: NVTRACK_TELEGRAM_BOT_TOKEN doesn't look right" in err
    assert ENV[config.ENV_TELEGRAM_BOT_TOKEN] not in err
