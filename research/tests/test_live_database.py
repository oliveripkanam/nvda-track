"""The daily job against a real copy of the website's database, reached as in production:
through Supabase's REST API with a secret key, so the migration's privileges, triggers and
checks all apply (supabase/migrations). CI's database job starts a local Supabase and runs
this with ``pytest -m database``; anywhere else it is skipped.

The prices, the model, the lot and Telegram are test_live_daily's made-up ones, and so are the
results: the stand-in database there has to behave as the real one does."""

import json
import os
import subprocess

import pandas as pd
import pytest
import test_live_daily as made_up

from nvtrack.http import HttpClient
from nvtrack.live import daily
from nvtrack.live.supabase import Supabase, SupabaseError

pytestmark = pytest.mark.database

URL = os.environ.get("NVTRACK_TEST_SUPABASE_URL", "")
KEY = os.environ.get("NVTRACK_TEST_SUPABASE_SECRET_KEY", "")
DB_URL = os.environ.get("NVTRACK_TEST_DB_URL", "")  # Postgres itself, as its owner
MEMBER = "00000000-0000-4000-8000-0000000000aa"


def psql(sql: str) -> None:
    """Runs ``sql`` as the database's owner, for what you would do on the website."""
    command = ["psql", DB_URL, "--quiet", "--no-psqlrc", "-v", "ON_ERROR_STOP=1", "-c", sql]
    subprocess.run(command, check=True, timeout=60)


@pytest.fixture
def database() -> Supabase:
    if not (URL and KEY and DB_URL):
        if os.environ.get("GITHUB_ACTIONS") == "true":  # CI's database job must run these
            pytest.fail("the local Supabase's NVTRACK_TEST_* settings are missing")
        pytest.skip("needs a local Supabase: CI's database job sets NVTRACK_TEST_*")
    return Supabase(URL, KEY, HttpClient("nvtrack tests", retries=0))


def test_an_evening_then_a_quiet_second_run_then_the_next_week(database, tmp_path):
    lot = made_up.lot_row()
    psql(
        f"insert into auth.users (id, email) values ('{MEMBER}', 'member@example.com');\n"
        "insert into public.lots (id, user_id, account, bought_on, shares, price_usd, "
        "take_profit_pct, created_at) overriding system value values ("
        f"{lot['id']}, '{MEMBER}', '{lot['account']}', '{lot['bought_on']}', {lot['shares']}, "
        f"{lot['price_usd']}, {lot['take_profit_pct']}, '{lot['created_at']}');"
    )
    telegram = made_up.FakeTelegram()
    model = made_up.write_model(tmp_path / "model.json")
    anchor = tmp_path / "anchor.json"

    def run(now: pd.Timestamp) -> list[str]:
        found = made_up.clients(database, telegram)
        return daily.run(found, now, model_path=model, anchor_path=anchor)

    def rows(table: str, columns: str, order: str) -> list[dict]:
        return database.select(table, columns.split(","), order=order)

    def anchored() -> dict:
        return json.loads(anchor.read_text(encoding="utf-8"))

    sessions = len(made_up.DAYS[made_up.DAYS <= "2026-12-15"])
    assert run(made_up.NOW) == [
        "as of 2026-12-15",
        "expected 2026-12-15: up to date",
        "sources: tiingo ok, yahoo ok, alpaca ok, fred ok, french ok",
        f"{sessions} closes and 1 splits to write, 1 ledger entries, 2 alerts considered",
        "alerts: 2 sent, 0 not delivered, 0 sent before",
        "ledger: 1 entries, chain intact",
    ]
    prices = rows("prices", "session,close_usd,usd_per_gbp,sources", "session.asc")
    closes = {r["session"]: r for r in prices}
    assert len(closes) == sessions > 1000  # more than one page of the REST API's
    assert min(closes) == "2021-01-04" and max(closes) == "2026-12-15"
    friday = pd.Timestamp("2024-06-07")  # the last session before the split
    assert closes["2024-06-07"]["close_usd"] == pytest.approx(made_up.TRADED[friday])
    assert closes["2026-12-11"]["sources"] == list(made_up.ALL)
    assert closes["2026-12-11"]["usd_per_gbp"] == 1.25
    assert closes["2026-12-14"]["usd_per_gbp"] is None
    splits = rows("splits", "ex_date,ratio", "ex_date.asc")
    assert splits == [{"ex_date": "2024-06-10", "ratio": 10}]

    [status] = rows("status", "as_of,stale,message,summary", "id.asc")
    assert (status["as_of"], status["stale"]) == ("2026-12-15", False)
    assert status["message"] == "Up to date with the close on Tue 15 Dec 2026."
    assert status["summary"]["ledger"] == {"entries": 1, "recorded": 1}
    assert status["summary"]["outcomes"] == {}

    # the database numbers the entry and chains it to the start
    [entry] = rows("ledger", "id,decided_on,config,prev_hash,hash,details", "id.asc")
    assert (entry["id"], entry["decided_on"], entry["config"]) == (1, "2026-12-11", "no-edge")
    assert entry["prev_hash"] == "0" * 64
    assert status["summary"]["forecast"]["p_dd"] == entry["details"]["p_dd"]
    assert anchored() == {"entries": 1, "head": entry["hash"]}

    assert rows("alerts", "kind,key,lot_id,delivered", "id.asc") == [
        {"kind": "rule", "key": "rule:1:take_profit:2026-12-15", "lot_id": 1, "delivered": True},
        {"kind": "weekly", "key": "weekly:2026-12-11", "lot_id": None, "delivered": True},
    ]
    assert telegram.sent[0].startswith(
        "NVDA: the take-profit level on your lot 1 was crossed at the close on Tue 15 Dec 2026."
    )

    second = run(made_up.LATER)
    assert second[3] == "0 closes and 0 splits to write, 0 ledger entries, 2 alerts considered"
    assert second[4] == "alerts: 0 sent, 0 not delivered, 2 sent before"
    assert len(telegram.sent) == 2 and len(rows("alerts", "id", "id.asc")) == 2

    psql("update public.lots set sold_on = '2026-12-16', sold_price_usd = 100 where id = 1")
    week = run(made_up.NEXT_WEEK)
    assert week[3] == "5 closes and 0 splits to write, 1 ledger entries, 1 alerts considered"
    assert [a["key"] for a in rows("alerts", "key", "id.asc")][2:] == ["weekly:2026-12-18"]
    entries = rows("ledger", "decided_on,hash", "id.asc")
    assert [e["decided_on"] for e in entries] == ["2026-12-11", "2026-12-18"]
    head = entries[-1]["hash"]
    assert database.rpc("ledger_check") == [{"entries": 2, "intact": True, "head": head}]
    assert anchored() == {"entries": 2, "head": head}
    assert rows("status", "as_of", "id.asc") == [{"as_of": "2026-12-22"}]


def test_the_secret_key_cannot_change_your_lots(database):
    lot = {"bought_on": "2026-06-01", "shares": 1, "price_usd": 100}
    with pytest.raises(SupabaseError) as refused:
        database.insert("lots", [lot])
    assert refused.value.code == "42501"  # permission denied
