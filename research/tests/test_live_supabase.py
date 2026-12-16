import json

import pytest
import requests
import responses
from responses import matchers

from nvtrack.http import MASK, HttpClient
from nvtrack.live.supabase import PAGE, USER_AGENT, Supabase, SupabaseError

URL = "http://127.0.0.1:54321"
REST = f"{URL}/rest/v1"
KEY = "sb_secret_" + "a1B2c3D4e5" * 3  # made up, in a secret key's format
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoic2VydmljZV9yb2xlIn0.c2lnbmF0dXJl"  # made up
QUERY = {"select": "session,close_usd", "order": "session.asc", "limit": str(PAGE)}


def db(key: str = KEY) -> Supabase:
    return Supabase(URL + "/", key, HttpClient("nvtrack tests", retries=0))


class Unreachable:
    """An HTTP client whose requests fail the way requests' do, quoting the request."""

    def send(self, method, url, **kwargs):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url} ({kwargs})")


def test_the_url_and_key_are_required():
    with pytest.raises(ValueError):
        Supabase("", KEY)
    with pytest.raises(ValueError):
        Supabase(URL, "")


@responses.activate
def test_select_reads_every_page_with_the_key_in_a_header():
    first = [{"session": str(i)} for i in range(PAGE)]
    filters = {"session": "gte.2026-01-01"}
    responses.get(
        f"{REST}/prices",
        json=first,
        headers={"Content-Range": f"0-{PAGE - 1}/{PAGE + 1}"},
        match=[
            matchers.query_param_matcher({**QUERY, "offset": "0", **filters}),
            matchers.header_matcher({"apikey": KEY, "Prefer": "count=exact"}),
        ],
    )
    responses.get(
        f"{REST}/prices",
        json=[{"session": "last"}],
        headers={"Content-Range": f"{PAGE}-{PAGE}/{PAGE + 1}"},
        match=[matchers.query_param_matcher({**QUERY, "offset": str(PAGE), **filters})],
    )
    rows = db().select("prices", ["session", "close_usd"], order="session.asc", filters=filters)
    assert len(rows) == PAGE + 1 and rows[-1] == {"session": "last"}
    for call in responses.calls:
        assert KEY not in call.request.url
        assert "Authorization" not in call.request.headers


@responses.activate
def test_a_local_stack_s_jwt_also_goes_in_the_authorization_header():
    responses.get(
        f"{REST}/splits",
        json=[],
        headers={"Content-Range": "*/0"},
        match=[matchers.header_matcher({"apikey": JWT, "Authorization": f"Bearer {JWT}"})],
    )
    assert db(JWT).select("splits", ["ex_date", "ratio"], order="ex_date.asc") == []


@responses.activate
def test_the_job_doesn_t_look_like_a_browser_which_supabase_refuses_a_secret_key():
    # every browser's User-Agent starts with "Mozilla/", and a local stack doesn't check
    responses.get(
        f"{REST}/status",
        json=[],
        headers={"Content-Range": "*/0"},
        match=[matchers.header_matcher({"apikey": KEY, "User-Agent": USER_AGENT})],
    )
    assert Supabase(URL, KEY).select("status", ["id"], order="id.asc") == []
    assert "mozilla" not in USER_AGENT.lower()


@pytest.mark.parametrize(
    ("body", "content_range", "reason"),
    [
        ([{"session": "1"}], None, "no row count"),
        ([{"session": "1"}], "0-0/abc", "no row count"),
        ({"session": "1"}, "0-0/1", "other than rows"),
        ([1, 2], "0-1/2", "other than rows"),
        ([], "*/5", "stopped at 0 of 5 rows"),
    ],
)
@responses.activate
def test_select_refuses_an_unexpected_answer(body, content_range, reason):
    headers = {} if content_range is None else {"Content-Range": content_range}
    responses.get(f"{REST}/prices", json=body, headers=headers)
    with pytest.raises(SupabaseError, match=reason):
        db().select("prices", ["session", "close_usd"], order="session.asc")


@responses.activate
def test_upsert_writes_in_chunks_and_merges_duplicates():
    rows = [{"session": str(i), "close_usd": 1.0} for i in range(PAGE + 500)]
    responses.post(
        f"{REST}/prices",
        status=201,
        match=[
            matchers.query_param_matcher({"on_conflict": "session"}),
            matchers.header_matcher({"Prefer": "resolution=merge-duplicates,return=minimal"}),
        ],
    )
    db().upsert("prices", rows, on_conflict="session")
    sizes = [len(json.loads(call.request.body)) for call in responses.calls]
    assert sizes == [PAGE, 500]
    assert json.loads(responses.calls[1].request.body)[-1] == rows[-1]


@responses.activate
def test_insert_asks_for_no_answer():
    responses.post(
        f"{REST}/ledger",
        status=201,
        match=[
            matchers.query_param_matcher({}),
            matchers.header_matcher({"Prefer": "return=minimal"}),
            matchers.json_params_matcher([{"decided_on": "2026-12-11"}]),
        ],
    )
    db().insert("ledger", [{"decided_on": "2026-12-11"}])
    assert len(responses.calls) == 1


@responses.activate
def test_nothing_to_write_sends_nothing():
    db().insert("ledger", [])
    db().upsert("prices", [], on_conflict="session")
    assert len(responses.calls) == 0


def test_rows_of_one_write_need_the_same_columns():
    with pytest.raises(ValueError):
        db().insert("alerts", [{"kind": "rule"}, {"kind": "rule", "lot_id": 1}])


@responses.activate
def test_errors_keep_postgrest_s_code_and_message_but_not_the_row():
    responses.post(
        f"{REST}/alerts",
        status=409,
        json={
            "code": "23505",
            "message": 'duplicate key value violates unique constraint "alerts_delivered_once"',
            "details": "Key (key)=(rule:7:stop_loss:2026-12-15) already exists.",
            "hint": None,
        },
    )
    with pytest.raises(SupabaseError) as caught:
        db().insert("alerts", [{"key": "rule:7:stop_loss:2026-12-15"}])
    assert caught.value.code == "23505"
    assert str(caught.value) == (
        "POST alerts failed (HTTP 409 23505: duplicate key value violates unique constraint "
        '"alerts_delivered_once")'
    )


@responses.activate
def test_data_errors_leave_out_the_message_which_can_quote_a_value():
    responses.post(
        f"{REST}/prices",
        status=400,
        json={"code": "22P02", "message": 'invalid input syntax for type numeric: "12x"'},
    )
    with pytest.raises(SupabaseError) as caught:
        db().upsert("prices", [{"session": "2026-12-15"}], on_conflict="session")
    assert str(caught.value) == "POST prices failed (HTTP 400 22P02)"
    assert caught.value.code == "22P02"


@responses.activate
def test_errors_never_show_the_key():
    responses.get(f"{REST}/lots", status=401, json={"code": "PGRST301", "message": f"no {KEY}"})
    with pytest.raises(SupabaseError) as caught:
        db().select("lots", ["id"], order="id.asc")
    assert str(caught.value) == f"GET lots failed (HTTP 401 PGRST301: no {MASK})"


@responses.activate
def test_an_error_without_a_code_gives_the_status_only():
    responses.get(f"{REST}/lots", status=503, body="<html>Service Unavailable</html>")
    with pytest.raises(SupabaseError) as caught:
        db().select("lots", ["id"], order="id.asc")
    assert str(caught.value) == "GET lots failed (HTTP 503)"
    assert caught.value.code is None


def test_connection_errors_give_the_kind_of_error_only():
    client = Supabase(URL, KEY, Unreachable())
    with pytest.raises(SupabaseError) as caught:
        client.select("lots", ["id"], order="id.asc")
    assert str(caught.value) == "GET lots failed (ConnectionError)"


@responses.activate
def test_rpc_calls_a_database_function():
    answer = {"intact": True, "entries": 2, "head": "ab" * 32}
    responses.post(
        f"{REST}/rpc/ledger_check", json=answer, match=[matchers.json_params_matcher({})]
    )
    assert db().rpc("ledger_check") == answer


@responses.activate
def test_an_answer_that_isn_t_json_is_refused():
    responses.post(f"{REST}/rpc/ledger_check", body="not json")
    with pytest.raises(SupabaseError, match="other than JSON"):
        db().rpc("ledger_check")
