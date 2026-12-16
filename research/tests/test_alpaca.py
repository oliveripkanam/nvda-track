import pandas as pd
import pytest
import requests
import responses
from responses import matchers

from nvtrack.connectors import alpaca
from nvtrack.http import MASK, HttpClient

KEY_ID = "PK0123456789ABCDEFGH"  # made up, in the keys' formats
SECRET = "abcdefghijklmnopqrstuvwxyz0123456789ABCD"
QUERY = {
    "symbols": "NVDA",
    "timeframe": "1Day",
    "start": "2026-12-01",
    "adjustment": "raw",
    "feed": "sip",
    "limit": "10000",
    "sort": "asc",
}


def bar(day: str, close: float) -> dict:
    """A daily bar as Alpaca sends it: stamped at midnight New York time, in UTC."""
    start = pd.Timestamp(day, tz="America/New_York").tz_convert("UTC")
    stamp = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"t": stamp, "o": close, "h": close, "l": close, "c": close, "v": 1000, "n": 10}


def page(*bars: dict, token: str | None = None) -> dict:
    return {"bars": {"NVDA": list(bars)}, "next_page_token": token}


def client() -> alpaca.AlpacaClient:
    return alpaca.AlpacaClient(KEY_ID, SECRET, HttpClient("nvtrack tests", retries=0))


def test_bars_are_dated_by_their_new_york_day_in_winter_and_summer():
    closes, token = alpaca.parse_bars(
        page(bar("2026-07-01", 150.0), bar("2026-12-14", 176.5)), "NVDA"
    )
    assert page(bar("2026-07-01", 1.0))["bars"]["NVDA"][0]["t"] == "2026-07-01T04:00:00Z"
    assert page(bar("2026-12-14", 1.0))["bars"]["NVDA"][0]["t"] == "2026-12-14T05:00:00Z"
    assert list(closes.index) == list(pd.to_datetime(["2026-07-01", "2026-12-14"]))
    assert closes.tolist() == [150.0, 176.5]
    assert token is None


def test_no_bars_is_an_empty_page():
    closes, token = alpaca.parse_bars({"bars": {}, "next_page_token": None}, "NVDA")
    assert closes.empty and token is None
    closes, _ = alpaca.parse_bars({"bars": None}, "NVDA")
    assert closes.empty


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "an", "object"],
        {"bars": ["not", "an", "object"]},
        {"bars": {"NVDA": {"t": "2026-12-14T05:00:00Z"}}},
        page({"t": "2026-12-14T14:30:00Z", "c": 176.5}),
        page({"t": "2026-12-14", "c": 176.5}),
        page({"t": 1765688400, "c": 176.5}),
        page({"t": "2026-12-14T05:00:00Z", "c": "176.5"}),
        page(bar("2026-12-14", 176.5), token=""),
    ],
)
def test_parse_refuses_anything_unexpected(payload):
    with pytest.raises(alpaca.AlpacaError):
        alpaca.parse_bars(payload, "NVDA")


@responses.activate
def test_the_client_reads_every_page_of_raw_consolidated_bars():
    keys = {"APCA-API-KEY-ID": KEY_ID, "APCA-API-SECRET-KEY": SECRET}
    responses.get(
        alpaca.BARS_URL,
        json=page(bar("2026-12-01", 170.0), token="next"),
        match=[matchers.query_param_matcher(QUERY), matchers.header_matcher(keys)],
    )
    responses.get(
        alpaca.BARS_URL,
        json=page(bar("2026-12-02", 171.0)),
        match=[matchers.query_param_matcher({**QUERY, "page_token": "next"})],
    )
    closes = client().closes("NVDA", "2026-12-01")
    assert closes.tolist() == [170.0, 171.0]
    assert all(KEY_ID not in c.request.url and SECRET not in c.request.url for c in responses.calls)


@responses.activate
def test_a_session_on_two_pages_is_refused():
    responses.get(
        alpaca.BARS_URL,
        json=page(bar("2026-12-01", 170.0), token="next"),
        match=[matchers.query_param_matcher(QUERY)],
    )
    responses.get(
        alpaca.BARS_URL,
        json=page(bar("2026-12-01", 170.0)),
        match=[matchers.query_param_matcher({**QUERY, "page_token": "next"})],
    )
    with pytest.raises(alpaca.AlpacaError, match="repeat"):
        client().closes("NVDA", "2026-12-01")


@responses.activate
def test_errors_give_alpaca_s_reason_but_never_the_keys():
    responses.get(alpaca.BARS_URL, status=403, json={"message": f"forbidden for {KEY_ID}"})
    with pytest.raises(alpaca.AlpacaError) as caught:
        client().closes("NVDA", "2026-12-01")
    message = str(caught.value)
    assert "HTTP 403" in message and "forbidden" in message
    assert KEY_ID not in message and SECRET not in message


class Unreachable:
    def get(self, url, params=None, headers=None):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url} ({headers})")


def test_connection_errors_never_show_the_keys():
    with pytest.raises(alpaca.AlpacaError) as caught:
        alpaca.AlpacaClient(KEY_ID, SECRET, Unreachable()).closes("NVDA", "2026-12-01")
    message = str(caught.value)
    assert KEY_ID not in message and SECRET not in message and MASK in message
