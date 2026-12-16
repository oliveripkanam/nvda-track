import pandas as pd
import pytest
import requests
import responses
from responses import matchers

from nvtrack.connectors import tiingo
from nvtrack.http import MASK, HttpClient

TOKEN = "0123456789abcdef0123456789abcdef01234567"  # made up, in the token's format
URL = "https://api.tiingo.com/tiingo/daily/nvda/prices"


def client() -> tiingo.TiingoClient:
    return tiingo.TiingoClient(TOKEN, HttpClient("nvtrack tests", retries=0))


def test_parse_reads_closes_by_session():
    payload = [
        {"date": "2026-12-15", "close": 177, "adjClose": 176.9},
        {"date": "2026-12-11T00:00:00.000Z", "close": 175.02},
        {"date": "2026-12-14T00:00:00+00:00", "close": 176.5},
    ]
    closes = tiingo.parse_prices(payload)
    assert list(closes.index) == list(pd.to_datetime(["2026-12-11", "2026-12-14", "2026-12-15"]))
    assert closes.tolist() == [175.02, 176.5, 177.0]
    assert closes.index.unit == "us"


def test_parse_skips_rows_without_a_close():
    payload = [
        {"date": "2026-12-11", "close": None},
        {"date": "2026-12-14", "close": 0},
        {"date": "2026-12-15", "close": 177.0},
    ]
    assert tiingo.parse_prices(payload).tolist() == [177.0]
    assert tiingo.parse_prices([]).empty


@pytest.mark.parametrize(
    "payload",
    [
        {"detail": "Not found."},
        ["2026-12-15"],
        [{"date": "15/12/2026", "close": 177.0}],
        [{"date": "2026-12-15T14:30:00Z", "close": 177.0}],
        [{"date": "2026-12-15", "close": "177.0"}],
        [{"date": "2026-12-15", "close": True}],
        [{"date": "2026-12-15", "close": 177.0}, {"date": "2026-12-15", "close": 177.0}],
    ],
)
def test_parse_refuses_anything_unexpected(payload):
    with pytest.raises(tiingo.TiingoError):
        tiingo.parse_prices(payload)


@responses.activate
def test_the_token_travels_in_the_header_never_in_the_url():
    responses.get(
        URL,
        json=[{"date": "2026-12-15T00:00:00.000Z", "close": 177.0}],
        match=[
            matchers.query_param_matcher({"startDate": "2026-12-01"}),
            matchers.header_matcher({"Authorization": f"Token {TOKEN}"}),
        ],
    )
    closes = client().closes("NVDA", "2026-12-01")
    assert closes.tolist() == [177.0]
    assert TOKEN not in responses.calls[0].request.url


@responses.activate
def test_errors_give_tiingo_s_reason_but_never_the_token():
    responses.get(URL, status=401, json={"detail": f"Invalid token {TOKEN}."})
    with pytest.raises(tiingo.TiingoError) as caught:
        client().closes("NVDA", "2026-12-01")
    message = str(caught.value)
    assert "HTTP 401" in message and "Invalid token" in message
    assert TOKEN not in message
    assert caught.value.__suppress_context__


class Unreachable:
    """An HTTP client whose requests fail the way requests' do, quoting the request."""

    def get(self, url, params=None, headers=None):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url} ({headers})")


def test_connection_errors_never_show_the_token():
    with pytest.raises(tiingo.TiingoError) as caught:
        tiingo.TiingoClient(TOKEN, Unreachable()).closes("NVDA", "2026-12-01")
    assert TOKEN not in str(caught.value)
    assert MASK in str(caught.value)
