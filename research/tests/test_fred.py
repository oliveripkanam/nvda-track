import logging

import pandas as pd
import pytest
import requests
import responses
from responses import matchers

from nvtrack import config
from nvtrack.connectors import fred
from nvtrack.http import HttpClient
from nvtrack.pit import PointInTimeError

CSV = """observation_date,VIXCLS
2026-11-23,19.5
2026-11-24,20.5
2026-11-25,21.25
2026-11-26,.
2026-11-27,22.0
"""
ROWS = [
    ("2026-11-23", "19.5"),
    ("2026-11-24", "20.5"),
    ("2026-11-25", "21.25"),
    ("2026-11-26", "."),
    ("2026-11-27", "22.0"),
]
KEY = "0123456789abcdef0123456789abcdef"  # made up, in the API key's format


def et(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York").tz_convert("UTC")


def api_page(rows, count: int | None = None, offset: int = 0) -> dict:
    """A page of the API's JSON answer, as its documentation shows it."""
    return {
        "realtime_start": "2026-12-15",
        "realtime_end": "2026-12-15",
        "observation_start": "1776-07-04",
        "observation_end": "9999-12-31",
        "units": "lin",
        "output_type": 1,
        "file_type": "json",
        "order_by": "observation_date",
        "sort_order": "asc",
        "count": len(rows) if count is None else count,
        "offset": offset,
        "limit": fred.API_PAGE_LIMIT,
        "observations": [
            {"realtime_start": "2026-12-15", "realtime_end": "2026-12-15", "date": d, "value": v}
            for d, v in rows
        ],
    }


def api_query(offset: int = 0):
    return matchers.query_param_matcher(
        {
            "series_id": "VIXCLS",
            "api_key": KEY,
            "file_type": "json",
            "limit": str(fred.API_PAGE_LIMIT),
            "offset": str(offset),
        }
    )


def api_client() -> fred.FredClient:
    return fred.FredClient(HttpClient("nvtrack tests"), api_key=KEY)


def test_parse_drops_missing_values():
    obs = fred.parse_fred_csv(CSV, "VIXCLS")
    assert obs["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-11-23",
        "2026-11-24",
        "2026-11-25",
        "2026-11-27",
    ]
    assert obs["value"].tolist() == [19.5, 20.5, 21.25, 22.0]


def test_parse_accepts_the_old_header_and_rejects_others():
    assert len(fred.parse_fred_csv(CSV.replace("observation_date", "DATE"), "VIXCLS")) == 4
    with pytest.raises(ValueError, match="header"):
        fred.parse_fred_csv(CSV, "DGS10")
    with pytest.raises(ValueError):
        fred.parse_fred_csv(CSV.replace("22.0", "oops"), "VIXCLS")


def test_the_api_and_the_csv_give_the_same_rows():
    from_api = fred.parse_fred_api(api_page(ROWS)["observations"], "VIXCLS")
    from_csv = fred.parse_fred_csv(CSV, "VIXCLS")
    pd.testing.assert_frame_equal(from_api, from_csv)
    pd.testing.assert_frame_equal(
        fred.fred_to_pit(from_api, "VIXCLS"), fred.fred_to_pit(from_csv, "VIXCLS")
    )


def test_api_parse_rejects_malformed_observations():
    with pytest.raises(ValueError, match="unexpected"):
        fred.parse_fred_api({"date": "2026-11-23", "value": "19.5"}, "VIXCLS")
    with pytest.raises(ValueError, match="unexpected"):
        fred.parse_fred_api([{"date": "2026-11-23", "value": 19.5}], "VIXCLS")
    with pytest.raises(ValueError):
        fred.parse_fred_api([{"date": "2026-11-23", "value": "oops"}], "VIXCLS")


def test_vix_is_public_one_federal_business_day_later_at_17_et():
    pit = fred.fred_to_pit(fred.parse_fred_csv(CSV, "VIXCLS"), "VIXCLS")
    assert pit["available_at"].tolist() == [
        et("2026-11-24 17:00"),
        et("2026-11-25 17:00"),
        et("2026-11-27 17:00"),  # skips Thanksgiving
        et("2026-11-30 17:00"),  # skips the weekend
    ]
    assert set(pit["entity"]) == {"FRED"}
    assert set(pit["field"]) == {"VIXCLS"}


def test_treasury_yields_lag_two_business_days():
    obs = pd.DataFrame({"date": pd.to_datetime(["2026-12-11"]), "value": [4.1]})
    pit = fred.fred_to_pit(obs, "DGS10")
    assert pit["available_at"].tolist() == [et("2026-12-15 17:00")]


def test_revised_and_unknown_series_are_refused():
    obs = pd.DataFrame({"date": pd.to_datetime(["2026-12-11"]), "value": [0.1]})
    with pytest.raises(PointInTimeError, match="ALFRED"):
        fred.fred_to_pit(obs, "NFCI")
    with pytest.raises(KeyError):
        fred.fred_to_pit(obs, "UNRATE")


@responses.activate
def test_client_downloads_the_keyless_csv_without_a_key(monkeypatch):
    monkeypatch.delenv(config.ENV_FRED_API_KEY, raising=False)
    responses.get(
        fred.FRED_CSV_URL, body=CSV, match=[matchers.query_param_matcher({"id": "VIXCLS"})]
    )
    client = fred.FredClient()
    assert client.route == "csv"
    assert len(client.fetch("VIXCLS")) == 4


@responses.activate
def test_client_uses_the_api_when_the_key_is_set(monkeypatch):
    monkeypatch.setenv(config.ENV_FRED_API_KEY, KEY)
    responses.get(fred.FRED_API_URL, json=api_page(ROWS), match=[api_query()])
    client = fred.FredClient()
    assert client.route == "api"
    pd.testing.assert_frame_equal(client.fetch("VIXCLS"), fred.parse_fred_csv(CSV, "VIXCLS"))


@responses.activate
def test_api_reads_every_page():
    responses.get(fred.FRED_API_URL, json=api_page(ROWS[:2], count=5), match=[api_query(0)])
    responses.get(
        fred.FRED_API_URL, json=api_page(ROWS[2:], count=5, offset=2), match=[api_query(2)]
    )
    assert api_client().fetch("VIXCLS")["value"].tolist() == [19.5, 20.5, 21.25, 22.0]


@responses.activate
def test_api_refuses_an_incomplete_answer():
    responses.get(fred.FRED_API_URL, json=api_page(ROWS[:2], count=5), match=[api_query(0)])
    responses.get(fred.FRED_API_URL, json=api_page([], count=5, offset=2), match=[api_query(2)])
    with pytest.raises(fred.FredError, match="stopped at 2 of 5"):
        api_client().fetch("VIXCLS")


@responses.activate
def test_api_refuses_an_unexpected_answer():
    responses.get(fred.FRED_API_URL, json={"observations": "none"}, match=[api_query()])
    with pytest.raises(fred.FredError, match="unexpected"):
        api_client().fetch("VIXCLS")


@responses.activate
def test_api_errors_show_fred_s_message_but_never_the_key():
    message = "Bad Request.  The value for variable api_key is not registered."
    body = {"error_code": 400, "error_message": message}
    responses.get(fred.FRED_API_URL, status=400, json=body)
    with pytest.raises(fred.FredError) as caught:
        api_client().fetch("VIXCLS")
    assert "HTTP 400" in str(caught.value) and "not registered" in str(caught.value)
    assert KEY not in str(caught.value)
    assert caught.value.__suppress_context__  # the original error, which has the URL, is hidden


class Unreachable:
    """An HTTP client whose requests fail the way requests' do: with the URL in the message."""

    def get(self, url, params=None):
        query = "&".join(f"{k}={v}" for k, v in (params or {}).items())
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}?{query}")


def test_connection_errors_never_show_the_key():
    with pytest.raises(fred.FredError) as caught:
        fred.FredClient(Unreachable(), api_key=KEY).fetch("VIXCLS")
    assert KEY not in str(caught.value)
    assert f"api_key={fred.MASK}" in str(caught.value)


def test_urllib3_warnings_never_show_the_key(caplog):
    api_client()  # registers the key with the log filter
    url = f"/fred/series/observations?series_id=VIXCLS&api_key={KEY}"
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("urllib3.connectionpool").warning(
            "Retrying (%r) after connection broken by '%r': %s", "Retry(total=3)", "timeout", url
        )
        logging.getLogger("urllib3.util.retry").debug(
            "Incremented Retry for (url='%s'): %r", url, "Retry(total=2)"
        )
    assert len(caplog.records) == 2
    assert KEY not in caplog.text
    assert caplog.text.count(f"api_key={fred.MASK}") == 2


def test_the_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv(config.ENV_FRED_API_KEY, raising=False)
    assert config.fred_api_key() is None
    monkeypatch.setenv(config.ENV_FRED_API_KEY, f" {KEY}\n")
    assert config.fred_api_key() == KEY
    for wrong in (KEY.upper(), KEY[:-1], KEY + "0", KEY[:-1] + "-"):
        monkeypatch.setenv(config.ENV_FRED_API_KEY, wrong)
        with pytest.raises(config.ConfigError) as caught:
            config.fred_api_key()
        assert wrong not in str(caught.value)
