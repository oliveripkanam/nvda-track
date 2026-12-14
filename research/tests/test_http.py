import pytest
import requests
import responses

from nvtrack.http import HttpClient


@responses.activate
def test_user_agent_and_missing_files():
    responses.get("https://example.test/ok", body="hi")
    responses.get("https://example.test/forbidden", status=403)
    responses.get("https://example.test/missing", status=404)
    responses.get("https://example.test/bad", status=400)
    client = HttpClient("ua-test/1.0")
    assert client.get("https://example.test/ok").text == "hi"
    assert responses.calls[0].request.headers["User-Agent"] == "ua-test/1.0"
    assert client.get_or_none("https://example.test/forbidden") is None
    assert client.get_or_none("https://example.test/missing") is None
    with pytest.raises(requests.HTTPError):
        client.get_or_none("https://example.test/bad")
    with pytest.raises(requests.HTTPError):
        client.get("https://example.test/forbidden")


def test_throttle_waits_out_the_minimum_interval():
    client = HttpClient("ua-test/1.0", min_interval=1.0)
    times = iter([100.0, 100.0, 100.25, 101.0])
    sleeps: list[float] = []
    client._clock = lambda: next(times)
    client._sleep = sleeps.append
    client._throttle()  # first request: no wait
    client._throttle()  # 0.25 s later: wait the remaining 0.75 s
    assert sleeps == [pytest.approx(0.75)]


def test_user_agent_is_required():
    with pytest.raises(ValueError):
        HttpClient("  ")
