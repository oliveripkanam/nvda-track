import json
import logging

import pytest
import requests
import responses
from responses import matchers

from nvtrack.http import MASK, HttpClient
from nvtrack.live import notify

TOKEN = "123456789:ABCdefGHIjklMNOpqrSTUvwxYZ012345678"  # made up, in a bot token's format
CHAT = "987654321"
URL = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
PING = "https://hc-ping.com/0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0"  # made up
FLOOD = {
    "ok": False,
    "error_code": 429,
    "description": "Too Many Requests: retry after 3",
    "parameters": {"retry_after": 3},
}


def http() -> HttpClient:
    return HttpClient("nvtrack tests", retries=0)


def bot(sleep=None) -> notify.Telegram:
    return notify.Telegram(TOKEN, CHAT, http(), sleep=sleep or (lambda seconds: None))


class Unreachable:
    """An HTTP client whose requests fail the way requests' do, quoting the URL."""

    def send(self, method, url, **kwargs):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}")


def test_long_messages_are_cut_to_fit():
    assert notify.fit("short") == "short"
    assert notify.fit("x" * notify.LIMIT) == "x" * notify.LIMIT
    cut = notify.fit("x" * 5000)
    assert len(cut) == notify.LIMIT and cut.endswith(notify.CUT)


def test_a_bot_needs_a_token_and_a_chat():
    with pytest.raises(ValueError):
        notify.Telegram("", CHAT)
    with pytest.raises(ValueError):
        notify.Telegram(TOKEN, "")


@responses.activate
def test_a_message_goes_to_your_chat_as_plain_text():
    responses.post(
        URL,
        json={"ok": True, "result": {"message_id": 1}},
        match=[matchers.json_params_matcher({"chat_id": CHAT, "text": "hello"})],
    )
    assert bot().send("hello") == (True, "")


@responses.activate
def test_a_long_message_is_cut_before_it_is_sent():
    responses.post(URL, json={"ok": True, "result": {"message_id": 1}})
    assert bot().send("x" * 5000) == (True, "")
    assert len(json.loads(responses.calls[0].request.body)["text"]) == notify.LIMIT


@responses.activate
def test_telegram_s_flood_wait_is_honoured_once():
    responses.post(URL, status=429, json=FLOOD)
    responses.post(URL, json={"ok": True, "result": {"message_id": 1}})
    waits: list[float] = []
    assert bot(waits.append).send("hello") == (True, "")
    assert waits == [3.0] and len(responses.calls) == 2


@responses.activate
def test_a_second_flood_wait_gives_up():
    responses.post(URL, status=429, json=FLOOD)
    responses.post(URL, status=429, json=FLOOD)
    waits: list[float] = []
    assert bot(waits.append).send("hello") == (False, "HTTP 429: Too Many Requests: retry after 3")
    assert waits == [3.0] and len(responses.calls) == 2


@responses.activate
def test_a_wait_over_a_minute_isn_t_waited_for():
    responses.post(URL, status=429, json={**FLOOD, "parameters": {"retry_after": 600}})
    waits: list[float] = []
    ok, _ = bot(waits.append).send("hello")
    assert not ok and waits == [] and len(responses.calls) == 1


@responses.activate
def test_a_refusal_gives_telegram_s_reason_but_never_the_token():
    responses.post(
        URL, status=401, json={"ok": False, "error_code": 401, "description": f"no {TOKEN}"}
    )
    assert bot().send("hello") == (False, f"HTTP 401: no {MASK}")


@responses.activate
def test_an_answer_that_isn_t_json_is_a_failure():
    responses.post(URL, status=502, body="<html>Bad Gateway</html>")
    assert bot().send("hello") == (False, "HTTP 502")


def test_connection_errors_never_show_the_token():
    ok, why = notify.Telegram(TOKEN, CHAT, Unreachable()).send("hello")
    assert not ok and why.startswith("ConnectionError: ")
    assert TOKEN not in why and f"bot{MASK}/sendMessage" in why


def test_urllib3_warnings_never_show_the_token_or_the_check(caplog):
    bot()
    notify.Heartbeat(PING, http())
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("urllib3.connectionpool").warning("Retrying: %s", URL)
        logging.getLogger("urllib3.connectionpool").warning("Retrying: %s", PING)
    assert TOKEN not in caplog.text and PING not in caplog.text
    assert caplog.text.count(MASK) == 2


@responses.activate
def test_the_heartbeat_pings_start_success_and_fail_without_a_body():
    for suffix in ("/start", "", "/fail"):
        responses.get(PING + suffix, body="OK")
    beat = notify.Heartbeat(PING, http())
    assert beat.start() and beat.success() and beat.fail()
    assert [c.request.url for c in responses.calls] == [PING + "/start", PING, PING + "/fail"]
    assert all(c.request.body is None for c in responses.calls)


@responses.activate
def test_a_failed_ping_is_only_reported():
    responses.get(PING + "/start", status=500)
    assert notify.Heartbeat(PING, http()).start() is False
    assert notify.Heartbeat(PING, Unreachable()).fail() is False


def test_without_a_check_nothing_is_pinged():
    beat = notify.Heartbeat(None, Unreachable())
    assert beat.start() is False and beat.success() is False and beat.fail() is False
