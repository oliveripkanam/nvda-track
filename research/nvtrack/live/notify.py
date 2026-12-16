"""Messages to your phone (Telegram) and the daily job's heartbeat (healthchecks.io).

* **Telegram.** A bot you create with @BotFather sends plain-text messages to your chat
  (https://core.telegram.org/bots/api#sendmessage). Its token is part of the request's URL,
  as the Bot API requires, so it is masked in every error and in urllib3's log records.
* **healthchecks.io.** The job pings the check's URL when it starts and when it ends, or its
  ``/fail`` URL if it failed. If the job stops running, the check emails you. The pings carry
  no body, so nothing about your lots leaves GitHub that way.

Neither raises: a failed message is reported by its return value, and a failed ping is
ignored, so neither can stop the job.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import requests

from nvtrack.config import user_agent
from nvtrack.http import HttpClient, mask, mask_in_logs

TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
LIMIT = 4096  # characters in one message (after entity parsing; ours are plain text)
CUT = "\n[cut: too long for one message]"
MAX_WAIT = 60.0  # seconds: the longest "retry after" waited for, once


def fit(text: str, limit: int = LIMIT) -> str:
    """``text``, cut to fit in one message."""
    return text if len(text) <= limit else text[: limit - len(CUT)] + CUT


class Telegram:
    def __init__(
        self,
        token: str,
        chat_id: str,
        http: HttpClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (token and chat_id):
            raise ValueError("a bot token and a chat ID are required")
        self._token = token
        self.chat_id = chat_id
        self.http = http or HttpClient(user_agent(), timeout=30.0, retries=2)
        self._sleep = sleep
        mask_in_logs(token)

    def send(self, text: str) -> tuple[bool, str]:
        """Send one message. Returns whether Telegram accepted it and, if not, why."""
        url = TELEGRAM_URL.format(token=self._token)
        body = {"chat_id": self.chat_id, "text": fit(text)}
        why = ""
        for attempt in (1, 2):
            try:
                response = self.http.send("POST", url, json=body)
            except requests.RequestException as error:
                return False, f"{type(error).__name__}: {self._mask(str(error))[:200]}"
            try:
                answer = response.json()
            except ValueError:
                answer = {}
            if not isinstance(answer, dict):
                answer = {}
            if response.status_code == 200 and answer.get("ok") is True:
                return True, ""
            description = answer.get("description")
            why = f"HTTP {response.status_code}"
            if isinstance(description, str):
                why += f": {self._mask(description)[:200]}"
            parameters = answer.get("parameters")
            wait = parameters.get("retry_after") if isinstance(parameters, dict) else None
            if (
                response.status_code == 429
                and attempt == 1
                and isinstance(wait, int | float)
                and not isinstance(wait, bool)
                and 0 <= wait <= MAX_WAIT
            ):
                self._sleep(float(wait))
                continue
            break
        return False, self._mask(why)

    def _mask(self, text: str) -> str:
        return mask(text, {self._token})


class Heartbeat:
    """Pings a healthchecks.io check; does nothing without a URL."""

    def __init__(self, url: str | None, http: HttpClient | None = None) -> None:
        self.url = url
        self.http = http or HttpClient(user_agent(), timeout=10.0, retries=2)
        if url:
            mask_in_logs(url.rstrip("/").rsplit("/", 1)[-1])  # the check's UUID

    def _ping(self, suffix: str) -> bool:
        if not self.url:
            return False
        try:
            response = self.http.send("GET", self.url + suffix)
        except requests.RequestException:
            return False
        return response.status_code == 200

    def start(self) -> bool:
        return self._ping("/start")

    def success(self) -> bool:
        return self._ping("")

    def fail(self) -> bool:
        return self._ping("/fail")
