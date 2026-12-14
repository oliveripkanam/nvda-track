"""HTTP client with retries, timeouts, polite rate limiting and a declared User-Agent."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RETRY_STATUSES = (429, 500, 502, 503, 504)


class HttpClient:
    """A small wrapper around ``requests.Session``.

    * retries transient failures (429 and 5xx) with exponential backoff, honouring Retry-After;
    * waits at least ``min_interval`` seconds between requests (fair-access policies);
    * always sends the given User-Agent.
    """

    def __init__(
        self,
        user_agent: str,
        *,
        min_interval: float = 0.0,
        timeout: float = 30.0,
        retries: int = 4,
        backoff: float = 1.0,
        session: requests.Session | None = None,
    ) -> None:
        if not user_agent or not user_agent.strip():
            raise ValueError("user_agent must be non-empty")
        self.timeout = timeout
        self.min_interval = min_interval
        self._last_request = float("-inf")
        self._lock = threading.Lock()
        self._clock = time.monotonic
        self._sleep = time.sleep
        self.session = session or requests.Session()
        retry = Retry(
            total=retries,
            backoff_factor=backoff,
            status_forcelist=RETRY_STATUSES,
            allowed_methods=frozenset({"GET", "HEAD"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.session.headers.update(
            {"User-Agent": user_agent.strip(), "Accept-Encoding": "gzip, deflate"}
        )

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            wait = self._last_request + self.min_interval - self._clock()
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()

    def get(self, url: str, params: Mapping[str, Any] | None = None) -> requests.Response:
        """GET ``url``; raise ``requests.HTTPError`` for any error status."""
        self._throttle()
        response = self.session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response

    def get_or_none(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        missing: tuple[int, ...] = (403, 404),
    ) -> requests.Response | None:
        """Like :meth:`get`, but return ``None`` when the status says the file doesn't exist.

        Some CDNs (e.g. FINRA's) answer 403 rather than 404 for missing files.
        """
        self._throttle()
        response = self.session.get(url, params=params, timeout=self.timeout)
        if response.status_code in missing:
            return None
        response.raise_for_status()
        return response
