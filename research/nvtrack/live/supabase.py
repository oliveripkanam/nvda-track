"""The daily job's access to the website's database, through Supabase's REST API (PostgREST).

The secret key (``sb_secret_...``) goes in the ``apikey`` header, and Supabase runs the job's
requests as ``service_role``, which the migration limits to what the job needs. A local
stack's service-role JWT also goes in ``Authorization: Bearer``. Neither ever appears in a URL,
an error or a log record.

Errors give PostgREST's code and message, never its ``details`` or ``hint``, which quote the
row that failed. The message is left out too for data errors (class 22), which can quote a
value.

Supabase refuses a secret key sent with a browser's User-Agent ("Forbidden use of secret API
key in browser", HTTP 401), and every browser's starts with "Mozilla/". So the job doesn't send
the one it gives public sites (:func:`nvtrack.config.user_agent`). A local stack doesn't check
this, so only the unit tests would notice.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import requests

from nvtrack.http import HttpClient, mask, mask_in_logs

PAGE = 1000  # rows per request: Supabase's default largest response
USER_AGENT = "nvda-track/0.1 (daily job)"  # not a browser's: see above
_RANGE = re.compile(r"(\*|\d+-\d+)/(\d+)")


class SupabaseError(RuntimeError):
    """A request failed. ``code`` is PostgREST's or Postgres's error code, if it sent one."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class Supabase:
    def __init__(self, url: str, key: str, http: HttpClient | None = None) -> None:
        if not (url and key):
            raise ValueError("the project's URL and a secret key are required")
        self.base = url.rstrip("/") + "/rest/v1"
        self._secrets = (key, url.rstrip("/"))
        self._headers = {"apikey": key}
        if key.startswith("eyJ"):  # a JWT, as a local stack's service-role key is
            self._headers["Authorization"] = f"Bearer {key}"
        self.http = http or HttpClient(USER_AGENT, timeout=60.0)
        mask_in_logs(key)

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json: Any = None,
        prefer: str | None = None,
    ) -> requests.Response:
        headers = dict(self._headers)
        if prefer:
            headers["Prefer"] = prefer
        try:
            response = self.http.send(
                method, f"{self.base}/{path}", params=params, headers=headers, json=json
            )
        except requests.RequestException as error:
            raise SupabaseError(f"{method} {path} failed ({type(error).__name__})") from None
        if response.status_code >= 400:
            code, detail = _describe(response)
            raise SupabaseError(mask(f"{method} {path} failed ({detail})", self._secrets), code)
        return response

    def select(
        self,
        table: str,
        columns: Sequence[str],
        *,
        order: str,
        filters: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Every row that matches ``filters`` (PostgREST's syntax), page by page."""
        rows: list[dict[str, Any]] = []
        while True:
            params = {
                "select": ",".join(columns),
                "order": order,
                "limit": str(PAGE),
                "offset": str(len(rows)),
                **(filters or {}),
            }
            response = self._request("GET", table, params=params, prefer="count=exact")
            page = _json(response)
            if not (isinstance(page, list) and all(isinstance(r, dict) for r in page)):
                raise SupabaseError(f"GET {table} sent something other than rows")
            total = _total(response.headers.get("Content-Range"), table)
            rows.extend(page)
            if len(rows) >= total:
                return rows
            if not page:
                raise SupabaseError(f"GET {table} stopped at {len(rows)} of {total} rows")

    def upsert(self, table: str, rows: Sequence[Mapping[str, Any]], *, on_conflict: str) -> None:
        """Insert the rows, or update those whose ``on_conflict`` columns already exist."""
        self._write(table, rows, {"on_conflict": on_conflict}, "resolution=merge-duplicates")

    def insert(self, table: str, rows: Sequence[Mapping[str, Any]]) -> None:
        self._write(table, rows, None, None)

    def _write(
        self,
        table: str,
        rows: Sequence[Mapping[str, Any]],
        params: Mapping[str, str] | None,
        resolution: str | None,
    ) -> None:
        if not rows:
            return
        keys = set(rows[0])
        if any(set(row) != keys for row in rows):
            raise ValueError("every row of one write needs the same columns")
        prefer = ",".join(p for p in (resolution, "return=minimal") if p)
        for start in range(0, len(rows), PAGE):
            chunk = [dict(row) for row in rows[start : start + PAGE]]
            self._request("POST", table, params=params, json=chunk, prefer=prefer)

    def rpc(self, name: str, args: Mapping[str, Any] | None = None) -> Any:
        """Call a database function."""
        return _json(self._request("POST", f"rpc/{name}", json=dict(args or {})))


def _json(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        raise SupabaseError("Supabase sent something other than JSON") from None


def _describe(response: requests.Response) -> tuple[str | None, str]:
    detail = f"HTTP {response.status_code}"
    try:
        body = response.json()
    except ValueError:
        body = None
    code = body.get("code") if isinstance(body, dict) else None
    if not isinstance(code, str):
        return None, detail
    detail += f" {code}"
    message = body.get("message") if isinstance(body, dict) else None
    if isinstance(message, str) and not code.startswith("22"):
        detail += f": {message[:200]}"
    return code, detail


def _total(content_range: str | None, table: str) -> int:
    match = _RANGE.fullmatch(content_range or "")
    if match is None:
        raise SupabaseError(f"GET {table} sent no row count")
    return int(match.group(2))
