"""Runtime configuration, read from environment variables.

Personal details (names, emails) are never hard-coded: anything that identifies the user
comes from the environment, which is never committed.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ENV_DATA_DIR = "NVTRACK_DATA_DIR"
ENV_FRED_API_KEY = "NVTRACK_FRED_API_KEY"
ENV_SEC_USER_AGENT = "NVTRACK_SEC_USER_AGENT"
ENV_USER_AGENT = "NVTRACK_USER_AGENT"

# the daily job's accounts (all free); each is a GitHub Actions secret, never a file
ENV_TIINGO_TOKEN = "NVTRACK_TIINGO_TOKEN"
ENV_ALPACA_KEY_ID = "NVTRACK_ALPACA_KEY_ID"
ENV_ALPACA_SECRET_KEY = "NVTRACK_ALPACA_SECRET_KEY"
ENV_SUPABASE_URL = "NVTRACK_SUPABASE_URL"
ENV_SUPABASE_SECRET_KEY = "NVTRACK_SUPABASE_SECRET_KEY"
ENV_TELEGRAM_BOT_TOKEN = "NVTRACK_TELEGRAM_BOT_TOKEN"
ENV_TELEGRAM_CHAT_ID = "NVTRACK_TELEGRAM_CHAT_ID"
ENV_HEALTHCHECK_URL = "NVTRACK_HEALTHCHECK_URL"

DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; nvda-track/0.1; personal research script)"
FRED_KEY_PATTERN = re.compile(r"[0-9a-z]{32}")  # FRED: "32 character lower-cased alpha-numeric"


class ConfigError(RuntimeError):
    """A required setting is missing or invalid."""


def data_dir() -> Path:
    """Root of the local data store (gitignored). Defaults to ./data."""
    return Path(os.environ.get(ENV_DATA_DIR, "data")).expanduser()


def fred_api_key() -> str | None:
    """The FRED API key, or None when unset. Keys are free:
    https://fredaccount.stlouisfed.org/apikeys. FRED's keyless download refuses GitHub's
    servers, so the cloud runs need one; it is kept as a repository secret, never in a file."""
    value = os.environ.get(ENV_FRED_API_KEY, "").strip()
    if not value:
        return None
    if not FRED_KEY_PATTERN.fullmatch(value):
        raise ConfigError(
            f"{ENV_FRED_API_KEY} is not a FRED API key: those are 32 lowercase letters and digits."
        )
    return value


def sec_user_agent() -> str:
    """User-Agent for SEC EDGAR, which requires a declared contact (name and email)."""
    value = os.environ.get(ENV_SEC_USER_AGENT, "").strip()
    if not value or "@" not in value:
        raise ConfigError(
            f"Set {ENV_SEC_USER_AGENT} to something like 'nvda-track Your Name you@example.com'. "
            "The SEC asks automated clients to declare a contact: "
            "https://www.sec.gov/os/accessing-edgar-data"
        )
    return value


def user_agent() -> str:
    """User-Agent for other sources. Set NVTRACK_USER_AGENT to include contact details;
    Wikimedia requires them."""
    value = os.environ.get(ENV_USER_AGENT, "").strip()
    return value or DEFAULT_USER_AGENT


# --- the daily job's settings ----------------------------------------------------------------

_PATTERNS = {
    ENV_TIINGO_TOKEN: re.compile(r"[A-Za-z0-9]{20,64}"),
    ENV_ALPACA_KEY_ID: re.compile(r"[A-Z0-9]{16,32}"),
    ENV_ALPACA_SECRET_KEY: re.compile(r"[A-Za-z0-9]{32,64}"),
    # a hosted project, or the local stack that the integration tests start
    ENV_SUPABASE_URL: re.compile(
        r"https://[a-z0-9]{15,40}\.supabase\.co|http://(127\.0\.0\.1|localhost):[0-9]{2,5}"
    ),
    # the secret key (sb_secret_...), or a local stack's service-role JWT
    ENV_SUPABASE_SECRET_KEY: re.compile(
        r"sb_secret_[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    ),
    ENV_TELEGRAM_BOT_TOKEN: re.compile(r"[0-9]{5,15}:[A-Za-z0-9_-]{30,50}"),
    ENV_TELEGRAM_CHAT_ID: re.compile(r"-?[0-9]{1,20}"),
    ENV_HEALTHCHECK_URL: re.compile(
        r"https://hc-ping\.com/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    ),
}
_FORMATS = {
    ENV_TIINGO_TOKEN: "Tiingo's API token (letters and digits)",
    ENV_ALPACA_KEY_ID: "Alpaca's API key ID (capital letters and digits)",
    ENV_ALPACA_SECRET_KEY: "Alpaca's secret key (letters and digits)",
    ENV_SUPABASE_URL: "your project's URL, https://<project ref>.supabase.co",
    ENV_SUPABASE_SECRET_KEY: "a secret key, sb_secret_...",
    ENV_TELEGRAM_BOT_TOKEN: "the token @BotFather gave you, <digits>:<letters>",
    ENV_TELEGRAM_CHAT_ID: "your chat's numeric ID",
    ENV_HEALTHCHECK_URL: "the check's ping URL, https://hc-ping.com/<uuid>",
}


def setting(name: str) -> str | None:
    """One of the daily job's settings: None when unset, else its value, checked against the
    expected format. The error never quotes the value, since most of these are secrets."""
    if name not in _PATTERNS:
        raise KeyError(f"{name} is not a daily-job setting")
    value = os.environ.get(name, "").strip()
    if name == ENV_SUPABASE_URL:
        value = value.rstrip("/")
    if not value:
        return None
    if not _PATTERNS[name].fullmatch(value):
        raise ConfigError(f"{name} doesn't look right: expected {_FORMATS[name]}.")
    return value
