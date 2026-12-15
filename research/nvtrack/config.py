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
