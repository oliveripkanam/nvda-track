import pytest

from nvtrack import config
from nvtrack.config import ConfigError, setting

# made up, in each setting's format
VALID = {
    config.ENV_TIINGO_TOKEN: "0123456789abcdef0123456789abcdef01234567",
    config.ENV_ALPACA_KEY_ID: "PK0123456789ABCDEFGH",
    config.ENV_ALPACA_SECRET_KEY: "abcdefghijklmnopqrstuvwxyz0123456789ABCD",
    config.ENV_SUPABASE_URL: "https://abcdefghijklmnopqrst.supabase.co",
    config.ENV_SUPABASE_SECRET_KEY: "sb_secret_" + "a1B2c3D4e5" * 3,
    config.ENV_TELEGRAM_BOT_TOKEN: "123456789:ABCdefGHIjklMNOpqrSTUvwxYZ012345678",
    config.ENV_TELEGRAM_CHAT_ID: "-1001234567890",
    config.ENV_HEALTHCHECK_URL: "https://hc-ping.com/0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0",
}


@pytest.mark.parametrize("name", sorted(VALID))
def test_each_setting_accepts_its_format(monkeypatch, name):
    monkeypatch.setenv(name, f"  {VALID[name]}\n")
    assert setting(name) == VALID[name]


@pytest.mark.parametrize("name", sorted(VALID))
def test_an_unset_or_blank_setting_is_none(monkeypatch, name):
    monkeypatch.delenv(name, raising=False)
    assert setting(name) is None
    monkeypatch.setenv(name, "  ")
    assert setting(name) is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (config.ENV_TIINGO_TOKEN, "Token 0123456789abcdef0123456789abcdef01234567"),
        (config.ENV_TIINGO_TOKEN, "tooshort"),
        (config.ENV_ALPACA_KEY_ID, "pk0123456789abcdefgh"),
        (config.ENV_ALPACA_SECRET_KEY, "abcdefghijklmnop"),
        (config.ENV_SUPABASE_URL, "https://abcdefghijklmnopqrst.supabase.co.example.com"),
        (config.ENV_SUPABASE_URL, "http://abcdefghijklmnopqrst.supabase.co"),
        (config.ENV_SUPABASE_SECRET_KEY, "sb_publishable_" + "a1B2c3D4e5" * 3),
        (config.ENV_TELEGRAM_BOT_TOKEN, "123456789"),
        (config.ENV_TELEGRAM_CHAT_ID, "@my_channel"),
        (config.ENV_HEALTHCHECK_URL, "https://hc-ping.com/0f1e2d3c"),
    ],
)
def test_a_malformed_setting_is_refused_without_quoting_it(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError) as caught:
        setting(name)
    assert name in str(caught.value) and value not in str(caught.value)


def test_the_supabase_url_may_end_with_a_slash_or_be_a_local_stack(monkeypatch):
    monkeypatch.setenv(config.ENV_SUPABASE_URL, VALID[config.ENV_SUPABASE_URL] + "/")
    assert setting(config.ENV_SUPABASE_URL) == VALID[config.ENV_SUPABASE_URL]
    monkeypatch.setenv(config.ENV_SUPABASE_URL, "http://127.0.0.1:54321")
    assert setting(config.ENV_SUPABASE_URL) == "http://127.0.0.1:54321"


def test_a_local_stack_s_service_role_key_is_accepted(monkeypatch):
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoic2VydmljZV9yb2xlIn0.c2lnbmF0dXJl"  # made up
    monkeypatch.setenv(config.ENV_SUPABASE_SECRET_KEY, jwt)
    assert setting(config.ENV_SUPABASE_SECRET_KEY) == jwt


def test_only_the_daily_job_s_settings_are_read_this_way():
    with pytest.raises(KeyError):
        setting(config.ENV_FRED_API_KEY)
