import pandas as pd
import pytest
import responses
from responses import matchers

from nvtrack.connectors import fred
from nvtrack.pit import PointInTimeError

CSV = """observation_date,VIXCLS
2026-11-23,19.5
2026-11-24,20.5
2026-11-25,21.25
2026-11-26,.
2026-11-27,22.0
"""


def et(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York").tz_convert("UTC")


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
def test_client_downloads_the_keyless_csv():
    responses.get(
        fred.FRED_CSV_URL, body=CSV, match=[matchers.query_param_matcher({"id": "VIXCLS"})]
    )
    assert len(fred.FredClient().fetch("VIXCLS")) == 4
