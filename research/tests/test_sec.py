import pandas as pd
import pytest
import responses

from nvtrack import config
from nvtrack.connectors import sec
from nvtrack.pit import store

UA = "nvda-track test-suite test@example.com"

# Synthetic filing index in EDGAR's layout. Times are UTC, as in the real API.
MAIN = {
    "cik": "1045810",
    "name": "TEST CORP",
    "filings": {
        "recent": {
            "accessionNumber": [
                "0000000001-26-000004",
                "0000000001-26-000003",
                "0000000001-26-000002",
                "0000000001-26-000001",
            ],
            "filingDate": ["2026-12-09", "2026-12-09", "2026-12-09", "2026-12-08"],
            "reportDate": ["2026-10-26", "2026-12-09", "2026-12-08", "2026-12-04"],
            "acceptanceDateTime": [
                "2026-12-09T21:39:34.000Z",  # 16:39 ET
                "2026-12-09T21:45:00.000Z",  # 16:45 ET
                "2026-12-08T23:15:00.000Z",  # 18:15 ET the evening before (after 17:30)
                "2026-12-08T22:00:00.000Z",
            ],
            "form": ["10-Q", "8-K", "8-K", "4"],
            "items": ["", "5.02,9.01", "5.02", ""],
            "primaryDocument": ["q.htm", "a.htm", "b.htm", "f4.xml"],
        },
        "files": [{"name": "CIK0001045810-submissions-001.json", "filingCount": 2}],
    },
}
PAGE = {  # older filings; the second row repeats a recent one
    "accessionNumber": ["0000000001-98-000001", "0000000001-26-000002"],
    "filingDate": ["1998-03-06", "2026-12-09"],
    "reportDate": ["", "2026-12-08"],
    "acceptanceDateTime": ["1998-03-06T05:00:00.000Z", "2026-12-08T23:15:00.000Z"],
    "form": ["8-K", "8-K"],
    "items": ["", "5.02"],
    "primaryDocument": ["c.txt", "b.htm"],
}
FACTS = {
    "cik": 1045810,
    "entityName": "TEST CORP",
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        {
                            "start": "2026-07-27",
                            "end": "2026-10-25",
                            "val": 100,
                            "fy": 2027,
                            "fp": "Q3",
                            "form": "10-Q",
                            "accn": "0000000001-26-000004",
                            "filed": "2026-12-09",
                            "frame": "CY2026Q3",
                        },
                        {
                            "start": "2025-07-28",
                            "end": "2025-10-26",
                            "val": 80,
                            "fy": 2026,
                            "fp": "Q3",
                            "form": "10-Q",
                            "accn": "0000000001-25-000009",
                            "filed": "2025-11-19",
                        },
                    ]
                }
            }
        },
        "dei": {
            "EntityCommonStockSharesOutstanding": {
                "units": {
                    "shares": [
                        {
                            "end": "2026-11-20",
                            "val": 24000000000,
                            "fy": 2027,
                            "fp": "Q3",
                            "form": "10-Q",
                            "accn": "0000000001-26-000004",
                            "filed": "2026-12-09",
                        }
                    ]
                }
            }
        },
    },
}


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def test_cik10():
    assert sec.cik10(1045810) == "0001045810"
    assert sec.cik10("CIK1045810") == "0001045810"
    assert sec.cik10(" 0001045810 ") == "0001045810"
    for bad in ("abc", "12345678901", "1.5", ""):
        with pytest.raises(ValueError):
            sec.cik10(bad)


@pytest.mark.parametrize(
    ("filing_date", "accepted", "expected"),
    [
        # accepted 16:39:34 ET on the filing date: public at acceptance
        ("2026-12-09", "2026-12-09T21:39:34Z", "2026-12-09T21:39:34Z"),
        # accepted 18:15 ET, after the cut-off, filing date next day: 06:00 ET that day
        ("2026-12-09", "2026-12-08T23:15:00Z", "2026-12-09T11:00:00Z"),
        # unknown acceptance time: 22:00 ET on the filing date
        ("2026-12-09", None, "2026-12-10T03:00:00Z"),
        # midnight-ET placeholder on old filings (EST): treated as unknown
        ("1998-03-06", "1998-03-06T05:00:00Z", "1998-03-07T03:00:00Z"),
        # midnight-ET placeholder in summer (EDT)
        ("2005-07-01", "2005-07-01T04:00:00Z", "2005-07-02T02:00:00Z"),
    ],
)
def test_filing_available_at(filing_date, accepted, expected):
    acceptance = utc(accepted) if accepted else pd.NaT
    assert sec.filing_available_at(pd.Timestamp(filing_date), acceptance) == utc(expected)


def test_parse_filings_merges_pages_and_dedupes():
    filings = sec.parse_filings(MAIN, [PAGE])
    assert len(filings) == 5
    assert filings["accession"].is_unique
    assert filings["available_at"].is_monotonic_increasing
    old = filings.set_index("accession").loc["0000000001-98-000001"]
    assert old["available_at"] == utc("1998-03-07T03:00:00Z")
    assert pd.isna(old["report_date"])
    late = filings.set_index("accession").loc["0000000001-26-000002"]
    assert late["available_at"] == utc("2026-12-09T11:00:00Z")


def test_parse_company_facts():
    facts = sec.parse_company_facts(FACTS)
    assert len(facts) == 3
    shares = facts.loc[facts["concept"] == "EntityCommonStockSharesOutstanding"].iloc[0]
    assert pd.isna(shares["start"])
    assert shares["value"] == 24e9
    assert str(facts["fy"].dtype) == "Int64"


def test_facts_become_public_with_their_filing():
    facts = sec.parse_company_facts(FACTS)
    pit = sec.facts_to_pit(facts, sec.parse_filings(MAIN, [PAGE])).set_index("field")
    revenue = pit.loc["us-gaap:Revenues[USD]"].set_index("period_end")["available_at"]
    # In the filing index: the 10-Q's acceptance time.
    assert revenue[pd.Timestamp("2026-10-25")] == utc("2026-12-09T21:39:34Z")
    # Not in the index: 22:00 ET on the filing date.
    assert revenue[pd.Timestamp("2025-10-26")] == utc("2025-11-20T03:00:00Z")
    assert pit.loc["dei:EntityCommonStockSharesOutstanding[shares]", "entity"] == "CIK0001045810"
    assert pit.loc["dei:EntityCommonStockSharesOutstanding[shares]", "filed"] == pd.Timestamp(
        "2026-12-09"
    )

    without_index = sec.facts_to_pit(facts)
    assert without_index["available_at"].tolist() == [
        utc("2025-11-20T03:00:00Z"),  # filed 2025-11-19, 22:00 ET
        utc("2026-12-10T03:00:00Z"),  # filed 2026-12-09, 22:00 ET (two facts)
        utc("2026-12-10T03:00:00Z"),
    ]


def test_events_count_same_day_filings_in_order_of_availability():
    events = sec.filings_to_events(sec.parse_filings(MAIN, [PAGE]), 1045810)
    assert not events["field"].str.startswith("sec:4").any()  # Form 4 isn't an event form
    assert set(events["field"]) == {
        "sec:8-K",
        "sec:8-K:item:5.02",
        "sec:8-K:item:9.01",
        "sec:10-Q",
    }
    noon = store.as_of(events, utc("2026-12-09T17:00:00Z"))  # 12:00 ET
    evening = store.as_of(events, utc("2026-12-09T23:00:00Z"))  # 18:00 ET
    value = lambda snap, field: snap.loc[snap["field"] == field].set_index("period_end")["value"]  # noqa: E731
    day = pd.Timestamp("2026-12-09")
    assert value(noon, "sec:8-K:item:5.02")[day] == 1
    assert value(evening, "sec:8-K:item:5.02")[day] == 2
    assert value(evening, "sec:8-K")[day] == 2
    assert value(evening, "sec:10-Q")[day] == 1
    assert value(evening, "sec:8-K")[pd.Timestamp("1998-03-06")] == 1


@responses.activate
def test_client_fetches_extra_pages_with_the_declared_user_agent():
    responses.get("https://data.sec.gov/submissions/CIK0001045810.json", json=MAIN)
    responses.get("https://data.sec.gov/submissions/CIK0001045810-submissions-001.json", json=PAGE)
    responses.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json", json=FACTS)
    client = sec.SecClient(user_agent=UA)
    assert len(client.filings("1045810")) == 5
    assert client.company_facts(1045810)["entityName"] == "TEST CORP"
    assert [c.request.headers["User-Agent"] for c in responses.calls] == [UA] * 3


@responses.activate
def test_client_rejects_unexpected_page_names():
    bad = {**MAIN, "filings": {**MAIN["filings"], "files": [{"name": "../other.json"}]}}
    responses.get("https://data.sec.gov/submissions/CIK0001045810.json", json=bad)
    with pytest.raises(ValueError, match="page name"):
        sec.SecClient(user_agent=UA).submissions(1045810)


def test_client_requires_a_declared_contact(monkeypatch):
    monkeypatch.delenv(config.ENV_SEC_USER_AGENT, raising=False)
    with pytest.raises(config.ConfigError):
        sec.SecClient()
    monkeypatch.setenv(config.ENV_SEC_USER_AGENT, "no contact here")
    with pytest.raises(config.ConfigError):
        sec.SecClient()
    monkeypatch.setenv(config.ENV_SEC_USER_AGENT, UA)
    assert sec.SecClient().http.session.headers["User-Agent"] == UA
