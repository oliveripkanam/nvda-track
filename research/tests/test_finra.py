import pandas as pd
import pytest
import responses

from nvtrack.connectors import finra

HEADER = [
    "accountingYearMonthNumber",
    "symbolCode",
    "issueName",
    "issuerServicesGroupExchangeCode",
    "marketClassCode",
    "currentShortPositionQuantity",
    "previousShortPositionQuantity",
    "stockSplitFlag",
    "averageDailyVolumeQuantity",
    "daysToCoverQuantity",
    "revisionFlag",
    "changePercent",
    "changePreviousNumber",
    "settlementDate",
]
# Synthetic rows in FINRA's layout.
ROWS = [
    [
        "20261130",
        "TEST",
        "Test Corp Common Stock",
        "R",
        "NNM",
        "1500",
        "1000",
        "",
        "3000",
        "1.00",
        "",
        "50.00",
        "500",
        "2026-11-30",
    ],
    [
        "20261130",
        "DEMO",
        "Demo Inc",
        "A",
        "NYSE",
        "200",
        "250",
        "",
        "50",
        "4.00",
        "",
        "-20.00",
        "-50",
        "2026-11-30",
    ],
]


def unquoted() -> str:
    return "\n".join("|".join(r) for r in [HEADER, *ROWS]) + "\n"


def quoted() -> str:
    cell = lambda v: f'"{v}"' if v else ""  # noqa: E731  (FINRA leaves empty fields unquoted)
    return "\n".join("|".join(cell(v) for v in r) for r in [HEADER, *ROWS]) + "\n"


def et(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York").tz_convert("UTC")


def test_quoted_and_unquoted_files_parse_the_same():
    a, b = finra.parse_short_interest(quoted()), finra.parse_short_interest(unquoted())
    pd.testing.assert_frame_equal(a, b)
    row = a.set_index("symbol").loc["TEST"]
    assert row["short_interest"] == 1500.0
    assert row["avg_daily_volume"] == 3000.0
    assert row["settlement_date"] == pd.Timestamp("2026-11-30")


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="missing columns"):
        finra.parse_short_interest("symbolCode|settlementDate\nTEST|2026-11-30\n")


def test_literal_quotes_in_unquoted_files_are_kept():
    # The real 2018-03-29 file has the issue name "ELEMENTS ""Dogs of the Dow"" (unbalanced).
    name = '"ELEMENTS ""Dogs of the Dow""'
    text = unquoted().replace("Demo Inc", name)
    row = finra.parse_short_interest(text).set_index("symbol").loc["DEMO"]
    assert row["issue_name"] == name
    assert row["short_interest"] == 200.0


def test_escaped_quotes_in_quoted_files_are_unescaped():
    text = quoted().replace('"Demo Inc"', '"ELEMENTS ""Dogs"" ETN"')
    row = finra.parse_short_interest(text).set_index("symbol").loc["DEMO"]
    assert row["issue_name"] == 'ELEMENTS "Dogs" ETN'


@pytest.mark.parametrize("make", [unquoted, quoted])
def test_rows_with_the_wrong_number_of_fields_raise(make):
    lines = make().splitlines()
    with pytest.raises(ValueError, match="wrong number of fields at lines \\[2\\]"):
        finra.parse_short_interest("\n".join([lines[0], lines[1] + "|extra", lines[2]]))
    with pytest.raises(ValueError, match="wrong number of fields at lines \\[3\\]"):
        finra.parse_short_interest("\n".join([lines[0], lines[1], lines[2].rsplit("|", 1)[0]]))


def test_unparseable_stored_fields_raise():
    with pytest.raises(ValueError):
        finra.parse_short_interest(unquoted().replace("|1500|", "|n/a|"))


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2026-11-01", "2026-11-30", ["2026-11-13", "2026-11-30"]),
        ("2026-05-01", "2026-05-31", ["2026-05-15", "2026-05-29"]),
        # From FINRA's archived 2019 and 2020 schedules:
        ("2019-06-01", "2019-06-30", ["2019-06-14", "2019-06-28"]),
        ("2020-03-01", "2020-03-31", ["2020-03-13", "2020-03-31"]),
        ("2020-02-01", "2020-02-29", ["2020-02-14", "2020-02-28"]),
    ],
)
def test_settlement_date_candidates(start, end, expected):
    got = finra.settlement_date_candidates(start, end)
    assert [d.strftime("%Y-%m-%d") for d in got] == expected


@pytest.mark.parametrize(
    ("settlement", "published"),
    [
        # FINRA 2026 schedule (publication date)
        ("2026-11-13", "2026-11-24"),
        # Archived 2018-2020 schedules (exchange receipt date)
        ("2018-11-15", "2018-11-27"),  # Thanksgiving
        ("2019-04-15", "2019-04-25"),  # Good Friday: NYSE closed, federal open
        ("2019-06-28", "2019-07-10"),  # Independence Day
        ("2020-06-30", "2020-07-10"),  # observed Independence Day
        ("2020-08-31", "2020-09-10"),  # Labor Day
    ],
)
def test_availability_matches_finras_published_schedule(settlement, published):
    expected = et(f"{published} 23:59:59")
    assert finra.short_interest_available_at(pd.Timestamp(settlement)) == expected


def test_availability_is_late_not_early_when_the_nyse_closed_unexpectedly():
    # FINRA's receipt date was 2018-12-11; the NYSE closed on 5 December 2018, so the
    # 7th session is 12 December: one day late, never early.
    expected = et("2018-12-12 23:59:59")
    assert finra.short_interest_available_at(pd.Timestamp("2018-11-30")) == expected


def test_to_pit_rows():
    pit = finra.short_interest_to_pit(finra.parse_short_interest(unquoted()), symbols=["TEST"])
    assert set(pit["entity"]) == {"TEST"}
    assert set(pit["field"]) == {"short_interest", "avg_daily_volume", "days_to_cover"}
    assert set(pit["available_at"]) == {et("2026-12-09 23:59:59")}
    assert set(pit["source_ref"]) == {"shrt20261130.csv"}
    assert len(finra.short_interest_to_pit(finra.parse_short_interest(unquoted()))) == 6


@responses.activate
def test_client_returns_none_for_missing_files():
    url = "https://cdn.finra.org/equity/otcmarket/biweekly/"
    responses.get(url + "shrt20261130.csv", body=quoted())
    responses.get(url + "shrt20261129.csv", status=403)
    client = finra.FinraClient()
    assert len(client.fetch_short_interest("2026-11-30")) == 2
    assert client.fetch_short_interest("2026-11-29") is None


@responses.activate
def test_client_checks_the_settlement_date_inside_the_file():
    url = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt20261113.csv"
    responses.get(url, body=quoted())
    with pytest.raises(ValueError, match="other settlement dates"):
        finra.FinraClient().fetch_short_interest("2026-11-13")
