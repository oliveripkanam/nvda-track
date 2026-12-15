import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import responses

from nvtrack.connectors import french

# Synthetic file in the library's layout.
TEXT = """This file was created using the 202610 CRSP database.
It contains value- and equal-weighted returns for 49 industry portfolios.

  Average Value Weighted Returns -- Daily
         ,Agric,Chips,Other
19260701,   0.56,  -0.07,   1.00
19260702, -99.99,   0.25,  -0.50

  Average Equal Weighted Returns -- Daily
         ,Agric,Chips,Other
19260701,   0.10,   0.20,   0.30
19260702,   0.40,   -999,   0.60
"""


def zipped(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_parse_sections_converts_percent_and_missing_codes():
    sections = french.parse_daily_sections(TEXT)
    assert set(sections) == {"value_weighted", "equal_weighted"}
    vw, ew = sections["value_weighted"], sections["equal_weighted"]
    assert list(vw.columns) == ["Agric", "Chips", "Other"]
    assert vw.loc[pd.Timestamp("1926-07-01"), "Chips"] == pytest.approx(-0.0007)
    assert np.isnan(vw.loc[pd.Timestamp("1926-07-02"), "Agric"])
    assert np.isnan(ew.loc[pd.Timestamp("1926-07-02"), "Chips"])
    assert str(vw.index.dtype) == "datetime64[us]"


def test_malformed_rows_raise():
    with pytest.raises(ValueError, match="malformed"):
        french.parse_daily_sections(TEXT.replace("19260701,   0.56,", "19260701,,"))
    with pytest.raises(ValueError, match="no return sections"):
        french.parse_daily_sections("nothing here\n")


def test_zip_must_hold_exactly_one_csv():
    assert french.read_zip_text(zipped({"49_Industry_Portfolios_Daily.csv": TEXT})) == TEXT
    with pytest.raises(ValueError, match="one CSV"):
        french.read_zip_text(zipped({"a.csv": TEXT, "b.CSV": TEXT}))


@responses.activate
def test_client_downloads_and_parses():
    responses.get(french.URL_49_INDUSTRIES_DAILY, body=zipped({"x.csv": TEXT}))
    sections = french.FrenchClient().industries_49_daily()
    assert len(sections["value_weighted"]) == 2


# Synthetic monthly factors file in the library's layout (monthly table, then annual).
FACTORS = """This file was created using the 202610 CRSP database.
The 1-month TBill rate data until 202405 are from Ibbotson Associates.

,Mkt-RF,SMB,HML,RF
192607,   2.89,  -2.42,  -2.75,   0.22
192608,   2.64,  -1.44,   4.13,   0.25
192609,   0.38,  -1.36,   0.05,   0.23

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
  1927,  29.44,  -3.05,  -3.36,   3.12
"""


def test_monthly_factors_read_only_the_monthly_table():
    factors = french.parse_monthly_factors(FACTORS)
    assert list(factors.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert list(factors.index) == list(pd.to_datetime(["1926-07-01", "1926-08-01", "1926-09-01"]))
    assert factors.loc[pd.Timestamp("1926-08-01"), "RF"] == pytest.approx(0.0025)
    assert str(factors.index.dtype) == "datetime64[us]"


def test_monthly_factors_reject_gaps_and_bad_rows():
    with pytest.raises(ValueError, match="consecutive"):
        french.parse_monthly_factors(FACTORS.replace("192608,", "192610,"))
    with pytest.raises(ValueError, match="malformed"):
        french.parse_monthly_factors(FACTORS.replace("192608,   2.64,", "192608,,"))
    with pytest.raises(ValueError, match="columns"):
        french.parse_monthly_factors(FACTORS.replace(",Mkt-RF,SMB,HML,RF", ",Mkt,SMB,HML,RF", 1))


def test_daily_risk_free_compounds_to_the_monthly_rate():
    monthly = pd.Series(
        [0.0022, 0.0025], index=pd.to_datetime(["1926-07-01", "1926-08-01"]).as_unit("us")
    )
    july = pd.bdate_range("1926-07-01", "1926-07-31")  # 22 weekdays
    august = pd.bdate_range("1926-08-02", "1926-08-31")  # 22 weekdays, minus one below
    sessions = july.append(august.delete(5)).as_unit("us")
    rf = french.daily_risk_free(monthly, sessions)
    assert (1 + rf[july]).prod() - 1 == pytest.approx(0.0022, rel=1e-12)
    assert (1 + rf[sessions[sessions.month == 8]]).prod() - 1 == pytest.approx(0.0025, rel=1e-12)
    assert rf[july].nunique() == 1
    # a month without a rate is NaN, not a guess
    later = french.daily_risk_free(monthly, pd.DatetimeIndex(["1926-09-01"]).as_unit("us"))
    assert later.isna().all()
    with pytest.raises(ValueError, match="sorted"):
        french.daily_risk_free(monthly, sessions[::-1])


@responses.activate
def test_client_downloads_the_monthly_factors():
    responses.get(
        french.URL_FACTORS_MONTHLY, body=zipped({"F-F_Research_Data_Factors.csv": FACTORS})
    )
    assert len(french.FrenchClient().factors_monthly()) == 3


# Synthetic daily factors file in the library's layout.
DAILY_FACTORS = """This file was created using the 202610 Bloomberg database.
Missing data are indicated by -99.99.

,Mkt-RF,SMB,HML,RF
19900702,   0.51,  -0.12,   0.20,   0.03
19900703, -99.99,   0.10,  -0.05,   0.03
19900704,  -1.25,   0.04,   0.11,   0.03

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""


def test_daily_factors_convert_percent_and_missing_codes():
    factors = french.parse_daily_factors(DAILY_FACTORS)
    assert list(factors.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert list(factors.index) == list(pd.to_datetime(["1990-07-02", "1990-07-03", "1990-07-04"]))
    assert factors.loc[pd.Timestamp("1990-07-04"), "Mkt-RF"] == pytest.approx(-0.0125)
    assert np.isnan(factors.loc[pd.Timestamp("1990-07-03"), "Mkt-RF"])
    assert str(factors.index.dtype) == "datetime64[us]"


def test_daily_factors_reject_bad_files():
    with pytest.raises(ValueError, match="malformed"):
        french.parse_daily_factors(DAILY_FACTORS.replace("19900702,   0.51,", "19900702,,"))
    with pytest.raises(ValueError, match="columns"):
        french.parse_daily_factors(DAILY_FACTORS.replace(",Mkt-RF,", ",Mkt,", 1))
    with pytest.raises(ValueError, match="increasing"):
        french.parse_daily_factors(DAILY_FACTORS.replace("19900703", "19900702"))
    with pytest.raises(ValueError, match="no daily rows"):
        french.parse_daily_factors(",Mkt-RF,SMB,HML,RF\nend\n")


@responses.activate
def test_client_downloads_daily_factors_by_region():
    for name in french.DAILY_FACTOR_FILES.values():
        responses.get(french._FTP + name, body=zipped({"x.csv": DAILY_FACTORS}))
    client = french.FrenchClient()
    for region in french.DAILY_FACTOR_FILES:
        assert len(client.factors_daily(region)) == 3
    with pytest.raises(ValueError, match="unknown region"):
        client.factors_daily("mars")
