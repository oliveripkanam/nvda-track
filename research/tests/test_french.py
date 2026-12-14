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
