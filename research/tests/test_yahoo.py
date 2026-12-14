import pandas as pd
import pytest
import responses
from responses import matchers

from nvtrack.connectors import yahoo


def stamp(text: str) -> int:
    return int(pd.Timestamp(text, tz="America/New_York").timestamp())


OPEN = [stamp("2026-12-10 09:30"), stamp("2026-12-11 09:30"), stamp("2026-12-14 09:30")]
PAYLOAD = {  # synthetic, in the chart API's layout
    "chart": {
        "result": [
            {
                "meta": {"symbol": "TEST", "exchangeTimezoneName": "America/New_York"},
                "timestamp": OPEN,
                "events": {
                    "dividends": {str(OPEN[1]): {"amount": 0.01, "date": OPEN[1]}},
                    "splits": {
                        str(OPEN[0]): {
                            "date": OPEN[0],
                            "numerator": 4,
                            "denominator": 1,
                            "splitRatio": "4:1",
                        }
                    },
                },
                "indicators": {
                    "quote": [
                        {
                            "open": [1.0, 2.0, 3.0],
                            "high": [1.6, 2.6, 3.6],
                            "low": [0.9, 1.9, 2.9],
                            "close": [1.5, None, 3.5],
                            "volume": [100, 200, 300],
                        }
                    ],
                    "adjclose": [{"adjclose": [1.4, None, 3.5]}],
                },
            }
        ],
        "error": None,
    }
}


def test_parse_chart():
    data = yahoo.parse_chart(PAYLOAD)
    bars = data.bars
    assert bars["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-10", "2026-12-14"]
    assert bars["close"].tolist() == [1.5, 3.5]
    assert bars["adjclose"].tolist() == [1.4, 3.5]
    assert bars["available_at"].tolist() == [
        pd.Timestamp("2026-12-10 21:30", tz="UTC"),
        pd.Timestamp("2026-12-14 21:30", tz="UTC"),
    ]
    assert data.dividends["date"].tolist() == [pd.Timestamp("2026-12-11")]
    assert data.dividends["amount"].tolist() == [0.01]
    assert data.splits[["numerator", "denominator"]].iloc[0].tolist() == [4.0, 1.0]


def test_error_payloads_raise():
    with pytest.raises(yahoo.YahooError, match="Not Found"):
        yahoo.parse_chart({"chart": {"result": None, "error": {"code": "Not Found"}}})
    with pytest.raises(yahoo.YahooError, match="no result"):
        yahoo.parse_chart({"chart": {"result": [], "error": None}})
    foreign = {"chart": {"result": [{"meta": {"exchangeTimezoneName": "Asia/Taipei"}}]}}
    with pytest.raises(yahoo.YahooError, match="New York"):
        yahoo.parse_chart(foreign)


def test_mismatched_lengths_raise():
    broken = {"chart": {"result": [{**PAYLOAD["chart"]["result"][0], "timestamp": OPEN[:2]}]}}
    with pytest.raises(yahoo.YahooError, match="values for 2 timestamps"):
        yahoo.parse_chart(broken)


@responses.activate
def test_daily_keeps_only_bars_public_at_now():
    now = pd.Timestamp("2026-12-14 16:00", tz="America/New_York")  # before today's bar is public
    params = {
        "period1": str(stamp("2026-12-01 00:00") - 5 * 3600),  # midnight UTC
        "period2": str(int(now.timestamp())),
        "interval": "1d",
        "events": "div,splits",
        "includeAdjustedClose": "true",
    }
    responses.get(
        "https://query1.finance.yahoo.com/v8/finance/chart/TEST",
        json=PAYLOAD,
        match=[matchers.query_param_matcher(params)],
    )
    data = yahoo.YahooClient().daily("TEST", "2026-12-01", now=now)
    assert data.bars["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-10"]
    with pytest.raises(ValueError, match="timezone-aware"):
        yahoo.YahooClient().daily("TEST", "2026-12-01", now=pd.Timestamp("2026-12-14"))
