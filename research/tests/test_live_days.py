import datetime as dt

import pandas as pd

from nvtrack.live.days import written


def test_days_are_written_as_the_website_writes_them():
    # web/src/format.ts, formatDay: no leading zero on the day
    assert written(pd.Timestamp("2026-12-04")) == "4 Dec 2026"
    assert written(pd.Timestamp("2026-12-04"), weekday=True) == "Fri 4 Dec 2026"
    assert written(pd.Timestamp("2026-12-11"), weekday=True) == "Fri 11 Dec 2026"
    assert written(dt.date(2027, 1, 8)) == "8 Jan 2027"
