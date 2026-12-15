# nvda-track

A personal tool that tracks NVIDIA (NVDA) and suggests how much of it to hold. It is built so
that every suggestion can be checked against what was actually knowable at the time.

> **Not financial advice.** This is one person's research project. Its signals can be wrong,
> and past results don't predict future returns.

The design, evidence and validation plan are in [PLAN.md](PLAN.md).

## Status

- **Done:** project scaffold (Phase 0). Phase 1 for the five sources that need no account:
  the point-in-time store, connectors, a full-history download and a data-quality report.
- **Not yet:** the sources that need free accounts (Tiingo, Alpaca), the validation harness,
  models, alerts and the website.

## Layout

```
research/nvtrack/
  config.py        settings from environment variables
  http.py          HTTP client: retries, rate limits, declared User-Agent
  marketcal.py     NYSE calendar and the rules for when data counts as public
  pit/             point-in-time store: every value carries the moment it became public
  connectors/      SEC EDGAR, FRED, FINRA short interest, Ken French library, Yahoo prices
  ingest.py        downloads every source into the local data folder
  quality.py       data-quality checks and the coverage report
research/tests/    offline tests on synthetic data, plus opt-in live checks
```

## Setup

Python 3.12 or later (CI uses 3.13).

```
python -m venv .venv
.venv\Scripts\activate            # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest                            # offline tests
pytest -m live                    # checks the real data sources are reachable and unchanged
```

## Data

```
python -m nvtrack.ingest          # download everything (about 230 MB, a few minutes)
python -m nvtrack.quality         # check it; writes data/reports/coverage.md
```

SEC data needs `NVTRACK_SEC_USER_AGENT` (below); without it that source is skipped.

## Settings

| Variable | Used for | Example |
|---|---|---|
| `NVTRACK_SEC_USER_AGENT` | SEC EDGAR, which requires a declared contact | `nvda-track Jane Doe jane@example.com` |
| `NVTRACK_USER_AGENT` | other sources (optional; include a contact) | `nvda-track/0.1 (jane@example.com)` |
| `NVTRACK_DATA_DIR` | where downloaded data is stored (optional) | `./data` (the default) |

Set these as environment variables in your shell. The code reads them at run time; they are
never written to the repository.

## Data policy

The repository holds code, not data. Several sources allow personal use only, so `data/` and
data files are gitignored, and a test fails if one is ever tracked.
