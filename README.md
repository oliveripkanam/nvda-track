# nvda-track

A personal tool that tracks NVIDIA (NVDA) and suggests how much of it to hold. It is built so
that every suggestion can be checked against what was actually knowable at the time.

> **Not financial advice.** This is one person's research project. Its signals can be wrong,
> and past results don't predict future returns.

The design, evidence and validation plan are in [PLAN.md](PLAN.md).

## Status

- **Done:** project scaffold (Phase 0). Phase 1 for the five sources that need no account:
  the point-in-time store, connectors, a full-history download and a data-quality report.
  Phase 2, the validation harness, with its calibration on synthetic markets
  ([docs/calibration.md](docs/calibration.md)). Phase 3, the baseline rules on the 49
  industry portfolios and on NVDA over the development period
  ([docs/baselines.md](docs/baselines.md)). Phase 4, the pre-registration that freezes the
  models, tests and pass/fail rules before any model is fitted
  ([docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), timestamped with OpenTimestamps).
- **In progress:** Phase 5, the pre-registered models on the development data. The code is
  done; the run happens on GitHub Actions and writes [docs/models.md](docs/models.md).
  Phase 6, the one-time holdout test: the runner is written and tested on synthetic markets;
  it runs once phase 5's results are committed.
- **Not yet:** the sources that need free accounts (Tiingo, Alpaca), and with them the
  semiconductor universe (U2); alerts and the website.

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
  validation/      how a signal earns trust: CPCV and walk-forward splits, Clark-West and
                   Diebold-Mariano tests, SPA/StepM, deflated Sharpe ratio, PBO, block
                   bootstrap, power, the trial registry, and synthetic markets to test them on
  universes.py     research universes as daily returns, cut at the end of development
  schedule.py      weekly decisions, trades and holding periods
  baselines.py     the fixed baseline rules
  backtest.py      scoring rules by timing value, and the random-timing control
  baseline_report.py  the baseline report and its trial records
  features.py, labels.py, dataset.py  the modelling table: features and 13-week labels
  models.py, decision.py, strategies.py  the model menu, forecasts to positions, the trials
  experiment.py    CPCV and walk-forward fitting, in parallel processes
  model_report.py  the development run: selection, criteria D1-D6 and the report
  holdout.py       the one-time holdout test (H-a to H-d) and the routing decision
  snapshot.py      digests of the downloaded data, so later runs can prove they used the same
research/tests/    offline tests on synthetic data, plus opt-in live checks
docs/              generated reports with summary statistics only, never data
docs/results/      the trial registry (every configuration evaluated, hash-chained), the
                   machine-readable results and the data's digests
```

## Setup

Python 3.12 or later (CI uses 3.13).

```
python -m venv .venv
.venv\Scripts\activate            # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest                            # offline tests (about a minute)
pytest -m "not live and not slow" # the same without the synthetic calibration runs
pytest -m live                    # checks the real data sources are reachable and unchanged
```

To regenerate the calibration report (about 10 minutes):

```
python -m nvtrack.validation.calibration --out docs/calibration.md
```

To regenerate the baseline report from the downloaded data (about a minute; it also records
any configuration the trial registry doesn't have yet):

```
python -m nvtrack.baseline_report --out docs/baselines.md
```

## Heavy runs (GitHub Actions)

Model fitting takes the whole machine for a while, so it runs on GitHub's servers, not on a
laptop. The `research` workflow downloads the data itself, runs the step and commits only the
report, its machine-readable results, the trial registry and the data's digests:

```
gh workflow run research.yml -f step=development   # phase 5: writes docs/models.md
gh workflow run research.yml -f step=holdout       # phase 6, once: writes docs/holdout.md
gh run watch                                       # follow it
```

Each step runs once. The holdout step uses the development run's data from the Actions cache,
which GitHub deletes after 7 days without use, so it must run within 7 days of the development
run.

FRED refuses its keyless download from GitHub's servers, so the workflow needs a free FRED API
key ([get one](https://fredaccount.stlouisfed.org/apikeys)) stored as the repository secret
`FRED_API_KEY` (Settings, Secrets and variables, Actions). Only the download step sees it.

The downloaded data stay in the Actions cache (readable only by this repository's workflows),
so the holdout run uses exactly the same files. Each run also keeps its outputs as a workflow
artifact for 90 days, in case the commit can't be pushed.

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
| `NVTRACK_FRED_API_KEY` | FRED through its API instead of the keyless download (optional locally; needed on GitHub's servers) | 32 lowercase letters and digits |

Set these as environment variables in your shell. The code reads them at run time; they are
never written to the repository. Errors and log lines show the FRED key as `***`.

## Data policy

The repository holds code, not data. Several sources allow personal use only, so `data/` and
data files are gitignored, and a test fails if one is ever tracked.

This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of
St. Louis.
