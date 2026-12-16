# nvda-track

A personal tool that tracks NVIDIA (NVDA). It was built to suggest how much of it to hold,
with every suggestion checked against what was actually knowable at the time. No buy or sell
rule passed those checks (see Status), so instead it watches your own rules on each lot and
forecasts the risk of a big fall.

> **Not financial advice.** This is one person's research project. Its forecasts can be
> wrong, and past results don't predict future returns.

The design, evidence and validation plan are in [PLAN.md](PLAN.md).

## Status

- **Done:**
  - Phase 0, the project scaffold.
  - Phase 1 for the five sources that need no account: the point-in-time store, connectors,
    a full-history download and a data-quality report.
  - Phase 2, the validation harness, with its calibration on synthetic markets
    ([docs/calibration.md](docs/calibration.md)).
  - Phase 3, the baseline rules on the 49 industry portfolios and on NVDA over the
    development period ([docs/baselines.md](docs/baselines.md)).
  - Phase 4, the pre-registration that froze the models, tests and pass/fail rules before
    any model was fitted ([docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), timestamped
    with OpenTimestamps).
  - Phase 5, the models on the development data ([docs/models.md](docs/models.md)).
  - Phase 6, the one-time holdout test ([docs/holdout.md](docs/holdout.md)).
- **Result:** no buy or sell rule beat its benchmark, so the site runs in "no validated
  edge" mode and makes no buy or sell calls. It shows the prices, checks your own rules on
  each lot and gives risk figures. One forecast passed: the chance that NVDA closes more than
  20% below its highest close since the forecast, within the next 13 weeks. It is shown as a
  calibrated probability, validated on 49 US industries and three other regions, not on NVDA
  alone. The forecast of beating T-bills over 13 weeks failed, so the site shows only how
  often that has happened, labelled "no validated skill".
- **Live since 16 Dec 2026:** phase 7, the daily job (below, "Daily job"), whose gate is two
  weeks of clean runs, to 30 Dec 2026; and phase 8, the website (below, "Website"), at
  https://oliveripkanam.github.io/nvda-track/. Not set up yet, and both optional: Telegram,
  for alerts on your phone, and healthchecks.io, which emails you if the job stops running.
- **Later:** Tier B on the semiconductor universe (U2), which the Tiingo account now allows.
  An amendment must fix its features, models and criteria before any U2 data is examined
  ([docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) §11).

## Layout

```
research/nvtrack/
  config.py        settings from environment variables
  http.py          HTTP client: retries, rate limits, declared User-Agent
  marketcal.py     NYSE calendar and the rules for when data counts as public
  pit/             point-in-time store: every value carries the moment it became public
  connectors/      SEC EDGAR, FRED, FINRA short interest, Ken French library, and prices from
                   Yahoo, Tiingo and Alpaca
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
  live/            the daily job: daily.py runs it; prices.py checks the closes; rules.py
                   checks your rules and the market events; model.py and risk.py give the
                   drawdown forecast and risk figures; ledger.py keeps the hash chain;
                   notify.py sends Telegram alerts and healthchecks.io pings; supabase.py
                   talks to the database
research/tests/    offline tests on synthetic data, plus opt-in live checks
supabase/          the website's database: migrations/ (tables, row-level security, grants,
                   the ledger's append-only rules) and tests/ (pgTAP tests of all of that)
web/               the website: src/ (TypeScript, built with Vite), tests/ (unit tests),
                   e2e/ (the whole site on a phone-sized browser, with made-up data)
docs/              generated reports with summary statistics only, never data
docs/results/      the trial registry (every configuration evaluated, hash-chained), the
                   machine-readable results, the data's digests and the drawdown model
.github/workflows/ ci (tests), research (heavy runs), daily (the daily job), pages (the site)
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
pytest -m database                # the daily job against a local Supabase, as CI runs it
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

After the holdouts, `-f step=display-model` saved the drawdown model for the daily job
([docs/results/display_model.json](docs/results/display_model.json)). As pre-registered, it
is refitted once a year on fresh data: the workflow checks every Saturday and refits once the
file's `next_refit` date (2027-01-08) has come. If the refit is three days late, the daily
job sends an alert.

## Daily job

[.github/workflows/daily.yml](.github/workflows/daily.yml) runs `python -m nvtrack.live.daily`
on GitHub's servers twice each evening, at about 17:47 and 20:17 New York time (an hour later
in summer). Each run:

- fetches NVDA's closes from Tiingo, Yahoo and Alpaca and publishes a close only when two
  sources agree on it within 0.5%. A jump of more than 20% that looks like a share split
  nobody has recorded yet waits, so it can't set off your stop losses (see below);
- checks each open lot's stop loss, trailing stop and take profit at the close, and watches
  NVDA for a daily move over 3 times its typical one (over the last 63 sessions) and for
  falls of 20%, 30%, 40% and 50% below its highest close of the past year;
- once a week has closed, records the drawdown forecast and the risk figures in the
  hash-chained ledger, and commits the chain's length and last hash to this repository's
  `ledger` branch, so the record can't be quietly rewritten (the branch holds no data),
  and, for each forecast whose 13 weeks are over, works out whether the fall it gave a chance
  of happened;
- sends what it found to Telegram, and pings healthchecks.io, which alerts you if a run
  fails or none arrives.

A second run on the same evening finds everything done and sends nothing new. A missing close
is reported only by the later run, once Tiingo has had time to publish it. The public log
shows counts and statuses only, never your lots, alerts or prices. Until the Supabase secrets
exist, the workflow does nothing.

### Setting it up (every account is free)

1. **Supabase**, the website's database. Create a project at
   [supabase.com](https://supabase.com). Open its SQL Editor, paste in the whole of
   [supabase/migrations/20261215120000_initial_schema.sql](supabase/migrations/20261215120000_initial_schema.sql)
   and run it. Its URL (`https://<project ref>.supabase.co`) is in the project's Connect
   dialog. Copy a secret key (`sb_secret_...`) from Settings, API Keys, creating one if
   there is none.
2. **A second price source**, since Yahoo alone can't confirm a close. Either or both of:
   - [Tiingo](https://www.tiingo.com): its API token is at
     [tiingo.com/account/api/token](https://www.tiingo.com/account/api/token);
   - [Alpaca](https://alpaca.markets): API keys from its web dashboard. A paper-trading
     account is enough, and its history starts in 2016, so with Alpaca alone the published
     history starts there too.
3. **Telegram** (optional, for the alerts). In Telegram, message @BotFather, send `/newbot`
   and keep the token it gives you. Send your new bot any message (a bot can't start a
   conversation), then open `https://api.telegram.org/bot<token>/getUpdates` in your
   browser: your chat ID is the number after `"chat":{"id":`.
4. **healthchecks.io** (optional). Create a check with a period of 1 day and a grace time
   of 2 hours, and copy its ping URL. Make sure the check notifies your email.
5. **The secrets.** On GitHub, open the repository's Settings, Secrets and variables,
   Actions, and add:

   | Secret | Value |
   |---|---|
   | `SUPABASE_URL` | `https://<project ref>.supabase.co` |
   | `SUPABASE_SECRET_KEY` | the secret key, `sb_secret_...` |
   | `TIINGO_TOKEN` | Tiingo's API token |
   | `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY` | Alpaca's key ID and secret key (both or neither) |
   | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | the bot's token and your chat ID (both or neither) |
   | `HEALTHCHECK_URL` | `https://hc-ping.com/<uuid>` |
   | `FRED_API_KEY` | already set for the research runs; here it gives the pound's rate |

6. **Try it** without writing or sending anything: on GitHub, Actions, daily, Run workflow,
   with "Read and decide" ticked (or `gh workflow run daily.yml -f dry_run=true`). Then run
   it again unticked, or wait for the evening's run. The first real run publishes NVDA's
   whole history. If you set up Telegram, also run it once with "Only send a test alert"
   ticked (or `gh workflow run daily.yml -f test_alert=true`): a message should reach your
   phone within a few minutes, and if it doesn't, the run's log says why.

The job checks each secret's format before it uses it, and an error names the setting
without showing its value.

### When a close is held back

If NVDA moves by about what a split would do (2-for-1, 10-for-1 and so on) and no source has
recorded a split, the job publishes nothing from that day on and tells you why. The splits
come from Yahoo: once it records the split, the job carries on by itself. If the move is real
and there is no split, publish it by hand with that day's date:

```
gh workflow run daily.yml -f accept_move=2026-12-14
```

or the same from Actions, daily, Run workflow.

## Website

A private site for your phone or computer, served free by GitHub Pages. You sign in with your
password and then a code from an authenticator app, and the database shows nothing to anyone
until both are given. Its pages:

- **Overview:** whether the data is up to date, NVDA's latest close and chart, what your open
  lots are worth, and your rules nearest to being crossed.
- **Lots:** add the shares you bought, with a stop loss, trailing stop or take profit if you
  like; mark them sold, edit or delete them. Each lot shows its cost and value in dollars and
  pounds and how far each rule is from the close. Splits are applied for you.
- **Risk:** the chance of a fall of more than 20% within 13 weeks (the forecast that passed
  its tests), how often such falls and 13-week gains over T-bills have happened, and the
  current volatility and distance from the year's high.
- **Record:** every weekly forecast in the ledger, checked against its public anchor, with
  what followed each once its 13 weeks are over, and every alert.
- **About:** how it was tested, the data sources and signing out.

It makes no buy or sell calls (see Status). The code is in [web/](web/); it reads only what
the daily job publishes, so it fills in after the job's first run.

### Setting it up

After the daily job's Supabase project (above, step 1):

1. **Your account.** In the Supabase dashboard, open Authentication, Users, Add user, Create
   new user. Give your email and a long password, and tick Auto Confirm User.
2. **Make it the member.** In the SQL Editor, run this with your email:

   ```sql
   insert into private.members (user_id)
   select id from auth.users where email = 'you@example.com';
   ```

3. **Close sign-ups.** In Authentication, Sign In / Providers, turn off "Allow new users to
   sign up". Nobody else needs an account, and an account outside the member list sees
   nothing anyway.
4. **The publishable key.** In Settings, API Keys, copy the publishable key
   (`sb_publishable_...`) and add it as the repository secret `SUPABASE_PUBLISHABLE_KEY`.
   `SUPABASE_URL` is already there for the daily job. Both go into the site's code, as they
   are meant to: the database's row-level security decides what they can reach.
5. **Publish it.** Pages is already set to publish from GitHub Actions (Settings, Pages),
   free because the repository is public. Run Actions, pages, Run workflow. The site is at
   https://oliveripkanam.github.io/nvda-track/, and every change to `web/` on `main`
   republishes it. Until both secrets are there, the workflow publishes nothing and says so.
6. **Sign in.** The first time, the site asks you to add it to an authenticator app (such as
   Google Authenticator, Microsoft Authenticator or 1Password): on your phone the button
   opens the app; on a computer, scan the QR code. Keep a copy of the key shown under the
   code somewhere safe, such as your password manager: with it you can add the site to a new
   phone.

Two-factor sign-in needs nothing switched on: Supabase allows authenticator codes on every
project by default.

**If you lose your authenticator and the key,** remove the old one in the SQL Editor, then
sign in with your password and add the site to your app again:

```sql
delete from auth.mfa_factors
where user_id = (select id from auth.users where email = 'you@example.com');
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
| `NVTRACK_FRED_API_KEY` | FRED through its API instead of the keyless download (optional locally; needed on GitHub's servers) | 32 lowercase letters and digits |

Set these as environment variables in your shell. The code reads them at run time; they are
never written to the repository. Errors and log lines show the FRED key as `***`.

The daily job reads its settings the same way, as `NVTRACK_` followed by the secret's name in
"Daily job" above (`NVTRACK_SUPABASE_URL`, `NVTRACK_TIINGO_TOKEN` and so on). On GitHub the
workflow sets them from the repository secrets.

## Data policy

The repository holds code, not data. Several sources allow personal use only, so `data/` and
data files are gitignored, and a test fails if one is ever tracked.

This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of
St. Louis.
