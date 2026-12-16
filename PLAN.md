# nvda-track: plan (v1.8, 2026-12-16)

> A decision-support tool for one person's NVDA position. **Not financial advice.**
> The models, tests and pass/fail rules are frozen in [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) (v1, 2026-12-15). Where it differs from §6 or §7 it wins; its §12 lists the differences and why.

**Verification tags.** **[live]**: endpoint called or file downloaded and checked on 2026-12-14. **[docs]**: the vendor's official documentation, or the paper itself via its abstract or record. **[3rd-party]**: secondary source only; re-check at build time.

---

## 1. What we're building, and what "works" means

- A **private, single-user website** that tracks NVDA every trading day.
  - When you hold no NVDA: **Buy / Wait**.
  - When you hold lots you've entered: **Hold / Trim / Exit** for each lot. This takes into account your entry price, fees, FX and tax.
- **Horizon: weeks to months.** Recommendations are re-evaluated **weekly**. **Event alerts** (SEC filings, large gaps, data or pipeline problems) go out the **same day**.
- Every recommendation shows its probability, its uncertainty and its top drivers.
- **"Works" is defined before we look at results (§7.6, §13).** The tool must show real **timing value**: out of sample, after costs, and under tests designed to catch overfitting. If it can't, the site says so. It then falls back to the best simple rule that does pass, or to risk monitoring only.

## 2. Reality check: what the evidence says

| Finding | Source | Consequence for us |
|---|---|---|
| Almost all published equity-return predictors failed out of sample | Goyal & Welch 2008 [docs] | Expect **weak direction forecasts**. Risk forecasting is the realistic win. |
| Stop-losses on individual US stocks mostly underperform buy-and-hold, mainly because of costs; wide stops do less badly | Lo & Remorov 2017 [docs] | Trailing stops are a **baseline to beat**, not something we assume works |
| Under a random walk, stop rules always reduce expected return; they can add value only when returns have momentum | Kaminski & Lo 2014 [docs] | Test for momentum before trusting any exit rule |
| Time-series momentum exists in individual US stocks, 1927–2017 | Lim, Wang & Yao 2018 [docs] | Trend is the most credible *primary* signal |
| Volatility-managed portfolios mostly fail when implemented in real time | Cederburg, O'Doherty, Wang & Yan 2020 [docs] | Vol-targeting is a baseline, not a given |
| NT 10-Q (late filing): about −2.9% reaction, then negative drift | Bartov & Konchitchki 2017 [docs] | SEC event flags are a credible, free event signal |
| The earnings-announcement return predicts drift, standing in for the earnings surprise | Brandt, Kishore, Santa-Clara & Venkatachalam 2008 [docs, via summary] | A free substitute for paid analyst-estimate data |
| Only "opportunistic" insider trades predict returns; routine ones don't | Cohen, Malloy & Pomorski 2012 [docs] | Separate out 10b5-1-plan and routine sales |
| Given how much the field has data-mined, new factors need t > 3 | Harvey, Liu & Zhu 2016 [docs] | A higher bar for adding features |
| Combinatorial purged CV (CPCV) prevents false discoveries better than walk-forward | Arian, Norouzi Mobarekeh & Seco 2024 [docs] | CPCV for choosing models and for PBO; the formal significance tests use walk-forward predictions (§7.3) |
| Probability of backtest overfitting can be estimated with CSCV | Bailey, Borwein, López de Prado & Zhu 2017 [docs] | Report PBO for every strategy family |

### 2.1 Statistical power (the uncomfortable maths)

To detect a forecast/outcome correlation (information coefficient) ρ at 5% significance with 80% power, you need roughly N ≈ (2.8/ρ)² *independent* observations.

| ρ | Independent observations needed |
|---|---|
| 0.05 (a typical "good" signal) | ~3,100 |
| 0.10 | ~780 |
| 0.20 | ~200 |

- **NVDA alone** since 1999 gives about 110 non-overlapping quarters, so it can only confirm ρ ≳ 0.27. That is an implausibly large edge.
- **49 industries × 100 years** (Ken French data) gives enough power for *generic price-based rules*.
- **A 6-month live test** catches bugs and drift. It **cannot** prove skill.

### 2.2 Consequence: source tiers

**Every source is collected and shown on the dashboard as context. Only sources that pass validation may move a recommendation.**

- **Tier A:** price- and regime-based rules, tested on 100 years of industries plus the stock universe.
- **Tier B:** stock-level features (short interest, insider trades, filing events, earnings reaction, valuation, point-in-time fundamentals), tested on the point-in-time semiconductor universe.
- **Tier C:** NVDA- or AI-specific and short-history data (hyperscaler capex, attention, news tone, options, futures positioning). These are **context only** until they pass Tier B-style tests.

### 2.3 Designer knowledge (hindsight) leak

The model designer (Claude) has knowledge of market history up to mid-2026. In this session we have also both looked at NVDA's Oct–Dec 2026 crash. That can bias which features get chosen. Mitigations:

1. Features come from the literature and are pre-registered.
2. Hindsight-motivated features (e.g. "AI capex", or event flags noticed because of this crash) must pass on **pre-2022 data and on other stocks**.
3. The only fully clean test is the **live forward period from launch**.

## 3. NVDA right now (checked 2026-12-14)

- **Price:** peak close $239.24 on 2026-10-06; $123.62 on 2026-12-14, a **−48.3% drawdown**. Annualised realised volatility was **133%** over the last 20 days, against **39%** over the prior year. [live, Yahoo]
- **SEC filings** [live, EDGAR]:
  - 2026-11-12, 8-K Item 5.02: CEO resignation
  - 2026-11-17, 8-K 2.02: earnings
  - 2026-11-23, 8-K 5.02: CEO reinstated
  - 2026-12-04, **NT 10-Q**: late filing
  - 2026-12-09, 10-Q filed, plus another 8-K 5.02
- **Short interest** (settlement 2026-11-30): 333.7M shares, +9.3% on the previous report. [live, FINRA]
- **Lesson:** the biggest move came from **events** that no price or fundamentals model predicts. In that situation the system's job is to **detect the event within a day**, re-estimate risk, and alert you.

## 4. Data sources (all $0)

### 4.1 Prices

| Source | Terms | Coverage | Point-in-time rule | Status | Tier |
|---|---|---|---|---|---|
| **Tiingo EOD** (primary) | Free key; 50 req/h, 1,000/day; personal/internal use only, no redistribution | Decades; delisted names if the ticker wasn't recycled | Split/dividend adjusted; returns-based features only | [live] ticker list includes XLNX→2022, MXIM→2021, CY→2020, MLNX→2020. Some delisted names only from 2016 (LLTC, BRCM). Recycled tickers (old ALTR = Altera) are unreliable [docs] | A |
| **Alpaca Basic** (cross-check) | Free; SIP bars once older than 15 min; 200 calls/min | 2016→ | – | [docs]; signup eligibility [3rd-party] | A |
| **Yahoo chart endpoint** (cross-check) | Unofficial. Its `close` is already split-adjusted; `adjclose` also adjusts for dividends [live] | Decades | – | [live] works today; can break or rate-limit | A |
| ~~Stooq~~ | – | – | – | [live] now behind a JavaScript bot check: **unusable** | – |
| Twelve Data Basic (optional) | 8 credits/min, 800/day; personal use only | – | – | [live] pricing page | – |

### 4.2 Survivorship-free long history

| Source | Coverage | Status | Tier |
|---|---|---|---|
| **Ken French 49 industry portfolios, daily** (includes "Chips"), value- and equal-weighted sections, plus factor files | 1926-07 → 2026-10; updated with ~1–2 month lag | [live] | A |

### 4.3 Fundamentals, filings and ownership

| Source | Coverage | Point-in-time rule | Status | Tier |
|---|---|---|---|---|
| **SEC XBRL companyfacts** (every value carries its accession number and `filed` date) | ~2009→ | Joined to the filing's acceptance time (rule below); if unknown, filing date 22:00 ET. Keep first-reported and restated values separately | [live] | B |
| **SEC submissions API**: 8-K item codes (2.02 earnings, 5.02 officers, 4.02 non-reliance…), NT 10-Q/10-K | 2001→ | Usable from max(acceptance time, filing date 06:00 ET), because filings accepted after 5:30 pm ET aren't disseminated until the next business day [live, docs] | [live]. Item 5.02 also covers routine director and pay matters, so the officer-departure flag needs text classification | B |
| **Hyperscaler capex** via SEC companyconcept (MSFT, GOOGL, AMZN, META…) | ~2009→ | Same filing rule; de-cumulate year-to-date cash-flow values; mind fiscal calendars | [live] (MSFT) | C (hindsight-motivated) |
| **FINRA short interest**, twice-monthly files (exchange-listed, including NVDA) | 2018→ at the public file path [live]; FINRA mentions a 2014 archive, not found there | Usable at 23:59:59 ET on the 7th business day after settlement (§7.1). FINRA floors days-to-cover at 1.00, and the files may include later corrections (`revisionFlag`) | [live] | B |
| FINRA Reg SHO daily short-sale volume | Years | Next day | [live]; noisy, because it includes market-maker shorting | C |
| **SEC Form 3/4/5 insider data sets** (10b5-1 checkbox since April 2023) | 2006→ | Same filing rule | [docs]; the checkbox is the `aff10b5One` element in the Form 4 XML [live] | B |
| SEC 13F data sets | 2013→ | ~45-day lag | [docs] | C |

### 4.4 Macro, positioning, attention, news, options

| Source | Coverage | Point-in-time rule | Status | Tier |
|---|---|---|---|---|
| **FRED** CSV (no key) or API (free key) / **ALFRED** vintages (free key): VIXCLS, VXNCLS (2001→), VXVCLS (2007→), BAA10Y (1986→), T10Y2Y, NFCI, DTWEXBGS, DTB3, DEXUSUK | Varies | Daily series: 09:00 ET on the next weekday. **Revised series (NFCI, DTWEXBGS) must use ALFRED vintages** | [live]. **The keyless CSV refuses GitHub's servers** (instant HTTP/2 error from a runner, 2026-12-15), while the API host answers there [live], so cloud jobs use the API: 120 requests a minute, attribution line required [docs] | A/B |
| ~~FRED BAMLH0A0HYM2~~ (high-yield spread) | Only 2023-12 onward now (licence-limited) | – | [live] **excluded**; use BAA10Y | – |
| CFTC Traders in Financial Futures, Nasdaq-100 (Socrata API) | 2006→ | Tuesday data, released Friday | [live] | C |
| Wikipedia pageviews API ("Nvidia" article) | 2015-07→ | Next day. Wikimedia requires a User-Agent with contact details [docs] | [live] | C |
| GDELT news tone | 2015→ | ~15-minute latency | **DOC API throttled every call we made** [live]. Raw 15-minute files download fine [live], but the GKG is ~5.7 MB per file (~0.5 GB/day), too heavy for a daily job. BigQuery sandbox (1 TB/month free, no card) is untested [3rd-party] | C, optional |
| Options (implied vol, skew) | Forward-only from launch | Daily snapshot | No free history. CBOE's free put/call CSV **ends Oct 2019** [live]. Yahoo's options endpoint needs a session crumb, which yfinance handles [live] | C (needs ≥ 2 years first) |
| ~~Analyst estimates~~ | – | – | No free history: **excluded**; earnings-day reaction used instead | – |

### 4.5 Licensing consequence

The price feeds are licensed for personal/internal use. Therefore:

- **the website stays single-user**;
- **the public repo holds code only, never vendor data** (tests use synthetic data in the real formats);
- raw research data lives on your PC (`data/`, gitignored);
- the small production slice lives in the private Supabase database.

## 5. Infrastructure (all $0)

| Piece | Choice | Why / limits |
|---|---|---|
| Code, CI, daily jobs | **GitHub public repo + Actions** | Standard runners are free in public repos [docs]. Scheduled runs **can be delayed or dropped under load** and are **disabled after 60 days without repository activity** [live, docs]. Cron accepts an IANA `timezone:` field (added March 2026) [docs]. Actions are pinned to commit SHAs: checkout v7.0.1, setup-python v7.1.0 [live] |
| Website hosting | **GitHub Pages** (decided) | Free for a public repo, no credit meter. 1 GB site limit, ~100 GB/month soft bandwidth [docs]. Needs the repo to be public: it was made public on 2026-12-16, and Pages set to publish from GitHub Actions [live] |
| Hosting alternative (rejected) | Netlify Free | 300 credits/month, **15 credits per production deploy** [live]: at most ~20 deploys a month, then the site stops until the next cycle |
| Auth + database | **Supabase Free** | 500 MB DB; 5 GB egress; **paused after a week of low activity**, which the daily job prevents [live]. Use the new `sb_publishable_…` / `sb_secret_…` keys; legacy anon/service_role keys are being retired [docs]. New tables are **not exposed to the API without explicit GRANTs** [docs] |
| Alerts | **Telegram bot** (free Bot API) | Instant phone notifications. The daily workflow can send a test alert on demand, to check the setup |
| Dead-man's switch | **healthchecks.io** Hobbyist ($0: 20 jobs, 100 log entries each [live]) | Alerts you when the daily job *didn't* run, which GitHub won't tell you. Telegram integration [3rd-party] |
| Research runs | **GitHub Actions** (`research` workflow, started by hand), not your PC (decision 7) | Free: unlimited standard runners now the repo is public (2,000 minutes a month while it was private) [docs]. A job may run up to 6 hours [docs] |
| Local editing | Your PC: Python 3.13.3 and git present [live]; pandas 3.x (copy-on-write, new string dtype) [docs] | Node.js not installed (free; only needed for local site previews, since CI can build it) |

**Free accounts to create:** Supabase, Tiingo, Alpaca (market data only), FRED API key, Telegram bot (via @BotFather), healthchecks.io. Optional: Google Cloud BigQuery sandbox (for news tone).

## 6. Model design

### 6.1 Timing, horizons, labels

- **Data ingestion:** daily, after the US close.
- **Decisions:** evaluated **weekly**, on the last session of the week, at 18:00 ET. Backtests execute them at the **next session's close**; a stress test adds one extra day of lag.
- **Horizons:** 4, **13** (primary) and 26 weeks.
- **Labels:**
  - forward excess return over T-bills;
  - **triple-barrier outcome** (volatility-scaled take-profit, stop-loss and time limit), which mirrors "should I sell?" directly;
  - forward maximum drawdown > 20%;
  - forward realised volatility.

### 6.2 Features (pre-registered, literature-motivated)

- **Trend / momentum:** 1-, 3-, 6- and 12-1-month returns; distance from the 50- and 200-day averages; proximity to the 52-week high; relative strength vs SMH and QQQ.
- **Risk:** realised-vol forecast (HAR-RV / GARCH), downside vol, drawdown from peak, beta, idiosyncratic vol.
- **Regime:** VIX and VXN level and term structure (VXV), BAA10Y, T10Y2Y, NFCI (vintages), dollar index (vintages).
- **Events:** days since/until earnings; earnings-announcement return (EAR); 8-K 5.02 (officer departures, text-classified) / 4.02 / NT flags with decay.
- **Positioning:** short interest level and change, and short interest ÷ average daily volume (computed directly, because FINRA's days-to-cover is floored at 1.00); opportunistic insider net selling; CFTC Nasdaq-100 positioning (Tier C).
- **Fundamentals (point-in-time):** revenue growth, gross-margin change, inventory growth vs sales (the classic semis-cycle warning), days sales outstanding (DSO), accruals, price/sales.
- **Tier C context:** hyperscaler capex growth, Wikipedia attention, GDELT tone, option-implied vol (once history exists).
- **Canaries:** 3 pure-noise columns go into every run. If a model leans on them, it is overfitting.

### 6.3 Models: a small, fixed menu (every config counts as a "trial")

- **Baselines (no fitting):**
  - buy-and-hold;
  - 200-day / 10-month trend rule;
  - 12-1 time-series momentum;
  - trailing stops at 15%, 25% and 35%;
  - volatility targeting;
  - random-timing control with matched turnover.
- **M1:** L2-regularised logistic/ridge regression. Features are standardised on expanding windows only.
- **M2:** LightGBM, kept deliberately shallow: depth ≤ 3, ≤ 8 leaves, a large minimum leaf size, subsampling, and monotone constraints where theory dictates. At most 6 configs.
- **M3:** HAR-RV / GARCH(1,1) volatility forecasts.
- **Ensemble:** a plain average of M1 and M2. No stacking, which would be another overfitting surface.
- **Meta-labelling variant:** the trend rule proposes; M1/M2 estimate whether that proposal will be right; act only above a threshold.

### 6.4 Decision layer (position-aware)

- **Target exposure.** The forecasts become a target exposure per lot: 100, 75, 50, 25 or 0%. Proposed mapping: today's forecast excess return per unit of variance, divided by its long-run (expanding-window) normal, clipped to [0, 1] and rounded to the nearest step. Fees, slippage, FX and tax then decide whether the change is worth making. In normal conditions this means holding 100%. The risk-aversion constant cancels out of the ratio, so it only enters the evaluation (§13). The steps matter: on synthetic markets, an all-or-nothing rule's extra variance cancelled a weak signal's timing gain under the γ = 3 objective, while 25% steps kept most of it (§7.7).
- **Tax.** In a tax-free account (e.g. an ISA) there is no tax term. In a taxable account, realising a large gain raises the bar for selling. The capital gains tax rate and allowance are configurable; the UK 2026/27 figures are 18%/24% with a £3,000 allowance [docs].
- **Hysteresis.** The recommendation changes only if the target moves at least one step and stays there for 2 consecutive weekly decisions.
- **Event alerts.** These go out immediately as "review" notices with context. They are separate from the weekly decision.
- **Buy/Wait.** When you hold none, the same machinery produces Buy/Wait, including a staged-entry option.
- **Your own rules.** Hard rules you set (a personal stop or target) are separate, clearly labelled alerts. The model never overrides them.

## 7. Validation protocol (anti-bias, anti-overfitting)

### 7.1 Leakage defences

- **Timestamps.** Every value is stored with an `available_at` timestamp: filing date, publication date, release time or vintage.
- **Concrete availability rules** (implemented in `nvtrack`):
  - SEC filings: the later of the acceptance time (UTC in EDGAR's API) and 06:00 ET on the filing date. If the acceptance time is missing, or is a midnight-ET placeholder (old filings), use 22:00 ET on the filing date. XBRL facts take the time of the filing that reported them.
  - FRED: 17:00 ET on the n-th US federal business day after the observation date. n = 1 for VIX, VXN and VXV; 2 for Treasury yields and BAA10Y; 6 for DEXUSUK (display only). Revised series (NFCI, the dollar index) are refused until ALFRED vintages are wired in.
  - FINRA short interest: 23:59:59 ET on the later of the 7th NYSE session and the 7th federal business day after settlement. This matches FINRA's 2026 schedule and every date checked in the archived 2018–2020 schedules. When the NYSE closed unexpectedly (5 Dec 2018) it is one day late, never early. [live]
  - Prices: 30 minutes after the session close (13:30 ET on half-days).
  - Decisions are made at 18:00 ET and see only rows available by then.
- **Truncation-invariance tests.** A feature at time *t*, computed on data up to *t*, must equal the same feature computed on the full dataset.
- **Shuffled-label runs.** Skill must vanish. If it doesn't, something leaks.
- **A deliberately leaky feature** sits in the test suite. The tests must catch it.
- **Data handling.** Execution lag is enforced. Features are returns-based only, so split adjustment can't leak. Acquired or delisted names keep their final return.

### 7.2 Universes

- **U1: Ken French 49 industries,** daily since 1926. Survivorship-free; used to test generic price rules.
- **U2: point-in-time US semiconductor universe,** built by a fixed rule.
  - Members: SEC SIC 3674 plus semiconductor-equipment SIC codes (fixed in pre-registration).
  - Ranking: market cap (XBRL shares outstanding × price) at each annual rebalance.
  - It includes later-acquired or delisted names wherever price data exists.
  - Coverage is reported per year. Only years with ≥ 95% coverage are used.
- **U3: NVDA,** the application target. Results are reported, but **NVDA alone never decides whether a model is accepted**.
- **U4: other developed markets** (Europe, Japan, Asia Pacific ex Japan; Ken French regional market portfolios, daily since July 1990, in dollars). Added by the pre-registration as the markets holdout for tier A, so acceptance doesn't hinge on the Tiingo account that U2 needs. Never used in development.

### 7.3 Splits

- **Development:** everything before 2022, used in two ways.
  - **CPCV** (10 groups, 2 test groups: 45 splits, 9 backtest paths) for choosing between models, the spread of results across paths, and PBO. Purging removes every training label whose window overlaps a test span; the embargo is 4 weeks.
  - **Walk-forward predictions** for the formal tests in §7.4. The first 156 weeks only train. Models are refitted every 52 weeks, each time on labels that had ended by the first week they predict.
  - *Why not CPCV for the formal tests:* each CPCV group is test data for some models and training data for others. Errors on distant dates are then linked through the models they share, and the test's standard error can't see that. On pure noise in seven synthetic settings (`docs/calibration.md`), the Clark–West statistic on CPCV predictions had a spread of 1.30–1.46 instead of 1 (1.7–2.1 times the variance) and was centred at −0.5 to −0.7. The two errors roughly cancel at the 5% level (3.5–6.8% false positives), but the p-values are wrong. On walk-forward predictions the spread was 0.88–1.00, with 2.0–5.2% false positives.
- **Time holdout:** 2022-01-01 to latest. Opened **once**, after the freeze.
- **Cross-sectional holdout:** 30% of U2 tickers, chosen by a pre-registered random seed. Never touched during development.
- **Live forward test** from launch: the only fully clean test.

### 7.4 Statistics

- **Forecast losses**, on the walk-forward predictions (§7.3):
  - **Clark–West** test against the base rate and against the price-only model. Our models contain both of these, i.e. they *nest* them. Against a nested model the plain Diebold–Mariano comparison is badly undersized: estimating the extra coefficients adds noise even when they are truly zero, so the larger model's squared error is expected to be higher. Clark & West report a median size below 1% for nominal 10% tests of one-step-ahead forecasts. Their MSPE-adjusted version corrects this. It is one-sided and uses squared error (the Brier score for binary labels), with an autocorrelation-consistent standard error over lags up to h − 1.
  - **Diebold–Mariano**, with the Harvey–Leybourne–Newbold small-sample correction as in R's `forecast::dm.test`, for models that don't nest each other.
- **Strategy sets:** Hansen **SPA** and **StepM** (Python `arch`) on the **weekly utility gains**, whose mean is the timing value (§13), against the exposure-matched benchmark, buy-and-hold and the best baseline. The set tested is every development trial of that universe in the experiment registry, so the test allows for every configuration ever tried. Stress re-runs of the same configurations aren't trials.
- **Deflated Sharpe Ratio** of the selected strategy, on its weekly gains and on its active returns: reported, not a pass/fail criterion (§13, decision 5).
- **PBO via CSCV** (S = 16), on the Sharpe ratios of the weekly gains.
- **Confidence intervals:** stationary block bootstrap that resamples **dates**, so cross-stock correlation is preserved.
- **Feature families:** t > 3 to be added.
- **Calibration:** reliability curves; Brier and log-loss skill.

### 7.5 Robustness

- Ablation per data family: a family must add skill on top of price-only, or it is dropped.
- Parameter-neighbourhood stability: we want a plateau, not a spike.
- Sub-period and regime breakdowns.
- Stress tests: 2× and 5× costs; +1 day lag; leave-one-ticker-out; γ = 1 and γ = 5.
- **Sell-signal quality.** After every Exit or Trim, measure avoided drawdown against missed upside. Compare with **random sells at the same frequency** using a permutation test.

### 7.6 Pre-registration and pass/fail

These were the proposals. They are now frozen, with the refinements listed in its §12, in [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) §8 (criteria D1–D6 on development and H-a to H-d on the holdouts).

- **Forecasts:**
  - log-loss skill > 0 on ≥ 70% of CPCV paths;
  - Clark–West p < 0.05 (one-sided, on walk-forward predictions) against the base rate **and** against the price-only model;
  - calibration slope between 0.8 and 1.2;
  - the same sign on both holdouts.
- **Decisions:**
  - positive **timing value** (§13) against both the exposure-matched constant position **and** the best baseline (the baseline with the highest development timing value in that universe, `docs/baselines.md`), with SPA p < 0.05 over every development trial in the registry and StepM (5%) flagging the selected strategy;
  - PBO ≤ 0.2;
  - agreement on both holdouts, with maximum drawdown no worse than buy-and-hold;
  - survives 2× costs and +1 day lag.
- **Routing:**
  - If the ML passes, the ML drives recommendations.
  - Otherwise, the simplest passing baseline drives them.
  - If nothing passes, the site runs in **"no validated edge" mode**: risk dashboard, event alerts and your own rules, labelled as such.
- The pre-registration is committed to the **public** repo. Its git timestamp proves the criteria were set first.

### 7.7 Test the tester (before any real model)

Run the whole harness on synthetic markets with fat tails and volatility clustering.

- **Pure noise** must be rejected at least 95% of the time.
- **Injected signals** of known strength (IC 0.05 and 0.10) measure the harness's real detection power.
- **A planted leak** must be caught.

**Results** (2026-12-15; full report in `docs/calibration.md`, rerun with `python -m nvtrack.validation.calibration`). All three checks pass.

- **Forecasts** (400 markets of 20 assets × 1040 weeks, 13-week labels, walk-forward Clark–West): pure noise was flagged in 2.5% of markets and shuffled labels in 3.8%. IC 0.05 was found in 56% of markets and IC 0.10 in 98.5%. Plain Diebold–Mariano found only 7.5% and 60%.
- **Strategies** (200 markets per row, 20 rules, γ = 3, 10 bp costs): SPA and StepM each flagged pure noise in at most 0.5% of markets. In the boundary case with no costs and γ = 0, where noise rules exactly match their benchmarks, they flagged 3–5%. DSR never reached 0.95 on noise, and noise PBO averaged 0.48–0.53.
- **Power on 20 assets:** SPA found a graded rule with IC 0.05 in 77% of markets, and with IC 0.10 in 96%; StepM flagged the informed rule just as often.
- **The deflated Sharpe ratio as a gate would have cost most of that power.** On the selected rule's gains, DSR ≥ 0.95 found the graded IC 0.05 rule in 0% of markets and the IC 0.10 rule in 87%. On its active returns it agreed with SPA for graded rules (77.5%, 97.5%), but it also passed a long/flat IC 0.05 rule in 54.5% of markets, a rule whose gains SPA flagged in only 0.5% because its switching costs as much utility as its timing earns (§13, decision 5).
- **Power on one asset over 1200 weeks** (about the length of NVDA's development data): 2.5% and 28%. NVDA alone can't confirm a realistic edge, which is why acceptance rests on the universes (§2.1, §7.2).
- **All-or-nothing vs graded:** a long/flat rule with IC 0.05 on 20 assets passed SPA in only 0.5% of markets, against 77% for the graded rule. Switching between 0% and 100% gives returns about twice the variance of a constant 50% position with the same average exposure, and at γ = 3 that cost cancels a weak signal's timing gain. Hence the 25% steps in §6.4.
- **Planted leak:** the truncation-invariance check flags a centred moving average at every point where it is defined (`research/tests/test_validation_synthetic.py`).

### 7.8 Live tracking that can't quietly be rewritten

- **Append-only table.** Every prediction goes into an append-only table; database triggers block UPDATE, DELETE and TRUNCATE.
- **Hash chain.** Each row stores the model version, a hash of its inputs, and the previous row's hash. A trigger numbers each row, stamps its time and computes its hash, so the writer chooses none of them.
- **Public anchor.** Whenever the ledger grows (once a week), the daily job commits the chain's length and latest hash to a `ledger` branch of the public repo. Every run checks the database's chain against that anchor, so a rewritten or removed entry shows up. This gives a public timestamp without revealing any data.
- **Report card.** It is computed **only** from the ledger. Under route 3 there is no timing to report on, so the Record page (§9) sets each drawdown forecast against what followed it once its 13 weeks are over: its label, worked out by the daily job with the research code on the same adjusted closes. This describes the forecasts; it isn't a pre-registered test, since the pre-registration's quarterly reports (its §10) are about timing value, and judging probabilities this way takes years of weeks.
- **Retraining.** It follows a pre-registered schedule, and a new model version never touches existing ledger rows.

### 7.9 Baselines on the development period (phase 3)

Full report in `docs/baselines.md` (rerun with `python -m nvtrack.baseline_report`); every configuration is in the trial registry, `docs/results/trials.jsonl`. U2 waits for a Tiingo account.

- **U1, 49 industries, 4,937 weeks (1927–2021):** no rule has significant timing value. SPA p = 0.082 for the 7 timing rules, and StepM finds none. The best is **volatility targeting: +1.11% a year** [95% CI −0.02%, +2.23%], positive in 47 of 49 industries; PBO across the 7 rules is 0.22, and its DSR is 0.848 on its weekly gains (0.002 on its active returns). The trend rules earn +0.8–0.9% a year, most of it in 1927–1939 (0.67 of sma_200's 0.83 points); they gained in the 1940s–1970s and 2000s and lost in the 1980s, 1990s and 2010s.
- **Random timing:** every long-or-flat rule beat random switching with its own exposure and switching rate (p = 0.002, the smallest possible with 500 paths). Switching that often at random costs 1.07–2.65% a year, so the trend rules do time the market, but only just pay for going all in or all out.
- **Against buy-and-hold** every rule's certainty equivalent is higher, by 1.7–3.6% a year (SPA p = 0.004), mostly from holding less of a volatile asset. This is why buy-and-hold isn't the objective's benchmark (§13).
- **U3, NVDA, 1,143 weeks (2000–2021):** nothing significant (SPA p = 0.43). Volatility targeting gains +9.7% a year with a CI from −1.5% to +28.8%. NVDA's weekly variance depends on the weekday the weeks start: 70.5% a year on Monday-to-Monday weeks against 56.4% on Tuesday-to-Tuesday ones, mainly because 7–13 March 2000 compounded to +155%. One day's lag therefore moves single-asset timing values by several points, one more reason NVDA alone decides nothing.
- **Consequences:** the best baseline for the §7.6 comparisons is volatility targeting in both universes. On development data no baseline meets the §7.6 decision criteria, so if the models fail too, the site runs in "no validated edge" mode.

## 8. Daily pipeline and operations

- **Schedule.** GitHub Actions runs the daily job (`.github/workflows/daily.yml`, `research/nvtrack/live/`) at 22:47 and 01:17 UTC, off the top of the hour: about 17:47 and 20:17 America/New_York in winter, an hour later in summer. The first run comes after Tiingo's end-of-day prices (17:30), the second after its corrections (until 20:00). Every step can run again, so the second run finds everything done and sends nothing new.
- **Calendar.** Holidays and half-days come from an exchange calendar (`exchange_calendars`, XNYS).
- **Data checks** (`research/nvtrack/live/prices.py`). Until a session passes them, nothing new is published for it or after it, the site shows the date of the last checked close, and an alert explains why.
  - A close is published only when at least 2 sources (Tiingo, Yahoo, Alpaca) have it and agree within 0.5%.
  - Any move over 20% therefore has 2 sources behind it. Within the last 10 sessions, one that a share split would explain is held back, with every later session, until Yahoo records the split or the move is accepted by hand.
  - Within the last 10 sessions a published close follows the sources' corrections. An older one changes only if the sources now disagree with it by more than 0.5%, and that raises an alert.
  - A missing close is reported 3¼ hours after it became public, so only the second run reports it.
  - A source that fails on 2 runs in a row raises an alert.
- **Keep-alive (three layers):**
  1. after every run, the daily workflow re-enables its own schedule and the research workflow's through the API;
  2. ledger commits add repository activity once a week;
  3. healthchecks.io alerts if a run fails, or if no successful run lands within 26 hours (a period of 1 day plus 2 hours' grace).
- **Public logs** show counts and statuses only: never lots, alerts, P&L or prices.
- **Tests.** CI runs the job on made-up prices against an in-memory stand-in for the database, and the same evening, quiet second run and next week against a local copy of the real one (Supabase CLI), through its REST API with a secret key, so the migration's privileges, triggers and checks apply as in production.
- **Security, public repo:**
  - secrets only in GitHub Actions secrets;
  - secret scanning and push protection on;
  - Dependabot alerts and CodeQL code scanning (Python, TypeScript, workflows) on;
  - force pushes and deletion of `main` and `ledger` blocked by a ruleset;
  - workflows from outside contributors' pull requests run only once approved;
  - third-party actions pinned to commit SHAs;
  - least-privilege `permissions:`;
  - no `pull_request_target`.
- **Security, Supabase:**
  - row-level security on every table, plus explicit GRANTs;
  - **sign-ups disabled** once your account exists;
  - password plus TOTP MFA;
  - only the publishable key ships in the site.

## 9. Website (private, single user)

Built in phase 8 for the route the holdout chose: **no validated edge** (phase 6), so the site makes no buy or sell calls. What it shows:

1. **Overview.** A data-freshness notice from the daily job's status (a warning if the data is stale or no run for 30 hours). NVDA's latest close and day change. A split-adjusted price chart (3M/1Y/5Y/All, log scale beyond a year) with your buys and rule levels. Your open position in USD and GBP. Your rules nearest to being crossed. The latest alerts.
2. **Lots.** Add, edit, sell, unsell and delete lots: date, shares and price as traded, fees in GBP, account type (taxable, ISA, pension), and your own exchange rate or FRED's for that day. Cost, value and gain in USD and GBP after splits. Your own stop loss, trailing stop and take profit with each one's level and distance from the close. These are computed exactly as the daily job computes them: a shared fixture (`web/tests/fixtures/rules.json`) is checked by both test suites.
3. **Risk.** The validated forecast, P(a close more than 20% below its running peak within 13 weeks), with how often that has happened. The 13-week comparison with T-bills as a frequency only, labelled "no validated skill". Volatility over 63 sessions and the distance from the year's high. The weekly forecasts from the ledger.
4. **Record.** "Ledger intact": the database recomputes the chain, and the site compares it with the public anchor on the `ledger` branch. The weekly forecasts, each with what followed it once its 13 weeks are over, and how often the fall followed them against their average chance of it (§7.8). Every alert.
5. **About.** How it was tested, data sources and licences (FRED's terms, TradingView's notice), signing out.

**Access.** Your password, then a code from an authenticator app (TOTP, free on every Supabase project [docs]). Row-level security admits only a member whose token carries `aal2`, the level Supabase grants once the code is verified, so a password alone shows nothing [docs]. Sign-ups are switched off once your account exists.

**Stack:** Vite + TypeScript + supabase-js + lightweight-charts (Apache-2.0), with no other runtime dependencies. Every piece of text goes into the page as text, never as HTML, and a content security policy allows scripts only from the site itself. GitHub Actions builds it and deploys it to GitHub Pages, at https://oliveripkanam.github.io/nvda-track/, once the Supabase URL and publishable key are saved as secrets. CI runs the whole site on a phone-sized browser (Playwright) against a local copy of the database seeded with made-up data, from sign-in with both factors to a lot's sale and deletion.

## 10. Repo layout

```
nvda-track/
├─ PLAN.md, README.md
├─ docs/                  PREREGISTRATION.md and its timestamps, calibration.md, baselines.md,
│                         models.md, holdout.md, results/ (trial registry, results, the drawdown model)
├─ research/              Python package `nvtrack`
│  ├─ nvtrack/connectors/ sec, fred, finra, french, yahoo, tiingo, alpaca (later cftc, wiki)
│  ├─ nvtrack/pit/        point-in-time store (available_at logic)
│  ├─ nvtrack/*.py        features, labels, dataset, models, decision, strategies, experiment,
│  │                      the reports and the holdout runner
│  ├─ nvtrack/validation/ cpcv + walk-forward, metrics, forecast tests, spa, dsr, pbo,
│  │                      bootstrap, power, trial registry, synthetic markets, calibration
│  ├─ nvtrack/live/       the daily job: prices, rules, model, risk, ledger, notify, supabase, daily
│  └─ tests/              offline tests on synthetic data; `-m live` smoke tests
├─ web/                   the website: src/ (Vite + TS), tests/ (unit), e2e/ (Playwright)
├─ supabase/              migrations/ (schema, RLS, grants, append-only triggers), tests/ (pgTAP)
├─ .github/workflows/     ci.yml, research.yml, daily.yml, pages.yml
└─ data/                  local Parquet store (gitignored, never committed)
```

## 11. Phases and gates

| # | Phase | Gate to move on |
|---|---|---|
| 0 | Repo scaffold, CI, licence notes, `.gitignore` for data | CI green; no data tracked |
| 1 | Point-in-time data layer: connectors, `available_at`, quality checks, price reconciliation, U1/U2 builders, coverage report | Truncation tests pass; coverage ≥ 95% in the years used |
| 2 | Validation harness: CPCV and walk-forward splits, purge/embargo, Clark–West and DM, SPA/StepM, DSR, PBO, bootstrap, power, trial registry | §7.7 synthetic tests pass |
| 3 | Baselines on U1, U2 and U3 | Baseline report frozen |
| 4 | **Pre-registration committed** | Public timestamp |
| 5 | Features and models on development data; ablations | §7.6 development criteria |
| 6 | One-shot holdouts; results published whatever they show | Routing decision: ML, baseline, or no-edge |
| 7 | Production pipeline, Supabase, ledger, alerts, monitoring | 2 weeks of clean shadow runs |
| 8 | Website | Works end to end on your phone |
| 9 | Live forward test; quarterly reviews under pre-registered rules | Ongoing |

**Rough effort:** phases 0–3 take about 1–2 weeks of sessions, phases 4–6 another 1–2 weeks, and phases 7–8 about a week. After that, it needs months of live evidence before it can be trusted.

## 12. Known unknowns

- **GDELT access.** The DOC API throttled every request we made; raw files work but are heavy; the BigQuery sandbox route is untested.
- **Tiingo's "500 unique symbols/month" free cap** [3rd-party].
- **Tiingo delisted coverage** is patchy before 2016 and missing for recycled tickers. So U2 keeps some survivorship bias before about 2016, and the coverage report will quantify it.
- **FINRA short-interest history before 2018.** The public file path starts in 2018; an older archive is mentioned but not located.
- **FINRA corrections.** The files hold the current version, so a record corrected after first publication (`revisionFlag`) shows the corrected value: a small look-ahead. Its size will be measured by counting flagged rows once the archive is downloaded.
- **Whether the keep-alive counts as "activity"** under GitHub's 60-day rule. GitHub doesn't say whether re-enabling a workflow through the API or pushing to the ledger branch counts. This is why there are both, plus a dead-man's switch.
- **Free tiers change.** Every connector fails loudly, so we'll know the same day.

## 13. Decisions (1–3 made 2026-12-14, 4–7 on 2026-12-15, 8 on 2026-12-16)

1. **Objective: timing value.** The strategy's certainty-equivalent return (mean–variance, relative risk aversion γ = 3, after costs and tax) minus that of a **constant position with the same average exposure**.
   - *Why not just beat 100% buy-and-hold on a risk-adjusted score?* On a ~50%-volatility stock, permanently holding half beats holding all of it on almost any risk-adjusted score. A model could "win" just by being timid, which you could do yourself without a model. The exposure-matched benchmark only credits knowing *when* to hold less.
   - γ = 3 is the conventional value in certainty-equivalent studies of return predictability. Sensitivity is reported at γ = 1 (pure growth) and γ = 5.
   - Guardrails: maximum drawdown no worse than buy-and-hold in both holdouts; CAGR and results against 100% buy-and-hold are always shown.
2. **Hosting: GitHub Pages.** No credit meter, same repo, free. Requires the repo to be public, which it is (decision 8).
3. **Go-ahead.** Phases 0–1 started. The first commits go straight to `main` to bootstrap the empty repo.
4. **Formal forecast tests use walk-forward predictions and Clark–West.** CPCV stays for choosing models, path distributions and PBO. Reasons and evidence: §7.3, §7.4, §7.7.
5. **Strategy tests use the weekly utility gains; the deflated Sharpe ratio is reported, not a criterion** (2026-12-15). SPA, StepM and PBO all use the weekly utility gains over the exposure-matched constant position. Their mean is the timing value, so every test judges the objective itself.
   - *Why not active returns* (the rule's return minus its constant position's)? They show only *mean* timing. A rule that earns its timing value by holding less in volatile weeks, as volatility targeting does and as the M3 risk forecasts are meant to, has little active return. A long/flat rule whose switching adds as much variance as its timing earns can still have a good one: on synthetic markets DSR on active returns passed such a rule in 54.5% of markets, against 0.5% for SPA on its gains.
   - *Why DSR isn't a gate on the gains either:* DSR ≥ 0.95 needs the selected Sharpe ratio to beat the expected maximum of N null trials by 1.645 standard errors. With 20 independent trials that is a t-statistic of about 3.5, and more on the gains, whose squared-return terms give them very fat tails. SPA needs the 95th percentile of the bootstrapped maximum: about 2.8 for 20 independent trials, and less when some are clearly worse than the benchmark. On 20 synthetic assets DSR on the gains found a graded IC 0.05 rule in 0% of markets, SPA in 77% (§7.7).
   - Both DSRs are still reported for the selected strategy, with the trial count from the registry.
6. **Pre-registration v1 frozen** (2026-12-15, [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md)). Tier A models (ridge, LightGBM and HAR, 26 strategies plus the 7 timing baselines) are fitted on U1. CPCV picks one strategy; it must pass D1–D6 on development and then H-a to H-d on two holdouts: U1 after 2021 and U4, the other developed markets. Tier B waits for U2 and its own amendment.
7. **Heavy runs on GitHub Actions** (2026-12-15). Model fitting took the whole PC, so it runs in the `research` workflow on GitHub's servers. The job downloads the data itself, keeps it in the Actions cache for the holdout run, and commits only reports, machine-readable results, the trial registry and the data's digests. FRED needs its free API key there (§4.4), stored as the repository secret `FRED_API_KEY`.
8. **Repository public** (2026-12-16), as planned, so Pages and Actions are free. Before that, every commit, every path ever committed, the workflow logs and the artifacts were checked: no data and no real secrets. The safeguards are in §8, "Security, public repo".

---

## Sources

**Research**
- Goyal & Welch 2008: https://academic.oup.com/rfs/article-abstract/21/4/1455/1565737
- Lo & Remorov 2017: https://dspace.mit.edu/handle/1721.1/107017 (summary: https://www.cxoadvisory.com/equity-premium/stop-losses-on-stock-positions-in-depth)
- Kaminski & Lo 2014: https://dspace.mit.edu/handle/1721.1/114876
- Lim, Wang & Yao 2018: https://econpapers.repec.org/RePEc:eee:jbfina:v:97:y:2018:i:c:p:283-296
- Cederburg et al. 2020: https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117
- Bartov & Konchitchki 2017: https://faculty.haas.berkeley.edu/yaniv/files/Papers_Publications/SEC-Filings-Regulatory-Deadlines-Capital-Market-Consequences_Bartov-Konchitchki_AH.pdf
- Brandt et al. 2008 (summary): https://quantpedia.com/strategies/post-earnings-announcement-effect/
- Cohen, Malloy & Pomorski 2012: https://www.nber.org/papers/w16454
- Harvey, Liu & Zhu 2016: https://www.nber.org/papers/w20592
- Arian, Norouzi Mobarekeh & Seco 2024: https://doi.org/10.1016/j.knosys.2024.112477
- Bailey et al. (PBO): https://papers.ssrn.com/abstract=2326253
- Bailey & López de Prado (deflated Sharpe ratio): https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
- Clark & West 2007, tests for nested models (Journal of Econometrics 138(1), 291–311): https://econpapers.repec.org/RePEc:eee:econom:v:138:y:2007:i:1:p:291-311; working-paper text: https://www.kansascityfed.org/documents/5368/pdf-RWP05-05.pdf
- Diebold–Mariano with the Harvey–Leybourne–Newbold correction, R `forecast::dm.test` source: https://github.com/robjhyndman/forecast/blob/master/R/DM2.R
- Certainty-equivalent gains with γ = 3 (example of the convention): https://sbfc.sydney.edu.au/2023/papers/SBFC2023_8E3.pdf
- Triple-barrier / meta-labelling: https://hudsonthames.org/does-meta-labeling-add-to-signal-efficacy/
- `arch` (SPA, StepM, MCS, bootstraps): https://pypi.org/project/arch/

**Data**
- SEC EDGAR APIs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- SEC fair access (10 req/s, declared User-Agent): https://www.sec.gov/os/accessing-edgar-data
- EDGAR filing-date timing (5:30 pm rule): https://www.sec.gov/page/edgar-how-do-i-determine-status-my-filing and https://www.mayerbrown.com/en/insights/publications/2026/12/the-market-never-sleeps-but-edgar-and-many-market-participants-still-do
- NVIDIA 8-K, CEO transition: https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000082/nvidiaannouncesceotransiti.htm
- NVIDIA 8-K, reinstatement: https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000090/nov23pressrelease.htm
- SEC insider transactions data sets: https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
- SEC 13F data sets: https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets
- SEC 10b5-1 checkbox: https://www.sec.gov/resources-small-businesses/small-business-compliance-guides/insider-trading-arrangements-and-related-disclosures
- FINRA equity short interest: https://www.finra.org/finra-data/browse-catalog/equity-short-interest/data
- FINRA reporting schedules, archived 2018–2020 (settlement and exchange receipt dates): https://web.archive.org/web/20190602173819/http://www.finra.org:80/industry/short-interest-reporting and https://web.archive.org/web/20200718232030/https://www.finra.org/filing-reporting/regulatory-filing-systems/short-interest
- FINRA short-sale volume: https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data
- FRED/ALFRED (fredapi): https://github.com/mortada/fredapi; https://alfred.stlouisfed.org/
- Ken French data library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Tiingo docs and licence: https://api.tiingo.com/documentation; symbology: https://api.tiingo.com/documentation/appendix/symbology
- Alpaca market data: https://docs.alpaca.markets/docs/about-market-data-api
- Twelve Data pricing: https://twelvedata.com/pricing
- Wikimedia API access policy (User-Agent): https://www.mediawiki.org/wiki/Wikimedia_APIs/Access_policy
- GDELT DOC API: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/; BigQuery sandbox: https://cloud.google.com/blog/products/data-analytics/query-without-a-credit-card-introducing-bigquery-sandbox
- Survivorship bias overview: https://www.quantrocket.com/blog/survivorship-bias

**Infrastructure**
- GitHub Actions schedule (60-day rule, delays): https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows
- GitHub Actions cron time zones (March 2026): https://github.blog/changelog/2026-03-26-github-actions-late-march-2026-updates
- GitHub Actions billing: https://docs.github.com/en/billing/concepts/product-billing/github-actions
- GitHub Pages limits: https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits
- Keepalive via API: https://www.npmjs.com/package/keepalive-workflow
- Netlify credits: https://docs.netlify.com/manage/billing/billing-for-credit-based-plans/how-credits-work/
- Supabase pricing: https://supabase.com/pricing; pausing: https://supabase.com/docs/guides/platform/free-project-pausing
- Supabase API keys: https://supabase.com/docs/guides/api/api-keys
- Supabase GRANT change: https://supabase.com/changelog/45329-breaking-change-tables-not-exposed-to-data-and-graphql-api-automatically
- healthchecks.io pricing: https://healthchecks.io/pricing/
- pandas 3.0 release notes: https://pandas.pydata.org/community/blog/pandas-3.0.html
- UK CGT 2026/27: https://www.gov.uk/guidance/capital-gains-tax-rates-and-allowances
