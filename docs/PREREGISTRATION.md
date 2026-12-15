# Pre-registration (v1, 2026-12-15)

> Decision support for one person's NVDA position. **Not financial advice.**

This document fixes the models for the weekly NVDA recommendation, and the tests they must pass, **before any model is fitted**. It is phase 4 of [PLAN.md](../PLAN.md) (v1.3).

**What has been seen so far.** The baseline results on the development period ([baselines.md](baselines.md)) and the harness calibration on synthetic data ([calibration.md](calibration.md)). No holdout data, and no fitted model.

**Proof of timing.** The commit that adds this file is timestamped in git. Its SHA-256 digest is also stamped with OpenTimestamps (`PREREGISTRATION.md.ots`), which anyone can check against the Bitcoin blockchain without trusting this repository.

**If something here proves wrong or can't be done**, it is changed only by a dated entry in §14. Results under the original rule are still reported.

**Scope: tier A.** Price- and regime-based models, tested on universes that need no account. Tier B (stock-level data on the semiconductor universe U2) gets its own amendment before any U2 data is examined (§11).

## 1. The question and the answer it can get

- **The question.** Does a model that turns price and macro data into a weekly target exposure (100, 75, 50, 25 or 0%) time the market well enough to be worth following?
  - **Objective:** timing value at γ = 3 after 10 bp costs (PLAN.md §13). That is the strategy's certainty-equivalent return minus that of a constant position with the same average exposure.
  - **The bar:** it must beat that constant position **and** the best baseline, volatility targeting ([baselines.md](baselines.md)).
- **The possible answers** (§8.4):
  1. the selected model drives the recommendations;
  2. a baseline that passes the same tests drives them;
  3. the site runs in "no validated edge" mode (risk dashboard, event alerts and your own rules, labelled as such).
- **One primary hypothesis.** Development data pick exactly one strategy (§7.3). Only that strategy can earn route 1. If it fails, the runner-up gets no second chance.

## 2. Data and splits

### 2.1 Universes

| Code | Assets | Source | Market context (K features) | Role |
|---|---|---|---|---|
| **U1** | Ken French 49 industry portfolios, value-weighted, daily since July 1926 | `49_Industry_Portfolios_daily_CSV.zip` | US market: `Mkt-RF` from `F-F_Research_Data_Factors_daily_CSV.zip` plus the daily T-bill return | Development; time holdout |
| **U4** (new) | Market portfolios of Europe, Japan and Asia Pacific ex Japan, daily since July 1990, in US dollars, dividends included [live] | `Mkt-RF` from `Europe_`, `Japan_` and `Asia_Pacific_ex_Japan_3_Factors_Daily_CSV.zip`, plus the daily T-bill return | Developed markets: `Developed_3_Factors_Daily_CSV.zip` | Markets holdout, untouched |
| **U3** | NVDA | Yahoo adjusted close | SPY adjusted close (Yahoo) | Application; reported, never decides |
| **U2** | Point-in-time US semiconductors | Tiingo (free account) | SPY | Tier B (§11) |

- **Daily T-bill return.** The monthly one-month T-bill return of `F-F_Research_Data_Factors_CSV.zip`, spread with compounding over each month's sessions in the asset's own file. This is how the library defines its daily rate [live], without its rounding to 0.01% a day.
- **Market returns.** Each market return is `Mkt-RF` plus that daily rate.
- **Macro (M) features** are the same US FRED series for every universe.
- **Cash.** The same daily T-bill return in every universe.
- **Why U4.** U2 needs an account that may never exist. Holding out some of the 49 industries would be a weak test, because they share the same market history: the episodes that drive timing results (1929–32, 1987, 2008) hit every industry at once. Other markets have their own crises and their own regimes.
- **North America is excluded** because it overlaps U1.

### 2.2 Splits

| Split | Data | Use |
|---|---|---|
| **Development** | U1 decisions whose holding period ends by 2021-12-31 | Fitting, selection, every development criterion (§8.1) |
| **H1: time holdout** | U1 holding periods that end after 2021-12-31, to the last full week of the file when opened | §8.2 |
| **H2: markets holdout** | All of U4 | §8.2 |
| **NVDA** | U3 to 2021-12-31, and separately after it | Reported only |

- **Labels stay inside the development cut.** A development label that would need data after 2021-12-31 is missing. Labels are computed on data that has already been cut at the development end.
- **Opening the holdouts.** H1, H2 and NVDA after 2021 are opened once, by `python -m nvtrack.holdout`, after the development results (§9) are committed. The runner refuses to start if the working tree isn't clean or the development report isn't committed. It records the opening in the trial registry, and any rerun must reproduce the same numbers.

### 2.3 Availability

Every input is used only once it was available at the decision, 18:00 ET on the last session of the week (PLAN.md §7.1):

- prices from 30 minutes after the close;
- FRED values from 17:00 ET on the first federal business day after the observation (VIX), or the second (BAA10Y, T10Y2Y, DTB3).

## 3. Schedule, labels and scoring

- **Schedule.** The same as the baselines (`nvtrack.schedule`):
  - decide after the last session of each week;
  - trade at the next session's close;
  - holding period k runs from trade k to trade k+1.
- **Rows.** One per asset per decision where at least 252 sessions of unbroken data precede the decision session (the baselines' warm-up). A gap in the data restarts the count.
- **Notation.** R_k is the asset's return over period k and F_k the T-bill return. l_j is a daily log return and n the decision session.

Labels for the row at decision t (horizon 13 periods; the label ends at the close that ends period t+12):

| Label | Definition | Used by |
|---|---|---|
| **L1 `y_ret`** | Σ_{k=t}^{t+12} (R_k − F_k): the excess return of a position rebalanced weekly | Its mean per week is the numerator of the mean–variance optimal exposure, so it feeds the decision layer directly |
| **L2 `y_sr`** | y_ret / √(63 · σ²_63), with σ²_63 the mean of l_j² over the 63 sessions to n | Target of the mean models. Scaled by risk, so industries, markets and NVDA share one model |
| **L3 `y_rv`** | Mean of l_j² over the sessions in the label's window | Target of the variance model |
| **L4 `y_up`** | 1 if the asset compounded to more than T-bills over the 13 periods | Displayed probability |
| **L5 `y_dd`** | 1 if the asset's daily close fell more than 20% below its running peak within the window (the peak starts at the trade's close) | Displayed probability |

A label is missing if any of its 13 periods is incomplete.

- **Strategy scoring** is the baselines' scoring (`nvtrack.backtest`):
  - 10 bp per unit of exposure traded; γ = 3.
  - The utility gain each week over a constant position with the same average exposure, which pays no costs.
  - Every strategy in a comparison is scored on the same asset-weeks.
  - Timing value is 52 times the mean weekly gain, averaged across the assets scored each week.

## 4. Features

### 4.1 Definitions

Each feature is computed per asset from data up to its decision session n. Notation:

- P_j is the total-return level;
- σ_k = √(mean of l_j² over the k sessions to n);
- Σ_k l is the sum of the k log returns to n.

Every feature measured on the asset is scale-free (in units of its own risk), except `beta` and the display-only `vol_level`. One model can therefore serve assets of any volatility. The M features are the same for every asset.

| Family | Feature | Definition |
|---|---|---|
| **P** price | `mom_1m`, `mom_3m`, `mom_6m` | Σ_k l / (σ_252 √k), k = 21, 63, 126 |
| | `mom_12_1` | sum of l from session n−251 to n−21, / (σ_252 √231) |
| | `sma50_gap`, `sma200_gap` | log(P_n / mean of P over the k sessions to n) / (σ_252 √k), k = 50, 200 |
| | `high_52w` | log(P_n / max of P over the 252 sessions to n) / (σ_252 √252) |
| | `drawdown` | log(P_n / max of P since the stretch began) / (σ_252 √252) |
| | `vol_short` | log(σ_21 / σ_252) |
| | `vol_long` | log(σ_252 / median of σ_252 over all sessions of the stretch so far) |
| | `downside` | √(mean of min(l_j, 0)² over 63 sessions) / σ_63 |
| **K** market | `mkt_mom_12_1`, `mkt_sma200_gap`, `mkt_vol_short`, `mkt_drawdown` | the P definitions applied to the market-context series |
| | `beta` | slope of the asset's daily log returns on the market's, 252 sessions |
| | `idio` | 1 − their squared correlation, 252 sessions |
| | `rel_mom_6m` | `mom_6m` of the asset minus `mom_6m` of the market |
| **M** macro (FRED) | `vix` | log VIXCLS (from 1990) |
| | `credit`, `credit_change` | BAA10Y, and its change over 63 sessions (from 1986) |
| | `term` | T10Y2Y (from 1976) |
| | `bill_change` | change in DTB3 over 252 sessions (from 1954) |
| Display only | `vol_level` | log(σ_63 √252): absolute volatility, which a 20% drawdown threshold needs |

**Motivation.** These features come from the literature in PLAN.md §2 and §6.2, chosen before any model result:

- trend and time-series momentum, measured in risk units as in Moskowitz, Ooi and Pedersen (2012) [docs];
- the 52-week high and the drawdown;
- volatility regimes (Moreira and Muir 2017; Cederburg et al. 2020) [docs];
- term and credit spreads and the T-bill rate.

**Left out**, with reasons in §12: VXN and VXV (short histories), NFCI and the dollar index (need ALFRED vintages, not yet wired in), and every Tier B and C source.

### 4.2 Preprocessing (fitted on training rows only)

- **Standardising.** Each feature is standardised with its training mean and standard deviation, pooled across assets. The result is clipped to ±5.
- **Missing values.** A missing value (an M series before it starts, a market day missing) becomes 0 after standardising, i.e. the training mean. A feature with no variation in training is 0 everywhere.
- **Target clipping.** Training targets `y_sr` are clipped to ±4 so that a few crashes don't dominate a squared loss. Every evaluation uses the unclipped labels.

### 4.3 Canaries

The selected model (§7.3) is refitted in walk-forward with three pure-noise columns added:

- i.i.d. normal;
- an AR(1) per asset with weekly persistence 0.98;
- one shared AR(1) with persistence 0.98.

All three use seed 20261215. The report shows each canary's mean importance rank (|standardised coefficient| or LightGBM gain) and how far the forecasts move. This is a **diagnostic, not a criterion**: a rank-based gate would also fail good models whose signal sits in a few features. Overfitting is judged by SPA, StepM and PBO (§8.1). The canaries never enter the scored models.

## 5. The model menu

Every configuration is a trial, recorded in `docs/results/trials.jsonl` with its development results.

### 5.1 Mean models (forecast `y_sr`; pooled across U1's assets)

| Code | Model | Configurations |
|---|---|---|
| `zero` | The training mean of `y_sr` | 1 |
| `ridge` | Least squares with an L2 penalty: minimise mean squared error + λ‖b‖² on standardised features, intercept unpenalised | λ ∈ {0.1, 1, 10} |
| `lgbm` | LightGBM regression, L2 loss | 4 (below) |
| `ens` | Plain average of the `ridge` and `lgbm` forecasts chosen for that feature set (§7.3) | 1 |

- **Feature sets** for `ridge`, `lgbm` and `ens`: **P**, **PK** (P plus K) and **PKM** (P, K and M).
- **LightGBM settings:**
  - `num_leaves` ∈ {4, 8} × `n_estimators` ∈ {100, 300};
  - `max_depth` 3; `learning_rate` 0.05;
  - `min_data_in_leaf` = max(200, 1% of training rows);
  - `feature_fraction` 0.7; `bagging_fraction` 0.5 with `bagging_freq` 1; `lambda_l2` 10;
  - `seed` 20261215; `deterministic` true; `force_col_wise` true; one thread, for reproducible fits.
  - No monotone constraints: no feature's sign is settled enough in theory to impose one.
- **The mean forecast** used downstream: μ̂ = ŝ · √(63 · σ²_63), the forecast of `y_ret`.

### 5.2 Variance models (forecast `y_rv`; one fit per asset, on its own rows)

| Code | Forecast of the mean squared daily log return over the next 13 periods |
|---|---|
| `naive` | σ²_63 |
| `har` | Least squares: log y_rv on an intercept, log σ²_5, log σ²_21 and log σ²_63 (Corsi 2009 [docs], with components of a week, a month and a quarter). The forecast is exp(fit + s²/2), s² being the training residual variance. Variances are floored at 1e−12 before logs |

GARCH is left out (§12).

### 5.3 Strategies: 26 trials per universe

| Mean model | Variance model | Count |
|---|---|---|
| `zero` | `naive`, `har` | 2 |
| `ridge` λ ∈ {0.1, 1, 10} × {P, PK, PKM} | `har` | 9 |
| `lgbm` 4 configurations × {P, PK, PKM} | `har` | 12 |
| `ens` × {P, PK, PKM} | `har` | 3 |

- **Names** take the form `ridge-1-PK+har`, `lgbm-8x300-P+har`, `zero+naive` and so on.
- **What SPA, StepM and PBO compare** (§8.1): these 26 strategies together with the 7 timing baselines, 33 trials in all. Buy-and-hold is left out because its gain is identically zero.

### 5.4 Displayed probabilities (forecast-only trials; not strategies)

- **The models.** Logistic regression with an L2 penalty (mean log-loss + λ‖b‖², intercept unpenalised), λ ∈ {0.001, 0.01, 0.1}, for `y_up` and for `y_dd`: 6 trials.
- **Features:** the feature set allowed by §7.2, plus `vol_level`.

## 6. Decision layer (identical in every backtest and live)

For each asset, on each forecast path:

1. **Ratio.** R_t = μ̂_t / σ̂²_t, where σ̂²_t is 63 times the variance model's forecast. R_t is the forecast excess return per unit of variance; the risk-aversion constant cancels in step 3.
2. **Normal.** N_t is the median of R_s over this path's decisions s ≤ t for this asset. It needs at least 52 values; until then the asset isn't scored.
3. **Unrounded exposure.** q_t = min(1, max(0, R_t / N_t)) if N_t > 0, else 0.
4. **Target.** target_t = ⌊4 q_t + ½⌋ / 4, i.e. the nearest of 0, 25, 50, 75 and 100%.
5. **Hysteresis.** The position moves only when the target differs from it at two consecutive decisions, and then it moves to the latest target. A new stretch of data starts at its first target.

With `zero` and `naive`, R_t is proportional to 1/σ_63. That makes it a stepped, slower relative of the volatility-targeting baseline.

## 7. Procedure (development only, U1)

### 7.1 Splits

- **CPCV**, for choosing between models and for path distributions:
  - 10 groups of decision dates, 2 test groups: 45 splits and 9 paths;
  - purging by label end, 4-week embargo (`nvtrack.validation.cpcv`).
  - Mean models are fitted pooled on each split's training rows. `har` is fitted per asset on that asset's training rows.
  - Each path's forecasts go through §6, and every strategy is scored on the path's common asset-weeks.
- **Walk-forward**, for every formal test:
  - the first 156 decision dates only train;
  - refits every 52 dates, on rows whose labels ended by the first decision they predict (`walk_forward_splits`).
  - The walk-forward runs on through the holdout period, unchanged, when it is opened.

### 7.2 Feature families

The Harvey–Liu–Zhu bar, a t-statistic above 3, decides which feature families the selected model may use. The test is Clark–West on walk-forward forecasts of `y_sr`, with `ridge` at λ = 1:

- the per-row terms are averaged across assets on each date, with autocorrelation-consistent errors over 12 lags;
- **K** is allowed if PK beats P with t > 3;
- **M** is allowed if K is allowed and PKM beats PK with t > 3.

Every configuration is still run and counted as a trial whatever this test finds.

### 7.3 Selection

- **Which strategies can be selected:** those whose mean model uses an allowed feature set, plus `zero+naive` and `zero+har`.
- **`ens`** for a feature set averages the `ridge` and `lgbm` configurations whose strategies have the highest median CPCV-path timing value in that set.
- **The selected strategy** is the selectable one with the **highest median timing value over the 9 CPCV paths**.
- **Ties**, in order:
  1. fewer features;
  2. `zero` before `ridge` before `lgbm` before `ens`;
  3. larger λ, then fewer leaves, then fewer trees.

## 8. Criteria

### 8.1 Development (U1, walk-forward unless stated)

The selected strategy must meet all of these:

| | Criterion |
|---|---|
| **D1** | Timing value > 0, and SPA (Hansen's consistent p-value) < 0.05 for "no trial beats its constant position", over all 33 trials. StepM at 5% must include the selected strategy |
| **D2** | Timing value above volatility targeting's, and SPA p < 0.05 with volatility targeting's weekly gains as the benchmark and the other 32 trials as the alternatives. StepM must include the selected strategy |
| **D3** | PBO ≤ 0.2: CSCV with 16 blocks, on the Sharpe ratios of the 33 trials' weekly panel gains |
| **D4** | Timing value > 0 and above volatility targeting's under 2× costs, and again with one more day of lag (point estimates) |
| **D5** | Each fitted part earns its place. A mean model other than `zero`: Clark–West p < 0.05 against the training mean (and against the same model on P if it uses K or M), and squared-error skill > 0 on at least 7 of 9 CPCV paths. `har`: Clark–West p < 0.05 against `naive` on log `y_rv` (fitted log values against log σ²_63), and skill > 0 on at least 7 of 9 paths |
| **D6** | Timing value > 0 on at least 7 of the 9 CPCV paths |

- **Bootstrap.** SPA and StepM use the stationary bootstrap: 2,000 resamples, seed 20261215, mean block length set by the longest Politis–White estimate among the 33 series.
- **Calibration.** On synthetic markets these tests flag pure noise in at most 0.5% of markets. They find a graded IC 0.05 signal on 20 assets in 77% (PLAN.md §7.7).
- **The deflated Sharpe ratio** of the selected strategy (N = 33), on its gains and its active returns, is reported, not a criterion (PLAN.md §13, decision 5).

### 8.2 Holdouts (opened once, after §9's development report is committed)

| | Criterion, on H1 and on H2 separately |
|---|---|
| **H-a** | The selected strategy's timing value > 0 |
| **H-b** | Its timing value is above volatility targeting's |
| **H-c** | Median over assets of (its maximum drawdown − buy-and-hold's) ≤ 0 |
| **H-d** | Pooled over H1 and H2: its mean model, unless `zero`, has squared-error skill > 0 against the training mean. If it uses `har`, `har` has skill > 0 against `naive` |

- **How U4 and NVDA are forecast.**
  - At each date, U4 and NVDA use the U1 mean model of the latest U1 refit.
  - Their `har` models are fitted on their own data, on the same walk-forward rules (156 dates before the first forecast, a refit every 52).
- **Why only signs.** These are sign checks, because the holdouts are too short to test significance: U1's time holdout is about 250 weeks, and one asset over 1,200 weeks finds an IC 0.10 rule only 28% of the time (PLAN.md §7.7). The significance test is D1–D2, on 95 years of 49 industries.

### 8.3 Displayed probabilities

A probability is shown as a calibrated forecast only if its model, with λ chosen by mean CPCV log-loss, meets all of these:

- log-loss skill > 0 against the training base rate on at least 7 of 9 CPCV paths;
- Clark–West (Brier) p < 0.05 in walk-forward;
- walk-forward calibration slope between 0.8 and 1.2;
- log-loss skill > 0 on H1 and on H2.

Otherwise the site shows the historical frequency, labelled "no validated skill".

### 8.4 Routing

1. **The selected strategy** drives the recommendations if it meets D1–D6 and H-a to H-d.
2. **Otherwise, the simplest baseline that passes** drives them. A baseline passes if it meets, in its own right:
   - D1 (SPA over the 33 trials below 0.05, and flagged by StepM);
   - D3;
   - D4 and H-a to H-c, each against its constant position.

   On the published development results no baseline came close: SPA p = 0.082 over the 7 baselines alone, and StepM flagged none. With more trials, StepM's bar for each rule only rises, so route 2 is unlikely.
3. **Otherwise, "no validated edge" mode.**

## 9. Reporting (published whatever the outcome)

- **`docs/models.md`, the development report.** It is committed before the holdouts open, and covers:
  - every trial: CPCV-path timing values (median and range), walk-forward timing value with a 95% bootstrap CI, exposure, turnover and the stress table;
  - the family tests;
  - the selection;
  - D1–D6, each marked pass or fail;
  - both deflated Sharpe ratios;
  - the canary diagnostic;
  - the forecast tests;
  - NVDA's development results with the same models.
- **`docs/holdout.md`, the holdout report.** It covers:
  - H-a to H-d on H1 and H2;
  - NVDA after 2021;
  - the displayed-probability checks;
  - the routing decision;
  - the reasons for that decision.
- **Software versions** come from `requirements-lock.txt` at the commit of each run.

## 10. Live forward test (phase 9)

- **What runs live.** The routed configuration runs unchanged. It is refitted every 52 weeks on the walk-forward schedule, with everything known by then.
- **The ledger.** Every weekly decision goes into the append-only, hash-chained ledger (PLAN.md §7.8).
- **Quarterly reports.** They show the live timing value against the constant position and against volatility targeting, with block-bootstrap intervals, computed from the ledger only.
- **Changing the model.** Any change is a new version under a new amendment and never touches earlier ledger rows.
- **The limit of the live test.** It can't confirm skill for years (§2.1 of the plan). Its job is to catch bugs and drift, and to provide the only test the designer couldn't have seen.

## 11. Tier B (U2): fixed now, completed by amendment

- **Members.** Companies whose SEC SIC code is 3674 (semiconductors and related devices).
  - Other semiconductor-equipment codes (3559, 3825, 3827) mostly hold unrelated companies, so they are left out.
  - EDGAR gives only today's SIC code, a known limitation.
- **Ranking.** Each July, by median daily dollar volume over the previous 252 sessions; the top 40 are kept.
  - XBRL shares outstanding, the plan's market-cap source, only start around 2009.
  - Dollar volume exists whenever prices do.
- **Coverage.** Only years with at least 95% price coverage of members are used.
- **Cross-sectional holdout.** 30% of every company that is ever a member, sorted by CIK; the first ⌈0.3 n⌉ of `numpy.random.default_rng(20261215).permutation(n)`.
- **Before any U2 return or feature data is examined,** an amendment will fix the Tier B features (short interest, insider trades, filing events, earnings-day return, point-in-time fundamentals), their models and criteria.

## 12. Changes from PLAN.md v1.3, with reasons

1. **One horizon (13 weeks), and labels aligned to the decision.** The decision layer needs one forecast. The 4- and 26-week horizons would only multiply the trials.
2. **No triple-barrier label or meta-labelling.** The decision layer turns a mean and a variance into an exposure, so neither has a defined role. The calibration also showed that all-or-nothing proposals pay a variance cost that eats a weak signal (PLAN.md §7.7).
3. **No GARCH.** The CPCV training sets have gaps, which least-squares HAR handles directly and a GARCH likelihood can't.
4. **A risk-scaled target and features**, so that a model learnt on 95 years of industries can be applied to other markets and to NVDA.
5. **Relative strength against the asset's own market** instead of SMH and QQQ, which only exist for NVDA's era. VXN and VXV start in 2001 and 2007, too late to test on industries. NFCI and the dollar index wait for ALFRED vintages.
6. **The forecast calibration slope** is required only of displayed probabilities. A weak but correct mean forecast would often miss a 0.8–1.2 band by chance. If its spread is a twentieth of the outcomes' (an R² of 0.25%), the slope's standard error is about 20/√n, which is ±0.4 even with 2,500 independent observations. The mean model must instead beat the base rate (D5).
7. **The canaries** run on a copy of the selected model, and only as a diagnostic (§4.3).
8. **U4 is added** as the tier A cross-sectional holdout (§2.1). **U2 uses SIC 3674 only and is ranked by dollar volume** (§11).

## 13. Known limitations

- **Hindsight.** The designer knows market history up to mid-2026 in outline, including the 2022 bear market and the AI rally. Nothing here uses post-2021 data, and every feature predates that period in the literature, but **H1 is not blind to the designer**. U4's regional series have not been looked at. The live test is the only fully clean test.
- **Correlated markets.** U4's markets are correlated with the US. H2 is a test on other assets more than on other times.
- **Revisions.** The Ken French library rebuilds its portfolios from current CRSP data, so old values can change slightly between downloads.
- **NVDA alone can't confirm an edge.** Its results are reported for transparency only.

## 14. Amendments

Each amendment is dated, gives its reason, and says whether any affected result had been seen.

### Amendment 1 (2026-12-15): implementation details, fixed before any model was fitted

**Reason.** Writing the code (`nvtrack.experiment`, `nvtrack.strategies`, `nvtrack.model_report`) raised questions §1–§13 don't answer. They are settled here, before the first fit. Nothing above changes.

**What had been seen.** No model had been fitted, and no forecast, skill or timing value had been seen. Only the U1 table's size and its missing values had been checked: 228,473 rows, 49 industries, 4,937 decisions from 1927-05-06 to 2021-12-17, and 772 rows without a complete label.

1. **`har` needs enough rows.** An asset's `har` is fitted only if it has at least 143 training rows with a label. That is the number of labels the walk-forward's 156-date initial window holds (156 − 13). Otherwise the asset has no `har` forecast in that split, so the `+har` strategies don't score it there.
2. **Rows without a complete label.** These are the last 12 decisions, and rows with a gap in the next 13 weeks.
   - They can't train a model, but they still get forecasts and positions, scored on their weekly returns.
   - For purging, their label is taken to end at the last session of the data.
3. **Lag 2 (D4)** trades each decision's exposure one session later. Nothing is refitted, because the decision uses the same data.
4. **Ties that §7.3 leaves open.** `naive` comes before `har`. For the displayed probabilities, the larger penalty wins a tie in mean CPCV log-loss.
5. **D2's bootstrap** uses D1's block length (the longest Politis–White estimate among the 33 trials' weekly gains) and the same seed.
6. **D5, read literally.**
   - The mean model's Clark–West tests use walk-forward forecasts of `y_sr`.
   - Its skill on each CPCV path is 1 − MSE(model) / MSE(training mean), on `y_sr`.
   - For `ens` on PK or PKM, "the same model on P" is `ens` on P, with P's own parts.
   - `har`'s skill on each path is on log `y_rv`, against log σ²_63.
7. **The canaries** (§4.3).
   - One generator, seeded 20261215, draws them in this order: i.i.d. N(0, 1) per row; one AR(1) per asset over the weekly decisions; one AR(1) over the decisions, shared by all assets.
   - Each AR(1) starts from its stationary distribution and has unit variance.
   - Ranks run from 1 (most important) among all the model's features. Tied features share their mean rank.
   - "How far the forecasts move" is the mean absolute change in the walk-forward forecasts of `y_sr`, divided by their standard deviation.
   - For `ens`, both parts are refitted and shown.
8. **NVDA's development results** (§9) follow the rule §8.2 gives for the holdouts. The forecasts come from the U1 mean model of the latest walk-forward refit. `har` is fitted on NVDA's own rows (156 dates before its first forecast, then a refit every 52).
9. **U4's calendar.** The regional files share one calendar of weekdays, which includes 330 US holidays.
   - The T-bill rate is spread over that calendar (§2.1).
   - The weekly decisions are the last session of each week in it.
   - The M features' 63- and 252-session changes count its sessions.
10. **LightGBM's 100-tree models** are the first 100 trees of the 300-tree fits. With one thread and fixed seeds that is exactly the same model, which the tests check. This only saves time.

**Proof of timing.**
- `PREREGISTRATION.md.ots` stamps v1 as committed in e9935c4 (SHA-256 `e67cfebef6431675066afafa61f22e5d550c07563d8c90a66a64135d6bf916b9`).
- This amended text is stamped in `PREREGISTRATION.amendment-1.ots`. Check it with `ots verify -f PREREGISTRATION.md PREREGISTRATION.amendment-1.ots`.

### Amendment 2 (2026-12-15): how the holdouts are scored and routed, fixed before any model was fitted

**Reason.** Writing the holdout runner (`nvtrack.holdout`) raised questions that §2.2 and §8.2–§8.4 don't answer. They are settled here, before the development run and before any holdout data are read. Nothing above changes.

**What had been seen.** The same as for amendment 1. A first development run was stopped before it produced any result, so no forecast, skill or timing value had been seen. No holdout return, feature, label or forecast had been computed. For U4, only its dates and its T-bill column had been read.

1. **The data.** The holdout runner uses the files the development run downloaded. They are kept in GitHub's Actions cache, and must match the digests in `docs/results/data_snapshot.json`.
   - It never downloads again. The Ken French library revises old values (§13), so new files could change the development results. If the files are gone, opening the holdouts needs another amendment.
   - Each universe ends where the monthly T-bill file ends.
2. **The weeks.**
   - H1: U1's weeks whose holding period ends after 2021-12-31. The first is the period decided on 2021-12-23; the last is the last complete period.
   - H2: all of U4's weeks.
   - NVDA after 2021: its weeks ending after 2021-12-31.
3. **Forecasts.**
   - One walk-forward runs over U1's whole history, on §7.1's rules from its first date. Its fits up to 2021 are the development fits (item 6 checks this). Its later fits use everything known by their dates.
   - U4's and NVDA's rows are forecast by the U1 models of the latest refit at their date. This holds for the mean models and the displayed probabilities alike; the probabilities' reference is that refit's training base rate.
   - U4 and NVDA each fit `har` in their own walk-forward, on their own rows.
4. **Positions.** §6 runs over each asset's whole history, so in H1 the normal and the hysteresis carry on from development.
5. **Scoring.**
   - Each holdout is scored on its own weeks. The timing value, the constant position's average exposure and H-c use only those weeks.
   - The 26 strategies and the 8 baselines are scored on the holdout's common asset-weeks.
   - As `nvtrack.backtest` does at the start of any run of weeks, each asset enters a holdout at its first exposure, free of cost.
6. **Development is reproduced first.** Before scoring any holdout week, the runner scores the development weeks again from the whole-history walk-forward, for U1 and for NVDA. Every timing value must match `docs/results/development.json` to within 1e-9, or the runner stops.
7. **H-d, pooled.**
   - Skill = 1 − Σ (y − forecast)² / Σ (y − reference)², over all rows of H1 and H2 that have the label and both forecasts. H1's rows are U1's rows decided from 2021-12-23 on.
   - The mean model is compared with the training mean on `y_sr`. `har` is compared with log σ²_63 on log `y_rv`, as in D5.
8. **Displayed probabilities.**
   - Skill is measured on H1 and on H2 separately, at the penalty chosen in development: 1 − mean log-loss / the reference's mean log-loss, over the holdout's rows that have the label.
   - A probability is shown as calibrated only if it passed §8.3's development checks and its skill is positive on both holdouts.
9. **Route 2.**
   - A baseline's D1: its timing value is above 0, D1's SPA p is below 0.05, and StepM includes it. Its D3 is the same as the selected strategy's.
   - D4, H-a and H-b are judged against its constant position. That means a timing value above 0 under 2× costs, with lag 2, on H1 and on H2.
   - H-c is unchanged: against buy-and-hold, the plan's drawdown guardrail (PLAN.md §13, decision 1).
   - "The simplest baseline" is the first that passes in this order: `sma_200`, `sma_10_months`, `tsmom_12_1`, `trailing_stop_15`, `trailing_stop_25`, `trailing_stop_35`, `vol_target`. This is the order `nvtrack.baselines` lists them in, fixed in phase 3. Rules on one moving average come first, then a return comparison, then stops, which carry state. Last comes the only rule whose exposure varies continuously.
10. **The record.**
    - For each of the 34 trials on H1, H2 and NVDA after 2021, the runner records in the trial registry (family `holdout`):
      - the timing value;
      - the weeks scored;
      - the drawdown gap.
    - The routing decision is recorded as one more entry.
    - A rerun that finds an entry must reproduce its numbers to within 1e-9, or it stops.

**Proof of timing.** This amended text is committed before the development run. Its OpenTimestamps proof, `PREREGISTRATION.amendment-2.ots`, is made by GitHub Actions (the `stamp` step of the `research` workflow).
