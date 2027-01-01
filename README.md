# What Drives the SOFR–IORB Spread?

**VeriDelisi research | Engin Yılmaz**  
[Research dashboard](https://sofr-effr-spread.streamlit.app/) · [USD funding market map](https://usd-funding-map.streamlit.app/) · [Substack](https://veridelisi.substack.com/)

## Research focus: from SOFR–EFFR to SOFR–IORB

Our initial work investigated the divergence between secured and unsecured overnight dollar funding rates. EFFR is typically close to the interest rate on reserve balances (IORB); Federal Home Loan Banks are important federal funds lenders, and banks including U.S. branches of foreign banks are important borrowers. The relative stability of the unsecured rate motivates examining secured funding pressure directly. This is not a claim that EFFR is mechanically fixed or that all federal funds trades have the same motive.

The primary outcome is now **SOFR minus IORB in basis points**, rather than SOFR–EFFR. SOFR is a Treasury-collateralized overnight borrowing benchmark, while IORB is the administered rate paid on eligible reserve balances. Removing the policy anchor focuses attention on fluctuations in secured funding relative to that anchor. It does not eliminate all monetary-policy effects.

## Six IORB regimes: one pooled equation

The policy rate changed five times from January 2025 through the December 23, 2026 observation cutoff. A regime is a **consecutive spell of unchanged IORB**, not simply a rate level. The repeated 3.90% and 4.15% rates are distinct spells. The current code identifies spells from the daily official IORB calendar, so additional rate changes create additional regimes automatically.

| Regime | First observation | Last observation | IORB | Trading dates |
|---|---|---|---:|---:|
| 1 | 2025-01-02 | 2025-09-17 | 4.40% | 178 |
| 2 | 2025-09-18 | 2025-10-29 | 4.15% | 29 |
| 3 | 2025-10-30 | 2025-12-10 | 3.90% | 28 |
| 4 | 2025-12-11 | 2026-09-16 | 3.65% | 191 |
| 5 | 2026-09-17 | 2026-12-09 | 3.90% | 57 |
| 6 | 2026-12-10 | 2026-12-23 | 4.15% | 10 |

The pooled model allows a regime-specific intercept and common slopes. Within-regime variation is the identifying variation for the slopes. Subtracting IORB from SOFR with regime fixed effects changes intercepts and overall R², but not the slope coefficients or within-regime fit relative to the same raw-SOFR specification.

## Current econometric specification

Let the target be the gap in bp. The current full specification is:

```math
100(\mathrm{SOFR}_t-\mathrm{IORB}_t)=
\alpha_{g(t)}+\beta_1 V_t+\beta_2 C_t+\beta_3 TGA_t+\beta_4 D_t+\epsilon_t
```

- V: SOFR transaction volume per $100 billion.
- C: net marketable Treasury notes and bonds issuance (issues minus redemptions), per $10 billion.
- TGA: Treasury General Account closing balance per $100 billion.
- D: coupon settlement indicator, 1 on the issue/settlement date of a Treasury note or bond, 0 otherwise. This includes applicable reopenings. It is a date indicator, not the award amount or the actual net cash payment.

We compare four OLS models on the exact same complete observations: regime intercepts alone; the three continuous variables; volume/TGA/settlement indicator; and all four variables. Inference uses Newey–West HAC standard errors with five observation lags. Constant or exactly collinear terms are reported as nonidentified and omitted. No missing values are imputed. Observed coefficients are associations, not causal effects.

### Current results (December 23, 2026 cutoff; 493 observations)

| Predictor (full model) | Coefficient, bp | HAC p-value |
|---|---:|---:|
| SOFR volume / $100bn | +1.6115 | <0.001 |
| Net coupon issuance / $10bn | +0.3862 | 0.0021 |
| TGA balance / $100bn | +1.5397 | <0.001 |
| Coupon settlement dummy | +0.9520 | 0.1182 |

| Model | In-sample R² | Adjusted R² | Within-regime R² | RMSE (bp) |
|---|---:|---:|---:|---:|
| Regime fixed effects only | 0.4584 | 0.4529 | 0.0000 | 4.544 |
| Three continuous drivers | 0.6792 | 0.6739 | 0.4077 | 3.497 |
| Volume + TGA + settlement dummy | 0.6753 | 0.6699 | 0.4005 | 3.518 |
| All four drivers | 0.6801 | 0.6742 | 0.4094 | 3.492 |

The coupon indicator has a coefficient of +2.752 bp (HAC p=0.0000042) when it replaces net coupon issuance. In the full equation its additional effect is not conventionally significant. The within-regime correlation between net coupon issuance and the indicator was about 0.824, so they capture overlapping settlement-related activity. Both specifications are retained. **These are in-sample same-day regressions, not forecast results.** A future forecasting experiment must use predictors available at the forecast origin, fit on preceding dates only, and address the introduction of new regimes; settlement schedules are known in advance, whereas realized daily volume and DTS values may not be.

## Official data sources — no Excel or scraping

| Series | Source and definition |
|---|---|
| SOFR and SOFR volume | [New York Fed reference rates API](https://markets.newyorkfed.org/static/docs/markets-api.html), secured SOFR endpoint; percent and USD billions |
| IORB | [FRED IORB](https://fred.stlouisfed.org/series/IORB), daily calendar, percent |
| TGA | [Daily Treasury Statement operating cash balance](https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/operating-cash-balance), TGA closing balance row |
| Net coupon issuance | [DTS public debt transactions](https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/public-debt-transactions), marketable Notes and Bonds, issues less redemptions; USD millions converted to billions |
| Coupon settlement dates | [Treasury Securities Auctions Data](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/treasury-securities-auctions-data), `issue_date`, `security_type` Note or Bond |

Treasury Fiscal Data and NY Fed APIs are public and require no login. FRED uses its [JSON observations API](https://fred.stlouisfed.org/docs/api/fred/series_observations.html) if a root-level `FRED_API_KEY` Streamlit secret or environment variable is available, otherwise the official machine-readable CSV endpoint. No secrets are stored in the repository. The panel uses SOFR effective dates, not EFFR availability. TGA and coupon amounts are matched without interpolation; the auction response is paginated and checked for completeness before constructing the indicator. The separate reported inflation-protection increment and Federal Financing Bank securities are excluded from net coupon issuance. The sample begins at the selected date, so the first spell may be partial.

## Detailed research history and candidate variables for future work

This section deliberately retains previous results rather than discarding rejected variables. The results below refer to specific December 2026 evaluations; they are not directly comparable across different dependent variables, holdouts or sample definitions.

| Variable explored | Official source / series | Finding and status |
|---|---|---|
| SOFR transaction volume | NY Fed secured reference rates API | Pooled within-regime Pearson r=0.452; positive in all six spells. Retained. |
| Net coupon issuance | Treasury DTS public debt transactions | Within-regime r=0.393; positive in all six spells. Retained. |
| TGA closing balance | Treasury DTS operating cash balance | Within-regime r=0.215; positive in all six spells. Retained. |
| Coupon settlement dummy | Treasury auctions issue date, Note/Bond | 8 of 10 largest daily SOFR increases; largest jump in each spell was on a coupon settlement day. Retained as full/alternative model. |
| Net T-bill issuance | Treasury DTS marketable Bills, issues less redemptions | Within-regime r=0.088; mixed across spells. Excluded from current core; keep for future tests. |
| Primary dealer auction awards | Treasury auctions `prim_deal_comp_par_awarded`, USD par amount by issue date | Within-regime r=0.082; weak. In direct daily SOFR level correlation r=-0.036; spread correlation r=+0.082. Flow, not inventory or actual net cash payment. |
| Primary dealer net Treasury positions | [NY Fed Primary Dealer Statistics](https://markets.newyorkfed.org/api/pd/get/PDPOSGST-TOT.json), PDPOSGST-TOT, weekly net outright positions excluding TIPS | Same-date SOFR–EFFR r=0.433 (2025), 0.095 (2026), 0.047 overall (101 matched observations). Not gross holdings. No daily forward-fill. |
| Total repo volume | [OFR Short-Term Funding Monitor, market digest chart 26](https://www.financialresearch.gov/short-term-funding-monitor/market-digests/volume/chart-26/), tri-party, DVP, GCF | Overlaps with SOFR volume; removed to reduce multicollinearity. |
| Reserve balances | [FRED WRBWFRBL](https://fred.stlouisfed.org/series/WRBWFRBL), Fed H.4.1 | Weekly, not a daily predictor without a mixed-frequency design; relationship with spread appears weaker in parts of sample. |
| EFFR and EFFR volume | [NY Fed unsecured reference rates API](https://markets.newyorkfed.org/static/docs/markets-api.html) | Legacy models remain available; EFFR–IORB dynamic test RMSE 0.125 bp and R² 0.924 on the old holdout. |
| ON RRP amount and ON RRP award rate minus IORB | [FRED RRPONTSYD](https://fred.stlouisfed.org/series/RRPONTSYD), [RRPONTSYAWARD](https://fred.stlouisfed.org/series/RRPONTSYAWARD) | Removed by research design; the relative award rate was constant in an earlier sample and not separately identified. |
| Month/quarter/year end and lagged gaps | Derived from calendar or earlier observations | Used in legacy forecast specifications; reporting dates and persistence remain candidate controls. |

### Correlations within each unchanged IORB spell (SOFR levels)

| IORB spell | Net coupon | Dealer awards | Net T-bill | TGA | SOFR volume |
|---|---:|---:|---:|---:|---:|
| 4.40% (2025) | .394 | .090 | .178 | .185 | .456 |
| 4.15% (2025) | .244 | .194 | .387 | .784 | .789 |
| 3.90% (2025) | .716 | .133 | .056 | .362 | .381 |
| 3.65% (2025–26) | .377 | .038 | -.080 | .264 | .445 |
| 3.90% (2026) | .327 | .089 | .228 | .246 | .777 |
| 4.15% (2026) | .450 | .251 | -.383 | .809 | .412 |

The pooled within-regime correlations above are correlations after demeaning both series within their respective spell, not an arithmetic mean of the six coefficients. The last regime contains only ten trading observations. Correlations are descriptive and serial dependence matters for inference.

### Settlement timing and SOFR spikes

Across 487 within-regime daily changes (first observation of each spell excluded), coupon settlement days were only 67 days (13.8%). SOFR rose an average of +3.36 bp on coupon settlement days versus -0.53 bp on other days; it rose on 79.1% versus 32.6% of those days. All five increases of at least 10 bp occurred on coupon settlement dates. All ten largest increases occurred on a Treasury settlement date (bills or coupons); eight were coupon dates, ranking ties chronologically (including all +7 bp ties, 10 of 13 are coupon dates). In every spell the maximum upward daily change occurred on a coupon date. The last spell had only one coupon settlement day.

A pooled change regression with separate bill and coupon settlement indicators, IORB spell, weekday, month-end and quarter-end controls found a coupon coefficient +3.685 bp (HAC p<0.001), while the bill coefficient +2.004 bp was not significant (p=0.204). This is a different outcome from the level gap model and an exploratory association, not a causal estimate.

### Earlier forecasting benchmark: SOFR–EFFR (archived)

The previous 63-session expanding-window test (September 23–December 23, 2026) used data available with conservative release lags. These are **out-of-sample** spread forecast metrics, unlike the current in-sample gap regressions.

| Legacy model | RMSE (bp) | MAE (bp) | Test R² |
|---|---:|---:|---:|
| Direct threshold AR(3) | 1.738 | 1.410 | 0.730 |
| Direct AR(3) | 1.841 | 1.413 | 0.697 |
| Naive previous spread | 1.919 | 1.460 | 0.671 |
| Direct ARX | 2.003 | 1.513 | 0.641 |
| Separate market ARX | 2.027 | 1.537 | 0.633 |
| Direct ARX plus dealer awards | 1.958 | 1.421 | 0.657 |
| Separate ARX plus dealer awards | 1.993 | 1.459 | 0.645 |
| Threshold AR(3), dealer award added as candidate regime variable | 1.754 | 1.257 | 0.725 |

See [the preserved previous methodology](LEGACY_SOFR_EFFR.md) and original `models.py`, `run.py`, `dashboard.py` and `legacy_app.py`. The dealer-award extensions were exploratory tests, not incorporated in the old production pipeline. Next step: one-step walk-forward evaluation of the new SOFR–IORB candidates using lagged realized predictors and known settlement dates, including a persistence benchmark.

## Latest one-session SOFR–IORB forecast

The Streamlit **Model estimates** page includes a latest-date holdout forecast (and, when the next candidate session is due but SOFR is unpublished, a forecast for that session). The target effective date is excluded from all training and model selection. Candidates are consecutive IORB fixed effects alone; lagged versions of the core, settlement and full specifications; a dynamic full version with a lagged spread; an AR(1) with regime effects; and the previous-spread persistence benchmark.

On the same preceding complete dates, the last 60 eligible observations (at least 20, after at least 60 training observations) are evaluated with expanding-window, one-session-ahead forecasts. The model with the lowest RMSE, then MAE, is refitted on observations strictly before the target. Forecast inputs use previous published SOFR spread and volume, two-session-lagged Treasury net coupon issuance and TGA, the scheduled coupon settlement indicator and known IORB. The forecast timing assumes the prior SOFR release has occurred; it does not use target-day realized rates, volume or Treasury balances. New regime effects initially use the previous regime effect. Published target SOFR is shown solely for comparison; the next candidate session uses a federal-holiday calendar (not a definitive SOFR holiday calendar), official target IORB and the Treasury auction schedule. This is a historical-data backtest, not a point-in-time vintage test or a guarantee of forecast accuracy. Missing required inputs prevent a forecast rather than being filled.

## Dynamic quantile regression — forecast uncertainty

In addition to the RMSE-selected point forecast, the Model estimates page estimates conditional Q10, Q25, Q50, Q75 and Q90 forecasts of SOFR minus IORB. The dynamic specification uses consecutive IORB fixed effects, the previous spread and SOFR volume, two-session-lagged net coupon issuance and TGA, and the scheduled coupon settlement dummy. Each quantile minimizes its own asymmetric absolute (pinball) loss using linear programming. It is fitted only on dates preceding the target and tested with the same expanding-window validation dates as the point forecast. For an unseen policy regime, the last known regime effect is used temporarily. Missing required data are not imputed.

The dashboard reports the median point forecast, Q10–Q90 nominal 80% predictive interval, corresponding implied SOFR rates, Q25–Q75 nominal 50% interval coverage, actual historical coverage, mean interval width and per-quantile pinball loss. This is a conditional prediction interval, not a coefficient confidence interval. Separately fitted raw quantiles may cross; the forecast values are monotonically rearranged (sorted) at each validation date and target before display and scoring. The raw crossing count is disclosed. Model selection for the main point forecast is unchanged.

### Exploratory results as of 23 December 2026

The original comparison used 493 daily observations (six IORB regimes), 491 complete lagged observations and the last 60 sessions (28 September–23 December 2026). Before monotone rearrangement:

| Forecast model | RMSE (bps) | MAE (bps) | Out-of-sample R² |
|---|---:|---:|---:|
| Dynamic OLS | 1.762 | 1.441 | 0.7428 |
| Dynamic quantile median | 1.820 | 1.470 | 0.7257 |

The unadjusted Q10–Q90 interval covered 46 of 60 observations (76.7%), and raw quantiles crossed on five validation dates. These are archived exploratory figures, not current or rearrangement-adjusted results; the app recalculates its metrics from the API data. The point-forecast OLS model performed better in this test, while quantile regression provides useful distribution and risk information.

A separate same-day, six-regime fixed-effects exploratory analysis yielded the following conditional association coefficients (not causal estimates or forecast coefficients):

| Predictor (scale) | Q10 | Q25 | Q50 | Q75 | Q90 |
|---|---:|---:|---:|---:|---:|
| SOFR volume ($100bn) | 1.77 | 1.64 | 1.53 | 1.61 | 1.51 |
| Net coupon issuance ($10bn) | 0.31 | 0.27 | 0.20 | 0.42 | 0.93 |
| TGA ($100bn) | 1.91 | 1.89 | 1.70 | 1.47 | 0.83 |
| Coupon settlement dummy | -1.09 | 0.50 | 1.24 | 0.75 | -0.18 |

Exploratory 95% percentile bootstrap intervals (199 replicates, five-day circular blocks within regimes) suggest net coupon issuance is positively associated with upper quantiles, but the Q90–Q50 difference is not statistically distinguishable from zero. The TGA Q90–Q50 difference is negative (approximately -0.87 bps, interval -1.56 to -0.06). These are provisional, not multiple-testing-adjusted inference.

### Interactive charts

Every time-series chart on the current SOFR–IORB dashboard includes a date range slider below the plot. Drag its handles to choose the visible period, use the date presets or drag/scroll inside the plot to zoom; double-click or choose Reset axes to return to the full view. The forecast chart overlays actual spreads, the quantile median and nominal 80% forecast envelope with the selected point forecast for the target session.

## Daily drivers and potential drivers

The Market overview compares SOFR transaction volume, net coupon issuance and the TGA balance (left axis, USD billions) with the daily SOFR–IORB spread (right axis, basis points). The coupon settlement indicator is displayed as red event markers on the spread itself; hover over an event for its date and net/gross coupon issuance. Dotted vertical lines identify transitions between consecutive IORB regimes in these charts. All charts retain the date slider, zoom and date-range presets.

The separate **Potential drivers — exploratory analysis** selector allows comparison with the same spread without adding any variable to the production model or forecast. Additional API series are fetched only when their source is selected and cached for 30 minutes.

| Candidate series | Calculation / source |
|---|---|
| Dispersion, upper tail, lower tail, interquartile range | NY Fed SOFR API: P99 − P1, P99 − SOFR, SOFR − P1, P75 − P25 respectively, in bps; percentiles are volume-weighted |
| Net T-bill issuance; gross coupon issuance | Treasury DTS marketable public debt transactions: bill issues less redemptions; gross notes and bonds issued before redemptions |
| Primary dealer auction awards | Treasury auctions API, competitive primary dealer par awarded, aggregated separately by auction close or issue date |
| Total, tri-party, DVP and GCF repo transaction volume | OFR Short-Term Funding Monitor chart 26; total only when all three components are published |
| Fed overnight repo; ON RRP | FRED RPONTSYD, RPONAGYD, RPONMBSD (sum of accepted amounts); RRPONTSYD |
| Reserve balances; primary dealer net Treasury positions | FRED WRBWFRBL; NY Fed PDPOSGST-TOT, weekly net outright positions excluding TIPS |
| Primary dealer net repo financing; repo/reverse repo ratio | NY Fed SBN2024: six PDSORA (securities out) and six PDSIRRA (securities in) Treasury financing series, excluding TIPS. Net = gross repo less gross reverse repo (USD bn); ratio = gross repo divided by gross reverse repo (×). All twelve components must be present; zero reverse repo makes the ratio undefined. Original weekly reporting dates only; release lag applies. |

The charts report same-day and previous-SOFR-session Pearson correlations for daily data, or exact observation-date correlation for weekly data. Weekly observations are never interpolated or forward-filled. These are full selected-sample descriptive correlations, not time-series-corrected inference, causal estimates or real-time forecast evaluations. Some variables contain SOFR mechanically, and publication lags matter. Gross issuance and auction awards are not necessarily net dealer funding needs.

Archived expanding-window Dynamic OLS comparison, adding one lagged distribution variable at a time (test sessions ending December 23, 2026):

| Added predictor | 60-session RMSE (bps) | 60-session OOS R² | 120-session RMSE (bps) | 120-session OOS R² |
|---|---:|---:|---:|---:|
| None (benchmark) | 1.7624 | .7428 | 1.8630 | .7309 |
| Dispersion | 1.7103 | .7578 | 1.8366 | .7384 |
| Upper tail | 1.7838 | .7366 | 1.8554 | .7331 |
| Lower tail | 1.7166 | .7560 | 1.7853 | .7528 |
| Interquartile range | 1.8180 | .7264 | 1.8846 | .7246 |

These historical tests do not establish a permanent forecast improvement; the current production specification and forecast selection are unchanged.

## Reproduce

```bash
python -m pip install -r requirements.txt
python sofr_iorb.py --start 2025-01-01 --end 2026-12-23
streamlit run app.py
```

Omit `--end` to refresh to the latest requested date. Results are generated in `results-sofr-iorb/`: daily data, fitted values, regimes, and JSON model estimates. Run `python -m unittest discover -s tests -v` after installing dependencies. The old SOFR–EFFR research remains reproducible via `python run.py` and `streamlit run legacy_app.py`.

## Further reading

- [Who's Borrowing and Lending in the Fed Funds Market Today? — New York Fed](https://libertystreeteconomics.newyorkfed.org/2023/10/whos-borrowing-and-lending-in-the-fed-funds-market-today/)
- [SOFR methodology — New York Fed](https://www.newyorkfed.org/markets/reference-rates/sofr)
- [Regime Dynamics in Overnight Funding Markets — Conrad Voigt](https://conradvoigt.github.io/Regime%20Dynamics%20in%20Overnight%20Funding%20Markets%20SOFR%20vs%20EFFR.pdf)
- [Year-End Pressures — Conks](https://www.conks.plumbing/p/plumbing-feed-year-end-pressures)
- [VeriDelisi research notes](https://veridelisi.substack.com/)
