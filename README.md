# What Drives the SOFR–EFFR Spread?

**A market-based approach to overnight U.S. dollar funding rates**  
Engin Yılmaz | [VeriDelisi](https://veridelisi.substack.com/) | [Research dashboard](https://veridelisi.streamlit.app/) | [USD funding market map](https://usd-funding-map.streamlit.app/)

## Research question

Rather than treating the SOFR–EFFR spread as a single price, this project asks two distinct questions: **what determines SOFR, and what determines EFFR?** The rates are benchmarks for different markets, with different participants, collateral requirements and funding motives.

- **SOFR** measures the cost of borrowing cash overnight against U.S. Treasury collateral in the repo market. Treasury collateral supply, cash availability, intermediation constraints and settlement flows can affect this rate.
- **EFFR** measures overnight unsecured federal funds transactions. Federal Home Loan Banks (FHLBs) are important lenders; banks and U.S. branches of foreign banks are borrowers. The ability of eligible banks to earn interest on reserve balances and the alternative investment opportunities of lenders influence the rate.

Both markets respond to monetary policy, but not necessarily in the same way. A widening spread may reflect a rise in secured funding pressure, a decline in unsecured funding rates, or both. The intent is to identify the market in which the divergence emerges and test whether this approach improves forecasting.

## 1. A common monetary-policy anchor

Let IORB denote the interest rate on reserve balances. All gaps below are in basis points (published rates in percent multiplied by 100 after subtraction).

```math
s_t=100(\mathrm{SOFR}_t-\mathrm{IORB}_t),\qquad
f_t=100(\mathrm{EFFR}_t-\mathrm{IORB}_t)
```

The accounting identity is exact:

```math
100(\mathrm{SOFR}_t-\mathrm{EFFR}_t)=s_t-f_t
```

Estimate the two gaps separately and recover the implied spread forecast. Subtracting IORB removes a common administered-rate level; it does not eliminate all monetary-policy effects.

## 2. Which variables belong in which market?

| Daily variable | SOFR equation | EFFR equation | Economic rationale |
|---|:---:|:---:|---|
| SOFR transaction volume | ✓ | | Secured-market activity and financing demand |
| EFFR transaction volume | | ✓ | Unsecured funding activity; a proxy, not a measure of FHLB supply alone |
| TGA closing balance | ✓ | | Treasury cash movements and liquidity conditions |
| Net Treasury bill issuance | ✓ | | Settlement flows and collateral supply; issuance minus redemptions |
| ON RRP accepted amount | ✓ | ✓ | Cash allocated to the Fed's overnight investment facility; a common liquidity proxy |
| ON RRP award rate minus IORB | | ✓ | Observed relative alternative investment return for eligible lenders |
| Own prior-day rate gap | ✓ | ✓ | Persistence in each market (forecast specification) |
| Month/quarter-end proximity | ✓ | ✓ | Predictable reporting and balance-sheet calendar effects |

**Hypotheses, not predetermined coefficient signs.** For SOFR, more collateral to be financed or scarcer cash may raise repo rates relative to IORB. The net effect can depend on who buys bills, which cash balances are used and dealer capacity. For EFFR, greater borrowing demand or a more attractive outside investment option for lenders can affect bargaining with banks. Volumes and rates are jointly determined, so same-day regression coefficients are associations, not proof of causality.

Total repo volume is left out of the initial specification because it overlaps with SOFR volume. Weekly reserve balances are deliberately excluded from the daily model rather than interpolated or repeated across trading days. That is not a claim that aggregate reserves are irrelevant. Daily FHLB-specific lending liquidity and dealer balance-sheet capacity are important omitted mechanisms; aggregate EFFR volume is only a proxy for activity. Net bill issuance is a flow, not the level of bills outstanding.

## 3. Econometric specification

First estimate separate **same-day OLS association models**, with Newey–West heteroskedasticity/autocorrelation-consistent standard errors (five lags). Report coefficients and in-sample R². Then estimate **one-step-ahead dynamic ARX models**:

```math
s_t=\alpha_s+\phi_s s_{t-1}+\beta_s V^{SOFR}_{t-1}
+\gamma_s TGA_{t-2}+\delta_s Bills_{t-2}
+\theta_s RRP_{t-1}+\lambda_s C_t+u_t
```

```math
f_t=\alpha_f+\phi_f f_{t-1}+\beta_f V^{EFFR}_{t-1}
+\theta_f RRP_{t-1}+\eta_f(r^{RRP}_{t-1}-IORB_{t-1})
+\lambda_f C_t+v_t
```

Here `C_t` includes an indicator for the last three calendar days of the month and an incremental quarter-end indicator. The previous matched funding-market session is `t-1`, not the previous calendar day. TGA and bill issuance use two-session lags as a conservative allowance for next-day DTS publication later than the morning rate releases. The forecast is conditional on the previous-session NY Fed rates already being published. The ON RRP rate is the observed award rate, not a reconstructed offered rate. Any constant or exactly collinear predictor is automatically excluded using training data only; the JSON report identifies excluded terms. In particular, a constant ON RRP–IORB gap cannot be identified separately from the intercept.

The implied forecast in basis points is:

```math
\widehat{Spread}_t=\hat{s}_t-\hat{f}_t
```

## 4. Forecast evaluation

The default sample starts on **January 1, 2025** and ends at the latest requested date. The last 63 complete matched trading observations are held out chronologically. Each forecast is made from earlier observations only, refitting the models one day at a time; the newly observed day's realized rates can enter subsequent forecasts, never its own. Lags are created before dropping incomplete rows. No random train/test split is used.

On the **same test dates**, compare:

1. Separate SOFR/IORB and EFFR/IORB ARX models.
2. Direct spread ARX model.
3. Direct spread AR(3).
4. Direct two-regime threshold AR(3): training-only threshold selection over lagged SOFR volume, TGA and net bill issuance; each regime must contain at least 15% of the training sample. This is inspired by the earlier threshold-model experiment, but with conservative fiscal-data lags and a new common sample; it is not an exact replication of its previous results.
5. Naive persistence: previous trading day's observed SOFR–EFFR spread.

Report out-of-sample RMSE, MAE, bias (all in bp), and R² using held-out actual-mean variance as denominator. Also score the two individual gap forecasts. The smallest RMSE on one test period does not establish statistical superiority or guarantee future accuracy. The public APIs supply current/revised historical data rather than timestamped point-in-time vintages; this is a release-lag-aware pseudo-out-of-sample evaluation, not a verified real-time trading backtest.

### Initial API-based results (December 24, 2026 data request)

Latest matched observation: December 23, 2026. There are 493 matched dates (488 complete after lags), with the last 63 complete dates (September 23–December 23, 2026) evaluated out of sample.

| Spread forecast model | RMSE (bp) | MAE (bp) | Out-of-sample R² |
|---|---:|---:|---:|
| Direct threshold AR(3) | **1.738** | **1.410** | **0.730** |
| Direct AR(3) | 1.841 | 1.413 | 0.697 |
| Naive previous spread | 1.919 | 1.460 | 0.671 |
| Direct ARX | 2.021 | 1.523 | 0.635 |
| Separate market ARX models | 2.038 | 1.542 | 0.629 |

The separate models forecast EFFR–IORB much more accurately (RMSE 0.124 bp, test R² 0.925) than SOFR–IORB (RMSE 2.061 bp, test R² 0.647). This suggests that secured-market movements are the harder forecasting problem over this particular test period. The direct threshold model is the best initial spread forecaster; separating the two markets is an economically useful diagnostic but not yet a forecast-accuracy improvement. In these data the ON RRP award rate is exactly 15 bp below IORB throughout, so its relative-rate coefficient is not separately identified and is omitted automatically. These results are a dated snapshot; rerun to refresh.

## 5. Data — live official data services only

No Excel inputs, manually downloaded datasets, scraping or committed credentials. The raw panel is assembled in memory every run.

| Series | Official source | Unit |
|---|---|---|
| SOFR, SOFR volume | [NY Fed secured reference rates API](https://markets.newyorkfed.org/static/docs/markets-api.html) | %, USD bn |
| EFFR, EFFR volume | [NY Fed unsecured reference rates API](https://markets.newyorkfed.org/static/docs/markets-api.html) | %, USD bn |
| TGA closing balance | [Treasury Fiscal Data, DTS operating cash balance](https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/) | USD bn |
| Net marketable T-bill issuance | [Treasury Fiscal Data, DTS public debt transactions](https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/public-debt-transactions) | USD bn |
| IORB | [FRED IORB](https://fred.stlouisfed.org/series/IORB) | % |
| ON RRP amount | [FRED RRPONTSYD](https://fred.stlouisfed.org/series/RRPONTSYD) | USD bn |
| ON RRP award rate | [FRED RRPONTSYAWARD](https://fred.stlouisfed.org/series/RRPONTSYAWARD) | % |

The Treasury API reports amounts in millions; divide by 1,000 for billions. The bill flow includes marketable regular and cash-management bill issues, less reported marketable bill redemptions. On the TGA closing balance row, current DTS structure reports the amount in `open_today_bal`; use `close_today_bal` if populated. The NY Fed volumes are already in billions. In models, SOFR volume, TGA and ON RRP amount are scaled per $100 billion; EFFR volume and bill issuance per $10 billion. Gaps are in bp.

The panel uses the intersection of SOFR and EFFR effective dates. Missing data are reported and never zero-filled or interpolated. If the FRED API key is supplied, the code uses the [official FRED JSON observations API](https://fred.stlouisfed.org/docs/api/fred/series_observations.html). Without a key it retrieves the official FRED machine-readable CSV endpoint directly in memory (not an Excel file or HTML scraper). Use `--strict-fred-api` to require the authenticated JSON API. NY Fed and Treasury endpoints do not require credentials.

## 6. Reproduce the study

Python 3.10+ recommended.

```bash
git clone https://github.com/veridelisi/SOFR-EFFR-Spread.git
cd SOFR-EFFR-Spread
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py --start 2025-01-01
```

Optional FRED JSON API (get your own free key; do not commit it):

```bash
# Linux / macOS
export FRED_API_KEY="YOUR_FRED_API_KEY"
python run.py --strict-fred-api
```

```powershell
# Windows PowerShell
$env:FRED_API_KEY = "YOUR_FRED_API_KEY"
python run.py --strict-fred-api
```

For a one-session forecast after the last published pair of rates, explicitly provide the target trading date (replace YYYY-MM-DD with the actual next common session):

```bash
python run.py --forecast-date YYYY-MM-DD
```

The target date is checked against an approximate U.S. federal-holiday/Good-Friday calendar; confirm special market closures and that the previous session's rates have been published. If target-date IORB is not available, the code reports the component gaps and spread; supply `--iorb` in percent to additionally obtain conditional absolute rate forecasts. The script does not assume that missing market data can be replaced by stale rates.

Generated under `results/` (not required as inputs and ignored by Git):

- `daily_data.csv` — current aligned API observations.
- `model_results.json` — data coverage, coefficients, HAC p-values, in-sample R², held-out metrics and optional next-session forecast.
- `walk_forward_forecasts.csv` — daily actual and one-step predictions with training sizes and threshold choices.
- `forecast_comparison.png` — actual and forecasted market gaps and spreads.

Code organization: `data.py` handles API retrieval and validation; `models.py` builds lagged features, estimates regressions and evaluates forecasts; `run.py` orchestrates execution and draws results. Run local unit tests with `python -m unittest discover -s tests -v`.

## 7. Streamlit research dashboard

The same API-driven models are available in an independent [Streamlit entry point](app.py).

Run locally:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

For Streamlit Community Cloud, choose repository `veridelisi/SOFR-EFFR-Spread`, branch `main`, and entry point `app.py`. The app works without credentials using FRED's public data endpoint. To use the authenticated FRED JSON API, optionally set `FRED_API_KEY` as a root-level secret in the Streamlit **Advanced settings** (never commit the value).

The default observation window begins January 1, 2025. The sidebar lets readers change the sample, refresh the official data, and navigate between market overview, walk-forward forecasts, regression estimates and methodology. Data are cached for 30 minutes; backtests are computed only when requested and cached by their sample and holdout length. Downloadable CSV outputs are generated from the live API observations and are never used as inputs. The next-session forecast is for the next unobserved matched effective date, not necessarily tomorrow.

## Further reading

- New York Fed, [Who's Borrowing and Lending in the Fed Funds Market Today?](https://libertystreeteconomics.newyorkfed.org/2023/10/whos-borrowing-and-lending-in-the-fed-funds-market-today/)
- New York Fed, [Secured Overnight Financing Rate Data](https://www.newyorkfed.org/markets/reference-rates/sofr)
- New York Fed, [Effective Federal Funds Rate Data](https://www.newyorkfed.org/markets/reference-rates/effr)
- Conrad Voigt, [Regime Dynamics in Overnight Funding Markets: Modeling the SOFR vs EFFR Spread](https://conradvoigt.github.io/Regime%20Dynamics%20in%20Overnight%20Funding%20Markets%20SOFR%20vs%20EFFR.pdf)
- VeriDelisi, [Understanding the Structure of the Repo Market](https://veridelisi.substack.com/p/understanding-the-structure-of-the) and [Repo Market Visualized](https://veridelisi.substack.com/p/repo-market-visualized-how-does-it)
