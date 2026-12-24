"""Run the research pipeline. Inputs are fetched online on every execution."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar, GoodFriday

from data import fetch_data
from models import (ALL_X, EFFR_SAME, EFFR_X, SOFR_SAME, SOFR_X, common_sample,
                    describe, features, forecast_row, walk_forward)


def plot_forecasts(f, path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    ax = axes[0]
    ax.plot(f.index, f.sofr_gap_actual, color="#192f45", label="Actual")
    ax.plot(f.index, f.sofr_gap_pred, color="#dd8151", ls="--", label="One-step forecast")
    ax.set_title("Secured funding: SOFR − IORB", loc="left")
    ax = axes[1]
    ax.plot(f.index, f.effr_gap_actual, color="#192f45", label="Actual")
    ax.plot(f.index, f.effr_gap_pred, color="#dd8151", ls="--", label="One-step forecast")
    ax.set_title("Unsecured funding: EFFR − IORB", loc="left")
    ax = axes[2]
    ax.plot(f.index, f.actual, color="#192f45", linewidth=2, label="Actual")
    ax.plot(f.index, f.separate_arx, color="#dd8151", ls="--", label="Separate market models")
    ax.plot(f.index, f.direct_threshold_ar3, color="#438b82", ls=":", label="Direct threshold AR(3)")
    ax.set_title("SOFR − EFFR: out-of-sample forecast comparison", loc="left")
    for ax in axes:
        ax.set_ylabel("Basis points")
        ax.grid(axis="y", alpha=.18)
        ax.legend(loc="upper left", ncol=2, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("VeriDelisi | Overnight USD funding markets", fontsize=16, fontweight="bold")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def next_target(panel, target):
    """Validate against an approximation to the shared market calendar."""
    date = pd.Timestamp(target).normalize()
    last = panel.index[-1]
    # US federal holidays and Good Friday are a conservative proxy. The user
    # must verify special holidays/market closures before choosing a target.
    cal = USFederalHolidayCalendar()
    closed = set(cal.holidays(start=last, end=last + pd.Timedelta(days=15)))
    closed.update(GoodFriday.dates(last, last + pd.Timedelta(days=15)))
    candidate = last + pd.Timedelta(days=1)
    while candidate.weekday() >= 5 or candidate in closed:
        candidate += pd.Timedelta(days=1)
    if date != candidate:
        raise ValueError(f"Expected next common session approximately {candidate.date()} "
                         f"after last available common rate date {last.date()}; "
                         "wait for any intervening actual rates. Confirm the market calendar.")
    return date


def live_forecast(panel, policy, requested, iorb_scenario=None):
    date = next_target(panel, requested)
    extended = panel.reindex(panel.index.append(pd.DatetimeIndex([date], name="date")))
    if date in policy.index:
        extended.loc[date, "iorb"] = policy.loc[date, "iorb"]
    d = features(extended)
    row = d.iloc[[-1]]
    if row[ALL_X].isna().any(axis=None):
        raise ValueError("Latest lagged predictors incomplete: " +
                         ", ".join(c for c in ALL_X if row[c].isna().iloc[0]))
    p = forecast_row(common_sample(d.iloc[:-1]), row)
    anchor = iorb_scenario if iorb_scenario is not None else row.iorb.iloc[0]
    p.update(date=str(date.date()), last_common_rate_date=str(panel.index[-1].date()),
             note="Conditional one-step forecast after prior-session reference rates are published; "
                  "confirm actual market calendar and publication availability.")
    if pd.notna(anchor):
        p.update(iorb_pct=float(anchor), iorb_assumed=iorb_scenario is not None,
                 sofr_pred_pct=float(anchor + p["sofr_gap_pred"] / 100),
                 effr_pred_pct=float(anchor + p["effr_gap_pred"] / 100))
    else:
        p["iorb_note"] = "No target-date IORB available. Forecast gaps and spread only; use --iorb for a scenario."
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default=datetime.now(ZoneInfo("America/New_York")).date().isoformat())
    parser.add_argument("--test-days", type=int, default=63, help="Last N complete trading dates")
    parser.add_argument("--output", default="results", help="Generated artifacts directory")
    parser.add_argument("--strict-fred-api", action="store_true", help="Require FRED JSON API key")
    parser.add_argument("--forecast-date", help="Optional next common session date, YYYY-MM-DD")
    parser.add_argument("--iorb", type=float, help="Optional target-date IORB scenario, percent")
    args = parser.parse_args()
    start = pd.Timestamp(args.start).date().isoformat()
    end = pd.Timestamp(args.end).date().isoformat()
    if start >= end:
        parser.error("--start must precede --end")
    if args.iorb is not None and not args.forecast_date:
        parser.error("--iorb requires --forecast-date")
    print(f"Downloading official data: {start} to {end}", flush=True)
    panel, treasury, policy, metadata = fetch_data(start, end, args.strict_fred_api)
    d = features(panel)
    complete = common_sample(d)
    print(f"Common rate dates: {len(panel)}; complete modeling dates: {len(complete)}", flush=True)
    print(f"Running expanding-window one-step forecasts ({args.test_days} holdout dates)...", flush=True)
    f, metrics, components = walk_forward(d, args.test_days)
    report = {
        "data": metadata,
        "sample": {"common_rate_dates": len(panel), "complete_forecast_dates": len(complete),
                   "first_test_date": str(f.index[0].date()), "last_test_date": str(f.index[-1].date())},
        "same_day_associations": {
            "SOFR_minus_IORB": describe(d, "sofr_gap", SOFR_SAME),
            "EFFR_minus_IORB": describe(d, "effr_gap", EFFR_SAME)},
        "full_sample_lagged_models": {
            "SOFR_minus_IORB": describe(complete, "sofr_gap", SOFR_X),
            "EFFR_minus_IORB": describe(complete, "effr_gap", EFFR_X)},
        "out_of_sample_spread_metrics": metrics,
        "out_of_sample_component_metrics": components,
        "lowest_holdout_rmse": min(metrics, key=lambda k: metrics[k]["rmse_bps"]),
        "caveat": "Latest revised data, not point-in-time vintages. Release-lag assumptions, not verified historical "
                  "timestamps. Model estimates are associations, not causal effects."
    }
    if args.forecast_date:
        report["next_session_forecast"] = live_forecast(panel, policy, args.forecast_date, args.iorb)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out / "daily_data.csv", index_label="date")
    f.to_csv(out / "walk_forward_forecasts.csv", index_label="date")
    (out / "model_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_forecasts(f, out / "forecast_comparison.png")
    print(pd.DataFrame(metrics).T.round(4).to_string())
    print(f"Lowest holdout RMSE: {report['lowest_holdout_rmse']}")
    if args.forecast_date:
        print(json.dumps(report["next_session_forecast"], indent=2))
    print(f"Generated artifacts: {out.resolve()}")


if __name__ == "__main__":
    main()
