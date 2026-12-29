"""Current SOFR-IORB research model: official data and consecutive IORB regime fixed effects."""
from __future__ import annotations
import argparse
import json
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from data import fetch_rate, fetch_fred, treasury_rows, parse_tga, parse_bills, get_json, numeric
from models import describe, fit, predict

AUCTIONS = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/treasury_securities_auctions_v2"
CORE = ["volume_100", "coupon_10", "tga_100"]
DUMMY = "coupon_settle"
SPECS = {"regime_only": [], "core": CORE, "settlement_only": ["volume_100", "tga_100", DUMMY],
         "full": CORE + [DUMMY]}

def coupon_components(rows):
    """DTS marketable notes + bonds: issues less redemptions, USD bn.
    Separate inflation-protection increments and Federal Financing Bank are excluded.
    """
    d = rows.loc[(rows.security_market == "Marketable") & rows.security_type.isin(["Notes", "Bonds"])
                 & rows.transaction_type.isin(["Issues", "Redemptions"])].copy()
    d["amount"] = numeric(d.transaction_today_amt)
    c = d.groupby(["record_date", "security_type", "transaction_type"])["amount"].agg(
        lambda x: x.sum() if x.notna().all() else np.nan).unstack(["security_type", "transaction_type"])
    keys = pd.MultiIndex.from_product([["Notes", "Bonds"], ["Issues", "Redemptions"]])
    c = c.reindex(columns=keys)
    gross = (c["Notes"]["Issues"] + c["Bonds"]["Issues"]) / 1000
    net = gross - (c["Notes"]["Redemptions"] + c["Bonds"]["Redemptions"]) / 1000
    result = pd.DataFrame({"net_coupon_bn": net, "gross_coupon_bn": gross})
    result.index = pd.to_datetime(result.index)
    return result.sort_index()

def parse_coupon(rows):
    return coupon_components(rows)["net_coupon_bn"]

def auction_rows(start, end):
    """Fetch all issue-date records; do not infer zero from a failed/partial response."""
    rows, page = [], 1
    while True:
        j = get_json(AUCTIONS, {"filter": f"issue_date:gte:{start},issue_date:lte:{end}",
                                "fields": "cusip,security_type,issue_date",
                                "sort": "issue_date,cusip", "page[size]": 1000, "page[number]": page})
        rows.extend(j["data"])
        if page >= int(j["meta"]["total-pages"]):
            break
        page += 1
    if len(rows) != int(j["meta"]["total-count"]):
        raise ValueError("Incomplete Treasury auction response")
    return pd.DataFrame(rows, columns=["cusip", "security_type", "issue_date"])

def settlement_dummy(rows, index):
    """1 on note/bond issue dates (including relevant reopenings); 0 otherwise."""
    if rows.duplicated(["cusip", "issue_date"]).any():
        raise ValueError("Duplicate auction CUSIP/issue-date records")
    if rows[["issue_date", "security_type"]].isna().any().any():
        raise ValueError("Incomplete auction date/security type")
    dates = pd.to_datetime(rows.loc[rows.security_type.isin(["Note", "Bond"]), "issue_date"])
    return pd.Series(index.isin(dates).astype(int), index=index, name=DUMMY)

def policy_regimes(policy):
    """Consecutive spells, not the numeric value of IORB. Repeated rate levels
    after an intervening change are separate regimes. The daily policy calendar
    is used before joining to the SOFR trading dates.
    """
    q = policy.sort_index()
    if q.index.has_duplicates or q.isna().any():
        raise ValueError("Missing/duplicate IORB observations")
    if q.empty or not q.index.equals(pd.date_range(q.index[0], q.index[-1], freq="D")):
        raise ValueError("IORB calendar is incomplete")
    return q.ne(q.shift()).cumsum().rename("regime")

def fetch_panel(start, end, strict_fred=False):
    rates = fetch_rate("sofr", start, end, include_percentiles=True)
    last = rates.index[-1].date().isoformat()
    policy = fetch_fred("IORB", start, last, strict=strict_fred)
    regimes = policy_regimes(policy)
    dts = treasury_rows("public_debt_transactions", start, last, ",security_market:eq:Marketable",
                        ["record_date", "security_market", "security_type", "transaction_type", "transaction_today_amt"])
    cash = treasury_rows("operating_cash_balance", start, last,
                         ",account_type:eq:Treasury General Account (TGA) Closing Balance",
                         ["record_date", "account_type", "close_today_bal", "open_today_bal"])
    p = rates.join(policy.rename("iorb")).join(regimes).join(coupon_components(dts)).join(parse_tga(cash)).join(parse_bills(dts))
    p[DUMMY] = settlement_dummy(auction_rows(start, last), p.index)
    return p

def feature_panel(panel):
    p = panel.sort_index().copy()
    p["gap"] = ((p.sofr - p.iorb) * 100).round(8)
    p["volume_100"] = p.sofr_volume_bn / 100
    p["coupon_10"] = p.net_coupon_bn / 10
    p["tga_100"] = p.tga_bn / 100
    return p

def estimate(panel):
    d = feature_panel(panel)
    complete = d.dropna(subset=["gap", "regime"] + CORE + [DUMMY]).copy()
    if complete.empty:
        raise ValueError("No complete daily observations")
    regimes = pd.get_dummies(complete.regime.astype(int), prefix="regime", drop_first=True, dtype=float)
    complete = complete.join(regimes)
    fe = list(regimes.columns)
    sst = float(((complete.gap - complete.groupby("regime").gap.transform("mean")) ** 2).sum())
    reports, fitted = {}, pd.DataFrame(index=complete.index)
    fitted["actual"] = complete.gap
    for name, cols in SPECS.items():
        x = fe + cols
        r = describe(complete, "gap", x)
        r["adjusted_r2"] = 1 - (1 - r["r2"]) * (len(complete) - 1) / (len(complete) - r["rank"]) if r["r2"] is not None else None
        r["within_r2"] = 1 - r["rmse_bps"] ** 2 * len(complete) / sst if sst > 0 else None
        reports[name] = r
        fitted[name] = predict(complete, x, fit(complete, "gap", x))
    return reports, fitted, complete

def regime_summary(panel):
    p = feature_panel(panel)
    rows = []
    for k, g in p.dropna(subset=["regime"]).groupby("regime", sort=True):
        rows.append({"regime": int(k), "start": g.index[0].date().isoformat(),
                     "end": g.index[-1].date().isoformat(), "iorb_pct": float(g.iorb.iloc[0]),
                     "days": len(g), "coupon_days": int(g[DUMMY].sum()),
                     "mean_gap_bps": float(g.gap.mean())})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--strict-fred-api", action="store_true")
    ap.add_argument("--output", default="results-sofr-iorb")
    args = ap.parse_args()
    if pd.Timestamp(args.start) >= pd.Timestamp(args.end):
        ap.error("start must precede end")
    p = fetch_panel(args.start, args.end, args.strict_fred_api)
    reports, fitted, complete = estimate(p)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    feature_panel(p).to_csv(out / "daily_data.csv", index_label="date")
    fitted.to_csv(out / "fitted_values.csv", index_label="date")
    regime_summary(p).to_csv(out / "regimes.csv", index=False)
    result = {"target": "SOFR minus IORB, basis points", "rate_dates": len(p),
              "complete_dates": len(complete), "missing": p.isna().sum().to_dict(),
              "regimes": regime_summary(p).to_dict("records"), "models": reports,
              "note": "Same-day in-sample associations, not forecasts or causal estimates."}
    (out / "model_results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(pd.DataFrame(reports).T[["n", "r2", "adjusted_r2", "within_r2", "rmse_bps"]].to_string())
    print("In-sample only. Results:", out.resolve())

if __name__ == "__main__":
    main()
