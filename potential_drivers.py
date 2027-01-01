"""Exploratory drivers: official data only; never included in the active forecasts."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from data import get_json, fetch_fred, dated, numeric, unique_index, NYFED
from sofr_iorb import AUCTIONS

NYFED_RATES = "https://www.newyorkfed.org/markets/reference-rates/sofr"
DTS = "https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/"
AUCTION_SOURCE = "https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/"
OFR_SOURCE = "https://www.financialresearch.gov/short-term-funding-monitor/market-digests/volume/chart-26/"
PD_SOURCE = "https://www.newyorkfed.org/markets/counterparties/primary-dealers-statistics"
FRED = "https://fred.stlouisfed.org/series/"
# label: (column, group, units, frequency, description, source, bars)
DRIVERS = {
    "Repo rate dispersion (P99 − P1)": ("dispersion", "panel", "Basis points", "Daily", "Distance between the 99th and 1st dollar-volume-weighted SOFR percentiles. Wider dispersion describes pricing heterogeneity, not necessarily funding stress.", NYFED_RATES, False),
    "Upper-tail premium (P99 − SOFR)": ("upper_tail", "panel", "Basis points", "Daily", "Distance from the volume-weighted median to the 99th percentile. Contains SOFR mechanically.", NYFED_RATES, False),
    "Lower-tail discount (SOFR − P1)": ("lower_tail", "panel", "Basis points", "Daily", "Distance from the 1st percentile to the volume-weighted median. Contains SOFR mechanically.", NYFED_RATES, False),
    "Interquartile range (P75 − P25)": ("iqr", "panel", "Basis points", "Daily", "Rate range covering the central half of dollar-weighted transaction volume.", NYFED_RATES, False),
    "Net T-bill issuance": ("net_bills_bn", "panel", "USD billions", "Daily", "Marketable bills and cash-management bills: issues less redemptions.", DTS, True),
    "Gross coupon issuance (settlement)": ("gross_coupon_bn", "panel", "USD billions", "Daily", "Gross marketable Treasury notes and bonds issued, as recorded in the Daily Treasury Statement, before redemptions.", DTS, True),
    "Primary dealer auction awards (auction date)": ("dealer_awards", "auction_date", "USD billions", "Daily", "Competitive primary dealer par amount awarded in Treasury auctions, grouped by auction close date. Awards are not inventory or financing needs.", AUCTION_SOURCE, True),
    "Primary dealer auction awards (settlement date)": ("dealer_awards", "issue_date", "USD billions", "Daily", "Same competitive dealer awards grouped by issue/settlement date instead of auction date.", AUCTION_SOURCE, True),
    "Total repo transaction volume": ("repo_total", "ofr", "USD billions", "Daily", "OFR chart 26: sum of tri-party, DVP and GCF transaction volumes on common dates; not the outstanding stock.", OFR_SOURCE, False),
    "Tri-party repo volume": ("tri", "ofr", "USD billions", "Daily", "OFR tri-party transaction volume.", OFR_SOURCE, False),
    "DVP repo volume": ("dvp", "ofr", "USD billions", "Daily", "OFR delivery-versus-payment transaction volume (not outstanding principal).", OFR_SOURCE, False),
    "GCF repo volume": ("gcf", "ofr", "USD billions", "Daily", "OFR general collateral finance transaction volume.", OFR_SOURCE, False),
    "Fed overnight repo operations": ("fed_repo", "fed_repo", "USD billions", "Daily", "Sum of accepted overnight repo against Treasury, agency and MBS collateral; includes any small-value operations. Missing components are not treated as zero.", "https://www.newyorkfed.org/markets/desk-operations/repo", True),
    "ON RRP volume": ("RRPONTSYD", "rrp", "USD billions", "Daily", "Accepted overnight reverse repos against Treasury collateral; a liquidity absorption operation, not an active model predictor.", FRED+"RRPONTSYD", False),
    "Reserve balances": ("reserves", "reserves", "USD billions", "Weekly", "Wednesday level of reserve balances with Federal Reserve Banks, released subsequently; no daily interpolation.", FRED+"WRBWFRBL", False),
    "Primary dealer net repo financing": ("dealer_net_repo", "dealer_financing", "USD billions", "Weekly", "Gross repo (securities out) minus gross reverse repo (securities in), aggregated across twelve NY Fed Treasury financing series excluding TIPS. Outstanding weekly positions, not transaction volume or total dealer funding needs. Released with a reporting lag.", PD_SOURCE, False),
    "Primary dealer repo / reverse repo ratio": ("dealer_repo_ratio", "dealer_financing", "Ratio (×)", "Weekly", "Gross repo divided by gross reverse repo across the same twelve Treasury financing series excluding TIPS. A ratio above one indicates net cash borrowing within the covered categories. Not a daily flow or a causal measure of funding stress; published with a lag.", PD_SOURCE, False),
    "Primary dealer net Treasury positions": ("dealer_positions", "dealer_positions", "USD billions", "Weekly", "NY Fed outright net U.S. Treasury positions excluding TIPS, including when-issued positions. Current reporting structure from July 2024. Released with a lag; not gross holdings.", PD_SOURCE, False),
}
OFR_MNEMONICS = {"tri":"REPO-TRIV1_TV_TOT-P", "dvp":"REPO-DVP_TV_TOT-P", "gcf":"REPO-GCF_TV_TOT-P"}

def panel_drivers(panel):
    p = panel.copy()
    for c in ("p1", "p25", "p75", "p99"):
        if c not in p: p[c] = np.nan
    p["dispersion"] = ((p.p99-p.p1)*100).round(8)
    p["upper_tail"] = ((p.p99-p.sofr)*100).round(8)
    p["lower_tail"] = ((p.sofr-p.p1)*100).round(8)
    p["iqr"] = ((p.p75-p.p25)*100).round(8)
    return p

def parse_ofr(raw):
    series = []
    for label, key in OFR_MNEMONICS.items():
        rows = raw[key]["timeseries"]["aggregation"]
        f = unique_index(dated(pd.DataFrame(rows, columns=["date",label]),"date"),key)
        series.append((numeric(f[label])/1e9).rename(label))
    p = pd.concat(series, axis=1).sort_index()
    p["repo_total"] = p[list(OFR_MNEMONICS)].sum(axis=1, min_count=3)
    return p

def fetch_awards(start, end, date_field):
    # Only genuine business dates with no auction get zero (calendar is supplied later).
    fields = f"cusip,security_type,{date_field},prim_deal_comp_par_awarded"
    page, rows = 1, []
    while True:
        j = get_json(AUCTIONS, {"filter":f"{date_field}:gte:{start},{date_field}:lte:{end}",
                     "fields":fields, "sort":f"{date_field},cusip", "page[size]":1000,"page[number]":page})
        rows.extend(j["data"])
        if page >= int(j["meta"]["total-pages"]): break
        page += 1
    if len(rows) != int(j["meta"]["total-count"]): raise ValueError("Incomplete auction response")
    f = pd.DataFrame(rows,columns=fields.split(","))
    if f.duplicated(["cusip",date_field]).any(): raise ValueError("Duplicate auction records")
    f = f[f.security_type.isin(["Bill","Note","Bond"])]
    f[date_field] = pd.to_datetime(f[date_field])
    f["amount"] = numeric(f.prim_deal_comp_par_awarded)/1e9
    s = f.groupby(date_field).amount.agg(lambda x:x.sum() if x.notna().all() else np.nan)
    return s.rename("dealer_awards").rename_axis("date").to_frame()

# Same twelve Treasury (excluding TIPS) financing series used by VeriDelisi's Repo dashboard.
PD_FINANCING_SUFFIXES = ("UBGUTSET", "UBSUTSET", "CBGUTSET", "CBSUTSET", "GCFUTSET", "TRIGUTSET")
PD_FINANCING_IDS = tuple(f"{prefix}-{suffix}" for prefix in ("PDSORA", "PDSIRRA")
                         for suffix in PD_FINANCING_SUFFIXES)

def aggregate_dealer_financing(raw):
    """Weekly outstanding USD millions -> USD billions; require all components."""
    raw = raw.reindex(columns=PD_FINANCING_IDS).sort_index()
    repo = raw[list(PD_FINANCING_IDS[:6])].sum(axis=1, min_count=6) / 1000
    reverse = raw[list(PD_FINANCING_IDS[6:])].sum(axis=1, min_count=6) / 1000
    return pd.DataFrame({"dealer_net_repo": repo - reverse,
                         "dealer_repo_ratio": repo / reverse.where(reverse > 0)})

def fetch_dealer_financing(start, end):
    def fetch_one(key):
        j = get_json(NYFED + f"/pd/get/SBN2024/timeseries/{key}.json", {})
        rows = pd.DataFrame(j["pd"]["timeseries"])
        if rows.empty or not rows["keyid"].eq(key).all():
            raise ValueError(f"Unexpected or empty NY Fed series: {key}")
        f = unique_index(dated(rows, "asofdate"), key)
        return numeric(f["value"]).rename(key)
    with ThreadPoolExecutor(max_workers=6) as ex:
        components = list(ex.map(fetch_one, PD_FINANCING_IDS))
    return aggregate_dealer_financing(pd.concat(components, axis=1)).loc[start:end]

def load_external(group, start, end):
    if group == "dealer_financing":
        return fetch_dealer_financing(start,end)
    if group == "ofr":
        return parse_ofr(get_json("https://data.financialresearch.gov/v1/series/multifull",
                   {"mnemonics":",".join(OFR_MNEMONICS.values()),"start_date":start,"end_date":end}))
    if group in ("auction_date","issue_date"):
        return fetch_awards(start,end,"comp_auction_close_date" if group=="auction_date" else "issue_date")
    if group == "dealer_positions":
        j = get_json(NYFED+"/pd/get/SBN2024/timeseries/PDPOSGST-TOT.json",{})
        f = dated(pd.DataFrame(j["pd"]["timeseries"]), "asofdate")
        return unique_index((numeric(f.value)/1000).rename("dealer_positions").to_frame(),"dealer positions").loc[start:end]
    if group == "fed_repo":
        keys = ("RPONTSYD","RPONAGYD","RPONMBSD")
        with ThreadPoolExecutor(max_workers=3) as ex:
            values = list(ex.map(lambda key: fetch_fred(key,start,end),keys))
        return pd.concat(values,axis=1).sum(axis=1,min_count=3).rename("fed_repo").to_frame()
    if group == "rrp":
        return fetch_fred("RRPONTSYD",start,end).to_frame()
    if group == "reserves":
        return (fetch_fred("WRBWFRBL",start,end)/1000).rename("reserves").to_frame()
    raise ValueError("Unknown potential driver group")

def align_driver(frame, column, group, index):
    s = frame[column].sort_index()
    if group in ("auction_date","issue_date"):
        # reindex fill_value fills absent dates but preserves unknown amounts on event dates.
        return s.reindex(index, fill_value=0)
    return s.reindex(index) if group not in ("reserves","dealer_positions","dealer_financing") else s.dropna()

def correlations(values, gap, weekly=False):
    """Daily lag uses the SOFR session calendar; weekly is matched date only."""
    aligned = values.reindex(gap.index)
    def corr(s):
        a = pd.concat([s.rename("x"),gap.rename("y")],axis=1).dropna()
        return (float(a.x.corr(a.y)) if len(a)>2 and a.x.nunique()>1 and a.y.nunique()>1 else np.nan, len(a))
    return corr(aligned), None if weekly else corr(aligned.shift(1))
