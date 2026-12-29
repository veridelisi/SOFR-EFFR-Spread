"""Read daily observations directly from official HTTP data services."""
from __future__ import annotations

import io
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

NYFED = "https://markets.newyorkfed.org/api"
TREASURY = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts"
FRED = "https://api.stlouisfed.org/fred/series/observations"
FRED_PUBLIC = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def get_bytes(url, params):
    """Retry transient failures; never expose query strings/API keys in errors."""
    for attempt in range(3):
        try:
            req = Request(url + "?" + urlencode(params))
            with urlopen(req, timeout=45) as res:
                return res.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"{url}: HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError) as exc:
            if attempt == 2:
                raise RuntimeError(f"{url}: {type(exc).__name__}") from None
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{url}: request failed")


def get_json(url, params):
    return json.loads(get_bytes(url, params))


def dated(frame, column):
    frame = frame.copy()
    frame[column] = pd.to_datetime(frame[column])
    return frame.set_index(column).rename_axis("date").sort_index()


def numeric(values):
    return pd.to_numeric(values, errors="coerce").astype(float)


def unique_index(frame, source):
    if frame.index.has_duplicates:
        raise ValueError(f"{source}: duplicate observation dates")
    return frame


def fetch_rate(rate, start, end, *, include_percentiles=False):
    """NY Fed reference rates; download bounded date chunks."""
    route = {"sofr": "secured/sofr", "effr": "unsecured/effr"}[rate]
    rows = []
    cursor, stop = pd.Timestamp(start), pd.Timestamp(end)
    while cursor <= stop:
        chunk_end = min(cursor + pd.Timedelta(days=179), stop)
        payload = get_json(f"{NYFED}/rates/{route}/search.json", {
            "startDate": cursor.date().isoformat(), "endDate": chunk_end.date().isoformat()
        })
        rows.extend(payload["refRates"])
        cursor = chunk_end + pd.Timedelta(days=1)
    if not rows:
        raise ValueError(f"No {rate.upper()} data returned")
    df = dated(pd.DataFrame(rows), "effectiveDate")
    out = pd.DataFrame({rate: numeric(df["percentRate"]),
                        f"{rate}_volume_bn": numeric(df["volumeInBillions"])})
    if include_percentiles:
        for percentile in (1, 25, 75, 99):
            key = f"percentPercentile{percentile}"
            out[f"p{percentile}"] = numeric(df[key]) if key in df else np.nan
    return unique_index(out, rate)


def treasury_rows(table, start, end, extra_filters, fields):
    rows, page = [], 1
    while True:
        payload = get_json(f"{TREASURY}/{table}", {
            "filter": f"record_date:gte:{start},record_date:lte:{end}" + extra_filters,
            "fields": ",".join(fields), "sort": "record_date",
            "page[size]": 1000, "page[number]": page
        })
        rows.extend(payload["data"])
        if page >= int(payload["meta"]["total-pages"]):
            break
        page += 1
    if not rows:
        raise ValueError(f"No Treasury {table} data returned")
    return pd.DataFrame(rows)


def parse_tga(rows):
    rows = rows[rows["account_type"] == "Treasury General Account (TGA) Closing Balance"]
    d = dated(rows, "record_date")
    # Since April 2022 the closing balance is reported in open_today_bal on this row.
    value = numeric(d["close_today_bal"]).combine_first(numeric(d["open_today_bal"]))
    return unique_index((value / 1000).to_frame("tga_bn"), "TGA")


def parse_bills(rows):
    rows = rows[(rows["security_market"] == "Marketable") &
                (rows["security_type"] == "Bills") &
                (rows["transaction_type"].isin(["Issues", "Redemptions"]))]
    d = rows.copy()
    d["amount"] = numeric(d["transaction_today_amt"])
    # Include regular and cash-management bill issues. Redemptions are reported
    # as positive magnitudes. Missing/invalid amounts are not treated as zero.
    totals = d.groupby(["record_date", "transaction_type"])["amount"].agg(
        lambda x: x.sum() if x.notna().all() else np.nan
    ).unstack("transaction_type").reindex(columns=["Issues", "Redemptions"])
    net = (totals["Issues"] - totals["Redemptions"]) / 1000
    return dated(net.rename("net_bills_bn").reset_index(), "record_date")


def fetch_treasury(start, end):
    cash = treasury_rows("operating_cash_balance", start, end,
                         ",account_type:eq:Treasury General Account (TGA) Closing Balance",
                         ["record_date", "account_type", "close_today_bal", "open_today_bal"])
    bills = treasury_rows("public_debt_transactions", start, end,
                         ",security_market:eq:Marketable,security_type:eq:Bills",
                         ["record_date", "transaction_type", "security_market",
                          "security_type", "security_type_desc", "transaction_today_amt"])
    return parse_tga(cash).join(parse_bills(bills), how="outer")


def fetch_fred(series, start, end, *, strict=False):
    """FRED JSON API if a key is configured, otherwise official CSV data endpoint."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        rows = get_json(FRED, {"series_id": series, "api_key": key,
                              "file_type": "json", "observation_start": start,
                              "observation_end": end})["observations"]
        d = dated(pd.DataFrame(rows), "date")
        value = numeric(d["value"])
    else:
        if strict:
            raise RuntimeError("Set FRED_API_KEY to use the authenticated FRED JSON API.")
        body = get_bytes(FRED_PUBLIC, {"id": series, "cosd": start, "coed": end})
        d = pd.read_csv(io.BytesIO(body))
        value = numeric(dated(d, d.columns[0])[series])
    if value.dropna().empty:
        raise ValueError(f"No valid observations for {series}")
    return unique_index(value.to_frame(series), series)[series]


def fetch_data(start, end, strict_fred=False):
    """Return the common SOFR/EFFR observation calendar, without imputation."""
    rates = fetch_rate("sofr", start, end).join(fetch_rate("effr", start, end), how="inner")
    if rates.empty:
        raise ValueError("No common rate observation dates")
    treasury = fetch_treasury(start, end)
    policy = fetch_fred("IORB", start, end, strict=strict_fred).rename("iorb").to_frame()
    panel = rates.join(treasury).join(policy)
    meta = {
        "start_requested": start, "end_requested": end,
        "fred_transport": "JSON API" if os.environ.get("FRED_API_KEY", "").strip() else "public CSV data endpoint",
        "latest_observation": {c: str(panel[c].last_valid_index().date())
                               if panel[c].last_valid_index() is not None else None for c in panel},
        "missing_by_column": {c: int(panel[c].isna().sum()) for c in panel}
    }
    return panel, treasury, policy, meta
