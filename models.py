"""Market-specific regressions and no-look-ahead expanding-window forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

# Monetary quantities are scaled for interpretable coefficients; rates/gaps are bp.
SOFR_SAME = ["sofr_vol_100", "tga_100", "bills_10", "rrp_100", "month_end", "quarter_end"]
EFFR_SAME = ["effr_vol_10", "rrp_100", "rrp_iorb_gap", "month_end", "quarter_end"]
SOFR_X = ["sofr_gap_l1", "sofr_vol_100_l1", "tga_100_l2", "bills_10_l2",
          "rrp_100_l1", "month_end", "quarter_end"]
EFFR_X = ["effr_gap_l1", "effr_vol_10_l1", "rrp_100_l1", "rrp_iorb_gap_l1",
          "month_end", "quarter_end"]
AR_X = ["spread_l1", "spread_l2", "spread_l3"]
DIRECT_X = AR_X + ["sofr_vol_100_l1", "tga_100_l2", "bills_10_l2", "rrp_100_l1",
                   "month_end", "quarter_end"]
THRESHOLD_X = [f"{name}_l{lag}" for name, first in
               [("sofr_vol_100", 1), ("tga_100", 2), ("bills_10", 2)]
               for lag in range(first, 6)]
ALL_X = sorted(set(SOFR_X + EFFR_X + DIRECT_X + THRESHOLD_X))


def features(panel):
    d = panel.copy().sort_index()
    d["sofr_gap"] = ((d.sofr - d.iorb) * 100).round(8)
    d["effr_gap"] = ((d.effr - d.iorb) * 100).round(8)
    # Direct spread is independent of IORB availability.
    d["spread"] = ((d.sofr - d.effr) * 100).round(8)
    d["rrp_iorb_gap"] = ((d.on_rrp_rate - d.iorb) * 100).round(8)
    d["sofr_vol_100"] = d.sofr_volume_bn / 100
    d["effr_vol_10"] = d.effr_volume_bn / 10
    d["tga_100"] = d.tga_bn / 100
    d["bills_10"] = d.net_bills_bn / 10
    d["rrp_100"] = d.on_rrp_bn / 100
    # Known ex ante, not based on the final observation in the dataset.
    # Last three calendar days are a transparent proximity indicator.
    d["month_end"] = (d.index.days_in_month - d.index.day <= 2).astype(float)
    d["quarter_end"] = d.month_end * (d.index.month % 3 == 0)
    for col in ["sofr_gap", "effr_gap", "spread", "sofr_vol_100", "effr_vol_10",
                "tga_100", "bills_10", "rrp_100", "rrp_iorb_gap"]:
        for lag in range(1, 6):
            d[f"{col}_l{lag}"] = d[col].shift(lag)
    return d


def design(frame, cols):
    return np.column_stack((np.ones(len(frame)), frame[cols].to_numpy(float)))


def independent_columns(X):
    """Keep intercept and only independently identifiable predictors, in order."""
    keep = [0]
    for j in range(1, X.shape[1]):
        candidate = keep + [j]
        if np.linalg.matrix_rank(X[:, candidate]) == len(candidate):
            keep.append(j)
    return keep


def fit(frame, target, cols):
    X = design(frame, cols)
    keep = independent_columns(X)
    beta = np.zeros(X.shape[1])
    beta[keep] = np.linalg.lstsq(X[:, keep], frame[target].to_numpy(float), rcond=None)[0]
    return beta


def predict(frame, cols, beta):
    return design(frame, cols) @ beta


def score(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    residual = y - pred
    ss = float(residual @ residual)
    total = float(np.sum((y - y.mean()) ** 2))
    return {"n": len(y), "rmse_bps": float(np.sqrt(ss / len(y))),
            "mae_bps": float(np.mean(np.abs(residual))),
            "r2": 1 - ss / total if total > 0 else None,
            "bias_bps": float(np.mean(pred - y))}


def describe(frame, target, cols, hac_lags=5):
    """OLS association estimates with Newey-West HAC asymptotic p-values."""
    d = frame.dropna(subset=[target] + cols)
    full_X, y = design(d, cols), d[target].to_numpy(float)
    names = ["intercept"] + cols
    keep = independent_columns(full_X)
    X = full_X[:, keep]
    if len(d) <= X.shape[1] + hac_lags:
        raise ValueError("Too few observations for regression")
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    xe = X * e[:, None]
    meat = xe.T @ xe
    for lag in range(1, hac_lags + 1):
        c = xe[lag:].T @ xe[:-lag]
        meat += (1 - lag / (hac_lags + 1)) * (c + c.T)
    bread = np.linalg.pinv(X.T @ X)
    cov = bread @ meat @ bread * len(y) / (len(y) - np.linalg.matrix_rank(X))
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    rank = int(np.linalg.matrix_rank(X))
    p = [float(2 * norm.sf(abs(v / s))) if s > 0 and rank == X.shape[1] else None
         for v, s in zip(b, se)]
    return {"start": str(d.index[0].date()), "end": str(d.index[-1].date()),
            "rank": rank, "parameters": X.shape[1], "hac_lags": hac_lags,
            "dropped_nonidentified_terms": [name for i, name in enumerate(names) if i not in keep],
            **score(y, X @ b),
            "coefficients": [{"term": name, "coefficient": float(v), "hac_se": float(s), "p_value": pv}
                             for name, v, s, pv in zip([names[i] for i in keep], b, se, p)]}


def fit_threshold(train):
    """Direct two-regime AR(3); search only on training observations."""
    X, y = design(train, AR_X), train.spread.to_numpy(float)
    best = None
    floor = max(10, int(np.ceil(.15 * len(train))))
    for col in THRESHOLD_X:
        s = train[col].to_numpy(float)
        for cutoff in np.unique(np.quantile(s, np.linspace(.15, .85, 29))):
            lo = s <= cutoff
            if lo.sum() < floor or (~lo).sum() < floor:
                continue
            a = np.linalg.lstsq(X[lo], y[lo], rcond=None)[0]
            b = np.linalg.lstsq(X[~lo], y[~lo], rcond=None)[0]
            e = y - np.where(lo, X @ a, X @ b)
            ss = float(e @ e)
            if best is None or ss < best[0]:
                best = (ss, col, float(cutoff), a, b)
    if best is None:
        raise ValueError("Cannot identify two adequately populated regimes")
    return best


def forecast_row(train, row):
    s = float(predict(row, SOFR_X, fit(train, "sofr_gap", SOFR_X))[0])
    e = float(predict(row, EFFR_X, fit(train, "effr_gap", EFFR_X))[0])
    _, col, cutoff, a, b = fit_threshold(train)
    thresh = a if float(row[col].iloc[0]) <= cutoff else b
    return {
        "sofr_gap_pred": s, "effr_gap_pred": e, "separate_arx": s - e,
        "direct_arx": float(predict(row, DIRECT_X, fit(train, "spread", DIRECT_X))[0]),
        "direct_ar3": float(predict(row, AR_X, fit(train, "spread", AR_X))[0]),
        "direct_threshold_ar3": float(predict(row, AR_X, thresh)[0]),
        "naive": float(row.spread_l1.iloc[0]),
        "threshold_variable": col, "threshold_value_scaled": cutoff,
    }


def common_sample(d):
    # Drop after creating lags, so missing observations never collapse trading-time lags.
    return d.dropna(subset=["sofr_gap", "effr_gap", "spread"] + ALL_X)


def walk_forward(d, test_days=63, min_train=120):
    d = common_sample(d)
    if test_days < 1 or len(d) < min_train + test_days:
        raise ValueError(f"Need {min_train + test_days} complete dates; found {len(d)}")
    rows = []
    for i in range(len(d) - test_days, len(d)):
        row = d.iloc[[i]]
        p = forecast_row(d.iloc[:i], row)
        p.update(date=row.index[0], actual=float(row.spread.iloc[0]),
                 sofr_gap_actual=float(row.sofr_gap.iloc[0]), effr_gap_actual=float(row.effr_gap.iloc[0]),
                 train_n=i)
        rows.append(p)
    forecasts = pd.DataFrame(rows).set_index("date")
    spread_models = ["separate_arx", "direct_arx", "direct_ar3", "direct_threshold_ar3", "naive"]
    metrics = {name: score(forecasts.actual, forecasts[name]) for name in spread_models}
    component_metrics = {name: score(forecasts[f"{name}_gap_actual"], forecasts[f"{name}_gap_pred"])
                         for name in ["sofr", "effr"]}
    return forecasts, metrics, component_metrics
