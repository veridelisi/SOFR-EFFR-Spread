"""Dynamic conditional quantile forecasts of the SOFR–IORB spread."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack

from forecast_iorb import forecast_features, REQUIRED, SPECS
from models import independent_columns, score

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
QCOLS = ("q10", "q25", "q50", "q75", "q90")


def design(frame, ids, cols, fallback=None):
    regime = frame.regime.to_numpy()
    if fallback is not None:
        regime = np.where(np.isin(regime, ids), regime, fallback)
    return np.column_stack([np.ones(len(frame)),
                            *[(regime == i).astype(float) for i in ids[1:]],
                            frame[cols].to_numpy(float)])


def quantile_fit(X, y, q):
    """Minimize asymmetric absolute loss using free coefficients and nonnegative residuals."""
    n, k = X.shape
    a = hstack([csr_matrix(X), eye(n), -eye(n)], format="csr")
    res = linprog(np.r_[np.zeros(k), np.full(n, q), np.full(n, 1-q)],
                  A_eq=a, b_eq=y, bounds=[(None, None)]*k+[(0,None)]*(2*n),
                  method="highs")
    if not res.success:
        raise ValueError(f"Quantile optimization failed: {res.message}")
    return res.x[:k]


def predict_quantiles(train, row):
    ids = sorted(train.regime.unique())
    cols = SPECS["dynamic"]
    X = design(train, ids, cols)
    R = design(row, ids, cols, fallback=train.regime.iloc[-1])
    keep = independent_columns(X)
    X, R = X[:, keep], R[:, keep]
    values = np.array([float((R @ quantile_fit(X, train.gap.to_numpy(), q))[0])
                       for q in QUANTILES])
    crossed = bool((np.diff(values) < -1e-8).any())
    # Monotone rearrangement of the predicted quantiles, applied to every
    # validation forecast and the target before computing metrics or display.
    return np.sort(values), crossed


def quantile_forecast(panel, target, validation_dates):
    """Fit on exactly the OLS validation dates and no target-day realized data."""
    d = forecast_features(panel)
    target = pd.Timestamp(target)
    row = d.loc[[target]]
    if row[REQUIRED + ["iorb"]].isna().any(axis=None):
        raise ValueError("Missing required forecast inputs.")
    train = d.loc[d.index < target].dropna(subset=REQUIRED + ["gap"])
    records = []
    for date in validation_dates:
        date = pd.Timestamp(date)
        if date >= target or date not in train.index:
            raise ValueError("Quantile validation dates do not match the OLS sample.")
        r = train.loc[[date]]
        prev = train.loc[train.index < date]
        values, crossed = predict_quantiles(prev, r)
        records.append({"date": date, "actual": float(r.gap.iloc[0]),
                        "crossed": crossed, **dict(zip(QCOLS, values))})
    v = pd.DataFrame(records).set_index("date")
    target_values, crossed = predict_quantiles(train, row)
    scores = score(v.actual, v.q50)
    coverage80 = float(((v.actual >= v.q10) & (v.actual <= v.q90)).mean())
    coverage50 = float(((v.actual >= v.q25) & (v.actual <= v.q75)).mean())
    calibration = []
    for q,col in zip(QUANTILES,QCOLS):
        e = v.actual-v[col]
        calibration.append({"Quantile": col.upper(),
                            "Pinball loss (bps)": float(np.maximum(q*e,(q-1)*e).mean()),
                            "Observed below / equal": float((e<=0).mean())})
    return {"target":dict(zip(QCOLS,target_values)), "validation":v,
            "scores":scores, "coverage80":coverage80, "coverage50":coverage50,
            "width80":float((v.q90-v.q10).mean()),
            "crossings":int(v.crossed.sum()), "target_crossed":crossed,
            "calibration":calibration}
