"""One-trading-session SOFR–IORB forecasts; latest target is held out."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from models import fit, predict, score
from sofr_iorb import feature_panel, policy_regimes, auction_rows, settlement_dummy, DUMMY
from data import fetch_fred

LAGGED = ["volume_100_l1", "coupon_10_l2", "tga_100_l2"]
SPECS = {
    "regime_only": [],
    "core": LAGGED,
    "settlement": ["volume_100_l1", "tga_100_l2", DUMMY],
    "full": LAGGED + [DUMMY],
    "dynamic": ["gap_l1"] + LAGGED + [DUMMY],
    "ar1": ["gap_l1"],
}
NAMES = {
    "regime_only": "IORB regime effects",
    "core": "Regimes + lagged volume, net coupon and TGA",
    "settlement": "Regimes + lagged volume, TGA and settlement dummy",
    "full": "Regimes + all four drivers (lagged where needed)",
    "dynamic": "Dynamic regimes + all four drivers + lagged spread",
    "ar1": "Regimes + lagged spread",
    "naive": "Persistence (previous spread)",
}
REQUIRED = ["regime", "gap_l1", DUMMY] + LAGGED

def next_session(last):
    """Weekday/federal-holiday candidate; not a definitive SOFR holiday calendar."""
    return pd.Timestamp(last) + pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar())

def append_unpublished(panel, target):
    """Append only ex-ante policy rate and scheduled settlement status."""
    target = pd.Timestamp(target)
    last = panel.index[-1]
    if target != next_session(last):
        raise ValueError("Target must be the next candidate trading session.")
    policy = fetch_fred("IORB", last.date().isoformat(), target.date().isoformat())
    spells = policy_regimes(policy)
    if policy.index[-1] != target or policy.index[0] != last:
        raise ValueError("Target IORB is not yet published; forecast unavailable.")
    if not np.isclose(policy.iloc[0], panel.iorb.iloc[-1]):
        raise ValueError("Latest IORB disagrees with the official policy series.")
    s = target.date().isoformat()
    dummy = settlement_dummy(auction_rows(s, s), pd.DatetimeIndex([target])).iloc[0]
    row = pd.DataFrame(index=pd.DatetimeIndex([target], name=panel.index.name), columns=panel.columns, dtype=float)
    row.loc[target, ["iorb", "regime", DUMMY]] = [policy.iloc[-1], panel.regime.iloc[-1] + spells.iloc[-1] - 1, dummy]
    return pd.concat([panel, row])

def forecast_features(panel):
    d = feature_panel(panel)
    d["gap_l1"] = d.gap.shift(1)
    d["volume_100_l1"] = d.volume_100.shift(1)
    d["coupon_10_l2"] = d.coupon_10.shift(2)
    d["tga_100_l2"] = d.tga_100.shift(2)
    return d

def predict_candidates(train, row):
    # Regime indicators fitted only on regimes already observed in training.
    # If a regime is brand new, temporarily carry the last known regime effect.
    ids = sorted(train.regime.unique())
    effective = row.regime.iloc[0] if row.regime.iloc[0] in ids else train.regime.iloc[-1]
    train, row = train.copy(), row.copy()
    fe = []
    for regime in ids[1:]:
        col = f"regime_{int(regime)}"
        train[col] = (train.regime == regime).astype(float)
        row[col] = float(effective == regime)
        fe.append(col)
    out = {name: float(predict(row, fe + cols, fit(train, "gap", fe + cols))[0])
           for name, cols in SPECS.items()}
    out["naive"] = float(row.gap_l1.iloc[0])
    return out

def forecast_latest(panel, target=None, validation_days=60, min_train=60):
    """Select by walk-forward RMSE before target; fit winner before target only."""
    d = forecast_features(panel)
    target = pd.Timestamp(target) if target is not None else d.index[-1]
    if target not in d.index:
        raise ValueError("Target is not in the SOFR calendar / appended candidate session.")
    row = d.loc[[target]]
    if row[REQUIRED + ["iorb"]].isna().any(axis=None):
        raise ValueError("A lagged driver or scheduled policy/settlement input is missing for this target.")
    train = d.loc[d.index < target].dropna(subset=REQUIRED + ["gap"])
    n = min(validation_days, len(train) - min_train)
    if n < 20:
        raise ValueError("Need at least 60 training and 20 validation observations before the target.")
    rows = []
    for i in range(len(train) - n, len(train)):
        r = train.iloc[[i]]
        rows.append({"date": r.index[0], "actual": float(r.gap.iloc[0]),
                     **predict_candidates(train.iloc[:i], r)})
    validation = pd.DataFrame(rows).set_index("date")
    scores = {name: score(validation.actual, validation[name]) for name in NAMES}
    best = min(scores, key=lambda name: (scores[name]["rmse_bps"], scores[name]["mae_bps"]))
    estimates = predict_candidates(train, row)
    actual = row.gap.iloc[0]
    return {
        "date": target, "best": best, "forecast_bps": estimates[best],
        "forecast_sofr": float(row.iorb.iloc[0]) + estimates[best] / 100,
        "iorb": float(row.iorb.iloc[0]), "actual_bps": None if pd.isna(actual) else float(actual),
        "actual_sofr": None if pd.isna(actual) else float(row.sofr.iloc[0]),
        "training_end": train.index[-1], "n_train": len(train),
        "new_regime": bool(row.regime.iloc[0] not in train.regime.unique()),
        "scores": scores, "validation": validation, "estimates": estimates,
    }
