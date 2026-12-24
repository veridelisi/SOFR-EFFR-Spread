"""Presentation helpers for the Streamlit funding-market research dashboard."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar

from models import EFFR_SAME, EFFR_X, SOFR_SAME, SOFR_X, common_sample, describe, walk_forward
from run import live_forecast

NAVY = "#173B54"
BLUE = "#176B87"
ORANGE = "#C06A39"
TEAL = "#258776"
GREY = "#718293"
RED = "#B34F5A"
MODEL_NAMES = {
    "separate_arx": "Separate SOFR & EFFR ARX",
    "direct_arx": "Direct spread ARX",
    "direct_ar3": "Direct spread AR(3)",
    "direct_threshold_ar3": "Direct threshold AR(3)",
    "naive": "Previous-day spread",
}
VARIABLES = {
    "SOFR volume": ("sofr_volume_bn", "USD billions"),
    "EFFR volume": ("effr_volume_bn", "USD billions"),
    "TGA closing balance": ("tga_bn", "USD billions"),
    "Net T-bill issuance": ("net_bills_bn", "USD billions"),
    "ON RRP amount": ("on_rrp_bn", "USD billions"),
    "ON RRP award rate − IORB": ("rrp_iorb_gap", "Basis points"),
}
TERMS = {
    "intercept": "Intercept",
    "sofr_gap_l1": "SOFR − IORB (t−1)",
    "effr_gap_l1": "EFFR − IORB (t−1)",
    "sofr_vol_100": "SOFR volume / $100bn",
    "effr_vol_10": "EFFR volume / $10bn",
    "sofr_vol_100_l1": "SOFR volume / $100bn (t−1)",
    "effr_vol_10_l1": "EFFR volume / $10bn (t−1)",
    "tga_100": "TGA / $100bn",
    "tga_100_l2": "TGA / $100bn (t−2)",
    "bills_10": "Net bills / $10bn",
    "bills_10_l2": "Net bills / $10bn (t−2)",
    "rrp_100": "ON RRP / $100bn",
    "rrp_100_l1": "ON RRP / $100bn (t−1)",
    "rrp_iorb_gap": "ON RRP rate − IORB",
    "rrp_iorb_gap_l1": "ON RRP rate − IORB (t−1)",
    "month_end": "Month-end proximity",
    "quarter_end": "Quarter-end proximity",
}


def fmt(value, digits=2, suffix=""):
    return "—" if value is None or pd.isna(value) else f"{value:,.{digits}f}{suffix}"


def fmt_billions(value):
    if value is None or pd.isna(value):
        return "—"
    return fmt(value * 1000, 1, "M USD") if 0 < abs(value) < .1 else fmt(value, 2, "B USD")


def format_r2(value):
    return "—" if value is None or pd.isna(value) else f"{100 * value:.2f}%"


def date_label(value):
    return pd.Timestamp(value).strftime("%b %d, %Y")


def time_chart(frame, series, ylabel, height=315, rangeslider=False, zero=False):
    """series entries: (column, label, color, line style)."""
    fig = go.Figure()
    for column, label, color, dash in series:
        fig.add_trace(go.Scatter(
            x=frame.index, y=frame[column], name=label, mode="lines",
            connectgaps=False, line=dict(color=color, width=2.1, dash=dash),
            hovertemplate="%{y:,.2f}<extra>%{fullData.name}</extra>",
        ))
    fig.update_layout(
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", color=NAVY, size=12),
        margin=dict(l=10, r=14, t=44, b=18),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0,
                    font=dict(size=12)),
        xaxis=dict(showgrid=False, showline=True, linecolor="#DCE4E8",
                   rangeslider=dict(visible=rangeslider, thickness=.06),
                   tickformat="%b %d\n%Y", automargin=True),
        yaxis=dict(title=ylabel, gridcolor="#E8EDF0", zeroline=zero,
                   zerolinecolor="#A6B4BE", zerolinewidth=1, automargin=True),
    )
    return fig


def draw(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def overview(d):
    last = d.iloc[-1]
    old = d.iloc[-2] if len(d) > 1 else None
    delta = fmt(last.spread - old.spread, 1, " bp") if old is not None and pd.notna(old.spread) else None
    cols = st.columns(4)
    cols[0].metric("SOFR", fmt(last.sofr, 2, "%"), border=True)
    cols[1].metric("EFFR", fmt(last.effr, 2, "%"), border=True)
    cols[2].metric("SOFR − EFFR", fmt(last.spread, 1, " bp"), delta=delta,
                   delta_color="off", border=True)
    cols[3].metric("IORB", fmt(last.iorb, 2, "%"), border=True)

    st.subheader("Overnight funding rates")
    draw(time_chart(d, [("sofr", "SOFR", BLUE, "solid"), ("effr", "EFFR", ORANGE, "solid"),
                        ("iorb", "IORB", GREY, "dash")], "Rate (%)", 350, True), "rates")
    st.subheader("The SOFR–EFFR spread")
    draw(time_chart(d, [("spread", "SOFR − EFFR", BLUE, "solid")],
                    "Basis points", 310, True, True), "spread")
    st.subheader("Two markets, one policy anchor")
    st.latex(r"\mathrm{SOFR}-\mathrm{EFFR}=(\mathrm{SOFR}-\mathrm{IORB})-(\mathrm{EFFR}-\mathrm{IORB})")
    draw(time_chart(d, [("sofr_gap", "SOFR − IORB", BLUE, "solid"),
                        ("effr_gap", "EFFR − IORB", ORANGE, "solid")],
                    "Basis points", 320, False, True), "gaps")

    st.subheader("Funding-market drivers")
    a, b, c = st.columns(3)
    a.metric("SOFR volume", fmt(last.sofr_volume_bn / 1000, 3, "T USD"), border=True)
    b.metric("TGA closing balance", fmt(last.tga_bn, 1, "B USD"), border=True)
    c.metric("Net T-bill issuance", fmt_billions(last.net_bills_bn), border=True)
    variable = st.selectbox("Daily series", list(VARIABLES), index=0)
    column, units = VARIABLES[variable]
    draw(time_chart(d, [(column, variable, TEAL, "solid")], units, 300,
                    False, column in {"net_bills_bn", "rrp_iorb_gap"}), "driver")
    with st.expander("Download daily observations"):
        raw_cols = ["sofr", "effr", "iorb", "spread", "sofr_gap", "effr_gap", "sofr_volume_bn",
                    "effr_volume_bn", "tga_bn", "net_bills_bn", "on_rrp_bn", "on_rrp_rate"]
        raw = d[raw_cols]
        st.dataframe(raw.tail(20).sort_index(ascending=False), width="stretch")
        st.download_button("Download all daily data (CSV)", raw.to_csv(index_label="date").encode(),
                           "funding_market_daily.csv", "text/csv")


@st.cache_data(ttl=3600, max_entries=12, show_spinner=False)
def cached_backtest(d, test_days):
    return walk_forward(d, test_days)


def metric_table(metrics):
    table = pd.DataFrame(metrics).T.rename(index=MODEL_NAMES)
    table.index.name = "Model"
    return table.sort_values("rmse_bps").rename(columns={
        "rmse_bps": "RMSE (bp)", "mae_bps": "MAE (bp)", "r2": "Test R²",
        "bias_bps": "Bias (bp)", "n": "Observations",
    })


def next_common_session(panel):
    last = panel.index[-1]
    end = last + pd.Timedelta(days=15)
    closed = set(USFederalHolidayCalendar().holidays(start=last, end=end))
    closed.update(GoodFriday.dates(last, end))
    candidate = last + pd.Timedelta(days=1)
    while candidate.weekday() >= 5 or candidate in closed:
        candidate += pd.Timedelta(days=1)
    return candidate


@st.cache_data(ttl=3600, max_entries=12, show_spinner=False)
def cached_next(panel, policy, target):
    return live_forecast(panel, policy, target)


def forecast_page(d, panel, policy, today):
    st.subheader("One-step-ahead spread forecasts")
    available = len(common_sample(d))
    valid = [n for n in [21, 42, 63, 126, 252] if available >= 120 + n]
    if not valid:
        st.warning(f"Only {available} complete trading dates. At least 141 are required; extend the sample.")
        return
    test_days = st.selectbox("Out-of-sample evaluation window (trading days)", valid,
                             index=valid.index(63) if 63 in valid else len(valid) - 1)
    with st.spinner("Refitting the five forecasting models one trading day at a time…"):
        try:
            f, metrics, component = cached_backtest(d, test_days)
        except ValueError as exc:
            st.warning(str(exc))
            return
    ranked = metric_table(metrics)
    best = min(metrics, key=lambda x: metrics[x]["rmse_bps"])
    st.caption(f"Evaluation: {date_label(f.index[0])} – {date_label(f.index[-1])} · "
               f"{len(f)} common, complete dates · expanding training window")
    c1, c2, c3 = st.columns([1.7, 1, 1])
    c1.metric("Lowest test RMSE", MODEL_NAMES[best], border=True)
    c2.metric("RMSE", fmt(metrics[best]["rmse_bps"], 3, " bp"), border=True)
    c3.metric("Test R²", format_r2(metrics[best]["r2"]), border=True)
    st.dataframe(ranked, width="stretch", column_config={
        "RMSE (bp)": st.column_config.NumberColumn(format="%.3f"),
        "MAE (bp)": st.column_config.NumberColumn(format="%.3f"),
        "Test R²": st.column_config.NumberColumn(format="%.3f"),
        "Bias (bp)": st.column_config.NumberColumn(format="%.3f"),
        "Observations": st.column_config.NumberColumn(format="%d"),
    })
    selected = st.multiselect("Forecast lines", list(MODEL_NAMES),
                              default=list(dict.fromkeys(["separate_arx", best])),
                              format_func=MODEL_NAMES.get)
    colors = {"separate_arx": ORANGE, "direct_arx": BLUE, "direct_ar3": GREY,
              "direct_threshold_ar3": TEAL, "naive": RED}
    series = [("actual", "Actual SOFR − EFFR", NAVY, "solid")]
    series += [(m, MODEL_NAMES[m], colors[m], "dash") for m in selected]
    draw(time_chart(f, series, "Basis points", 390, False, True), "spread_forecast")
    st.caption("All models use identical evaluation dates. Past realized spreads update each subsequent fit; no future observations enter the fit.")
    st.subheader("Separate market forecasts")
    left, right = st.columns(2)
    for col, name, title in [(left, "sofr", "SOFR − IORB"), (right, "effr", "EFFR − IORB")]:
        with col:
            st.markdown(f"**{title}**")
            x, y = st.columns(2)
            x.metric("Test R²", format_r2(component[name]["r2"]), border=True)
            y.metric("RMSE", fmt(component[name]["rmse_bps"], 3, " bp"), border=True)
            draw(time_chart(f, [(f"{name}_gap_actual", "Actual", NAVY, "solid"),
                                (f"{name}_gap_pred", "Forecast", ORANGE, "dash")],
                            "Basis points", 285, False, True), f"{name}_component")
    st.subheader("Next unobserved trading session")
    target = next_common_session(panel)
    st.caption(f"Target: {date_label(target)} · last matched effective date: {date_label(panel.index[-1])}")
    if target.date() < today:
        st.info("The target session has already occurred, but the matched reference rates are not yet in this sample. "
                "This is a conditional estimate for that unpublished observation, not a forecast for tomorrow.")
    elif target.date() == today:
        st.info("The target is today's effective-date observation, conditional on the last published pair of rates.")
    if len(common_sample(d)) < 120:
        st.warning("Insufficient complete training dates.")
    else:
        try:
            p = cached_next(panel, policy, target.date().isoformat())
        except ValueError as exc:
            st.warning(str(exc))
        else:
            x, y, z = st.columns(3)
            x.metric("SOFR − IORB", fmt(p["sofr_gap_pred"], 2, " bp"), border=True)
            y.metric("EFFR − IORB", fmt(p["effr_gap_pred"], 2, " bp"), border=True)
            z.metric("Implied spread", fmt(p["separate_arx"], 2, " bp"), border=True)
            st.dataframe(pd.DataFrame({"Model": [MODEL_NAMES[m] for m in MODEL_NAMES],
                                       "Forecast (bp)": [p[m] for m in MODEL_NAMES]}),
                         hide_index=True, width="stretch",
                         column_config={"Forecast (bp)": st.column_config.NumberColumn(format="%.3f")})
            if "iorb_pct" in p:
                st.caption(f"At target-date IORB {p['iorb_pct']:.2f}%: conditional SOFR "
                           f"{p['sofr_pred_pct']:.4f}%, EFFR {p['effr_pred_pct']:.4f}%.")
            else:
                st.caption("Target-date IORB is not available; only rate gaps and spreads are shown.")
            st.caption("Target calendar is approximate (federal holidays and Good Friday); verify special closures and publication times.")
    with st.expander("Download or inspect daily forecasts"):
        st.dataframe(f.sort_index(ascending=False), width="stretch")
        st.download_button("Download walk-forward forecasts (CSV)", f.to_csv(index_label="date").encode(),
                           "spread_walk_forward.csv", "text/csv")
    st.caption("Latest revised data, not point-in-time vintages. The lowest error on a single holdout does not establish statistical superiority.")


def regression_panel(frame, title, target, cols):
    result = describe(frame, target, cols)
    st.markdown(f"#### {title}")
    a, b = st.columns(2)
    a.metric("In-sample R²", format_r2(result["r2"]), border=True)
    b.metric("Observations", result["n"], border=True)
    st.caption(f"{date_label(result['start'])} – {date_label(result['end'])} · Newey–West HAC, {result['hac_lags']} lags")
    table = pd.DataFrame(result["coefficients"])
    table["term"] = table["term"].map(lambda x: TERMS.get(x, x))
    table = table.rename(columns={"term": "Term", "coefficient": "Coefficient",
                                  "hac_se": "HAC SE", "p_value": "p-value"})
    st.dataframe(table, width="stretch", hide_index=True, column_config={
        "Coefficient": st.column_config.NumberColumn(format="%.4f"),
        "HAC SE": st.column_config.NumberColumn(format="%.4f"),
        "p-value": st.column_config.NumberColumn(format="%.4g"),
    })
    if result["dropped_nonidentified_terms"]:
        terms = ", ".join(TERMS.get(x, x) for x in result["dropped_nonidentified_terms"])
        st.info(f"Not separately identified (constant or collinear): {terms}.")


def estimates_page(d):
    st.subheader("What determines each overnight funding rate?")
    spec = st.radio("Specification", ["Same-day associations", "Lagged dynamic regressions"], horizontal=True)
    st.caption("Coefficients are estimated in basis points, with monetary amounts scaled as indicated. "
               "These are statistical associations, not causal effects.")
    left, right = st.columns(2)
    try:
        if spec == "Same-day associations":
            with left:
                regression_panel(d, "SOFR − IORB", "sofr_gap", SOFR_SAME)
            with right:
                regression_panel(d, "EFFR − IORB", "effr_gap", EFFR_SAME)
        else:
            common = common_sample(d)
            if common.empty:
                st.warning("No complete matched observation dates for the lagged specification.")
                return
            with left:
                regression_panel(common, "SOFR − IORB", "sofr_gap", SOFR_X)
            with right:
                regression_panel(common, "EFFR − IORB", "effr_gap", EFFR_X)
    except ValueError as exc:
        st.warning(str(exc))
    st.markdown("**Interpretation:** OLS identifies conditional associations. Volume and price can be jointly determined. "
                "A statistically significant coefficient is not evidence of a causal effect.")


def methodology():
    st.subheader("Research design")
    st.markdown("SOFR reflects overnight borrowing secured by Treasury collateral. EFFR reflects unsecured federal funds "
                "transactions, where government-sponsored enterprises, particularly FHLBs, are important lenders. "
                "We study the markets separately relative to IORB, then derive the spread.")
    st.latex(r"s_t=100(\mathrm{SOFR}_t-\mathrm{IORB}_t),\quad f_t=100(\mathrm{EFFR}_t-\mathrm{IORB}_t)")
    st.latex(r"\widehat{\mathrm{Spread}}_t=\hat{s}_t-\hat{f}_t")
    st.markdown("#### Market-specific predictors")
    st.table(pd.DataFrame([
        ["SOFR", "SOFR volume, TGA, net bill issuance, ON RRP amount, calendar effects, own rate-gap lag"],
        ["EFFR", "EFFR volume, ON RRP amount, ON RRP award rate − IORB, calendar effects, own rate-gap lag"],
    ], columns=["Equation", "Predictors"]))
    st.markdown("#### Evaluation and data timing")
    st.markdown("- Rate and volume predictors use the preceding matched trading session; Treasury variables use a two-session lag. "
                "The calendar flags mark the last three calendar days of a month and quarter.\n"
                "- Five forecasting specifications are evaluated on the same last N complete trading dates. "
                "The expanding training window is refitted before each target date. "
                "The two-regime threshold is selected using training observations only.\n"
                "- Weekly reserves and overlapping total repo volume are deliberately excluded. "
                "Missing observations are not imputed; collinear terms are omitted from estimated regressions.\n"
                "- This is release-lag-aware pseudo-out-of-sample evaluation with latest revised data, not verified point-in-time vintage data.")
    st.markdown("#### Official data and readings")
    st.markdown("- [New York Fed — SOFR](https://www.newyorkfed.org/markets/reference-rates/sofr) · "
                "[EFFR](https://www.newyorkfed.org/markets/reference-rates/effr)\n"
                "- [U.S. Treasury — Daily Treasury Statement](https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/)\n"
                "- FRED — [IORB](https://fred.stlouisfed.org/series/IORB), "
                "[ON RRP amount](https://fred.stlouisfed.org/series/RRPONTSYD), "
                "[ON RRP award rate](https://fred.stlouisfed.org/series/RRPONTSYAWARD)\n"
                "- [Who's Borrowing and Lending in the Fed Funds Market Today?](https://libertystreeteconomics.newyorkfed.org/2023/10/whos-borrowing-and-lending-in-the-fed-funds-market-today/)\n"
                "- [Research specification and reproducible source code](https://github.com/veridelisi/SOFR-EFFR-Spread)")
