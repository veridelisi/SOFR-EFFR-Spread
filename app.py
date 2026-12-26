"""Primary Streamlit page: SOFR–IORB fixed-effects research."""
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import os
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from sofr_iorb import fetch_panel, feature_panel, estimate, regime_summary, CORE, DUMMY

st.set_page_config(page_title="SOFR–IORB | VeriDelisi", page_icon="📈", layout="wide")
st.markdown("""<style>
.stApp {background:#fff;} .block-container {max-width:1280px;padding-top:2rem;}
[data-testid=stSidebar] {background:#f2f6f8;} h1,h2,h3 {color:#173b54;}
</style>""", unsafe_allow_html=True)
if not os.environ.get("FRED_API_KEY"):
    try:
        key = st.secrets.get("FRED_API_KEY")
        if key: os.environ["FRED_API_KEY"] = str(key)
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        pass

@st.cache_data(ttl=1800, max_entries=8, show_spinner=False)
def load_panel(start, end):
    return fetch_panel(start, end)

today = datetime.now(ZoneInfo("America/New_York")).date()
with st.sidebar:
    st.markdown("### VeriDelisi")
    section = st.radio("Research dashboard", ["Market overview", "Model estimates", "Detailed methodology & research history"])
    with st.form("sample"):
        start = st.date_input("Start date", date(2025,1,1), min_value=date(2022,5,1), max_value=today)
        end = st.date_input("End date", today, min_value=date(2022,5,2), max_value=today)
        st.form_submit_button("Apply sample")
    if st.button("Refresh official data"): load_panel.clear()
    st.caption("Live official data services. Cached for 30 minutes.")
    st.markdown("[GitHub](https://github.com/veridelisi/SOFR-EFFR-Spread) · [Research notes](https://veridelisi.substack.com/)")
st.title("SOFR–IORB Spread")
st.caption("Treasury settlements, repo activity and liquidity across interest-rate regimes")
if section == "Detailed methodology & research history":
    st.markdown(Path(__file__).with_name("README.md").read_text(encoding="utf-8").split("\n## Reproduce",1)[0])
    with st.expander("Previous SOFR–EFFR model and forecast evaluation"):
        st.markdown(Path(__file__).with_name("LEGACY_SOFR_EFFR.md").read_text(encoding="utf-8"))
else:
    if start >= end: st.error("Start date must precede end date."); st.stop()
    try:
        with st.spinner("Loading official data…"):
            p = load_panel(start.isoformat(), end.isoformat())
            d = feature_panel(p)
        if d.empty: raise ValueError("No SOFR observations")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        st.error(f"Official data could not be loaded: {exc}")
        st.stop()
    st.caption(f"{len(p):,} SOFR trading dates · {p.index[0]:%d %b %Y} – {p.index[-1]:%d %b %Y}")
    missing = p.isna().sum()
    if missing.any():
        st.warning("Some official observations are missing. Incomplete rows are excluded from models, not filled.")
    if section == "Market overview":
        a,b,c,e = st.columns(4)
        a.metric("SOFR", f"{d.sofr.iloc[-1]:.2f}%")
        b.metric("IORB", f"{d.iorb.iloc[-1]:.2f}%")
        c.metric("SOFR − IORB", f"{d.gap.iloc[-1]:+.1f} bps")
        e.metric("IORB regimes", str(d.regime.nunique()))
        st.subheader("SOFR vs IORB (%)")
        st.line_chart(d[["sofr","iorb"]].rename(columns={"sofr":"SOFR","iorb":"IORB"}))
        st.subheader("SOFR − IORB (basis points)")
        st.line_chart(d[["gap"]].rename(columns={"gap":"SOFR − IORB"}))
        st.subheader("Consecutive IORB regimes")
        st.dataframe(regime_summary(p), hide_index=True, width="stretch")
        st.subheader("Daily drivers")
        label = st.selectbox("Series", ["SOFR volume","Net coupon issuance","TGA balance","Coupon settlement dummy"])
        col = {"SOFR volume":"sofr_volume_bn","Net coupon issuance":"net_coupon_bn","TGA balance":"tga_bn","Coupon settlement dummy":DUMMY}[label]
        if col in ("net_coupon_bn", DUMMY): st.bar_chart(d[[col]].rename(columns={col:label}))
        else: st.line_chart(d[[col]].rename(columns={col:label}))
        st.download_button("Download daily data (CSV)",d.to_csv(index_label="date"),"sofr_iorb_daily.csv","text/csv")
    else:
        st.info("Same-day in-sample regressions, not real-time forecasts.")
        try:
            reports, fitted, complete = estimate(p)
        except ValueError as exc:
            st.warning(str(exc)); st.stop()
        names = {"regime_only":"IORB regimes only","core":"Volume + net coupon + TGA","settlement_only":"Volume + TGA + settlement dummy","full":"All four drivers"}
        labels = {"volume_100":"SOFR volume / $100bn","coupon_10":"Net coupon issuance / $10bn","tga_100":"TGA / $100bn",DUMMY:"Coupon settlement dummy"}
        picked = st.selectbox("Model",list(names),format_func=names.get,index=3)
        report = reports[picked]
        a,b,c,e=st.columns(4)
        a.metric("In-sample R²",f"{report['r2']:.2%}" if report['r2'] is not None else "—")
        b.metric("Within-regime R²",f"{report['within_r2']:.2%}" if report['within_r2'] is not None else "—")
        c.metric("RMSE",f"{report['rmse_bps']:.3f} bps")
        e.metric("Complete observations",f"{len(complete):,}")
        st.line_chart(fitted[["actual",picked]].rename(columns={"actual":"Actual SOFR − IORB",picked:"Fitted"}))
        st.subheader("Coefficients (Newey–West HAC, 5 lags)")
        co = pd.DataFrame(report["coefficients"])
        co["term"] = co.term.map(lambda x:labels.get(x,x))
        st.dataframe(co,hide_index=True,width="stretch")
        if report["dropped_nonidentified_terms"]:
            st.caption("Nonidentified terms: "+", ".join(report["dropped_nonidentified_terms"]))
        st.subheader("Model comparison — identical estimation dates")
        table = pd.DataFrame([{"Model":names[k],"R²":r["r2"],"Adjusted R²":r["adjusted_r2"],"Within R²":r["within_r2"],"RMSE (bps)":r["rmse_bps"]} for k,r in reports.items()])
        st.dataframe(table,hide_index=True,width="stretch",column_config={k:st.column_config.NumberColumn(format="%.4f") for k in ["R²","Adjusted R²","Within R²","RMSE (bps)"]})
        st.caption("Net coupon issuance and the settlement date indicator overlap strongly. The dummy model is retained as a candidate for a future release-lag-aware forecast test.")
        st.download_button("Download fitted values (CSV)",fitted.to_csv(index_label="date"),"sofr_iorb_fitted.csv","text/csv")
st.divider()
st.caption("Engin Yılmaz · [VeriDelisi](https://veridelisi.streamlit.app/) · [USD funding map](https://usd-funding-map.streamlit.app/) · [Research notes](https://veridelisi.substack.com/)")
