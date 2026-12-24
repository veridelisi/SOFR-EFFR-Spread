"""Streamlit entry point for the independent SOFR–EFFR research dashboard."""
from datetime import date, datetime, timezone
import os
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from data import fetch_data
from dashboard import date_label, estimates_page, forecast_page, methodology, overview
from models import features

st.set_page_config(page_title="SOFR–EFFR Spread | VeriDelisi", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp {background-color:#fff;}
.block-container {max-width:1320px;padding-top:2.1rem;padding-bottom:2rem;}
[data-testid="stSidebar"] {background:#f2f6f8;border-right:1px solid #e1e8ec;}
[data-testid="stMetric"] {border-color:#dce5e9;border-radius:8px;}
[data-testid="stMetricValue"] {font-size:clamp(1.25rem,2.2vw,1.85rem);color:#173b54;}
[data-testid="stMetricLabel"] {color:#526778;}
h1,h2,h3 {color:#173b54;letter-spacing:-.025em;}
.brand {font-size:.85rem;letter-spacing:.06em;font-weight:700;color:#176b87;margin-bottom:.3rem;}
.dashboard-footer {text-align:center;color:#637585;font-size:.86rem;margin:2rem 0 .4rem;padding-top:1rem;border-top:1px solid #dce5e9;}
.dashboard-footer a {color:#176b87;text-decoration:none;}
</style>
""", unsafe_allow_html=True)

# A root-level Cloud secret can be used by the existing API client; never expose it.
if not os.environ.get("FRED_API_KEY"):
    try:
        key = st.secrets.get("FRED_API_KEY")
        if key:
            os.environ["FRED_API_KEY"] = str(key)
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        pass

@st.cache_data(ttl=1800, max_entries=8, show_spinner=False)
def load_live_reduced(start, end):
    panel, treasury, policy, metadata = fetch_data(start, end)
    return panel, policy, metadata, datetime.now(timezone.utc)

today = datetime.now(ZoneInfo("America/New_York")).date()
if "sample" not in st.session_state:
    st.session_state.sample = (date(2025, 1, 1), today)

with st.sidebar:
    st.markdown("### VeriDelisi")
    section = st.radio("Research dashboard", ["Market overview", "Forecast comparison",
                                               "Model estimates", "Methodology"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Observation window**")
    with st.form("sample_form"):
        start = st.date_input("Start date", value=st.session_state.sample[0],
                              min_value=date(2022, 5, 1), max_value=today)
        end = st.date_input("End date", value=st.session_state.sample[1],
                            min_value=date(2022, 5, 2), max_value=today)
        submitted = st.form_submit_button("Apply sample", width="stretch")
        if submitted:
            if start >= end:
                st.warning("Start date must precede end date.")
            else:
                st.session_state.sample = (start, end)
    if st.button("Refresh live data", width="stretch"):
        load_live_reduced.clear()
    st.caption("API observations are cached for 30 minutes. No Excel inputs.")
    st.divider()
    st.markdown("[USD funding market map](https://usd-funding-map.streamlit.app/)  \n"
                "[Research dashboard](https://veridelisi.streamlit.app/)  \n"
                "[Source code & methodology](https://github.com/veridelisi/SOFR-EFFR-Spread)")

st.markdown('<div class="brand">VERIDELISI RESEARCH</div>', unsafe_allow_html=True)
st.title("SOFR–EFFR Spread")
st.caption("What drives secured and unsecured overnight U.S. dollar funding rates?")

if section == "Methodology":
    methodology()
else:
    start, end = st.session_state.sample
    try:
        with st.spinner("Loading daily data from the New York Fed, U.S. Treasury and FRED…"):
            panel, policy, metadata, fetched = load_live_reduced(start.isoformat(), end.isoformat())
            if panel.empty:
                raise ValueError("No matched SOFR and EFFR observations in the selected date range.")
            d = features(panel)
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        st.error("The official data service could not provide all required observations.")
        if isinstance(exc, (ValueError, RuntimeError)):
            st.caption(str(exc))
        st.info("Try refreshing live data or selecting a longer date range. No stale or invented data are substituted.")
        st.stop()

    st.caption(f"Matched observations: {date_label(panel.index[0])} – {date_label(panel.index[-1])} "
               f"· {len(panel):,} trading dates · fetched {fetched:%Y-%m-%d %H:%M} UTC")
    missing = {k: n for k, n in metadata["missing_by_column"].items() if n}
    if missing:
        st.warning("Some observations are missing from the aligned sample. They are not filled or interpolated.")
    if section == "Market overview":
        overview(d)
    elif section == "Forecast comparison":
        forecast_page(d, panel, policy, today)
    elif section == "Model estimates":
        estimates_page(d)
    with st.expander("Data coverage and sources"):
        coverage = pd.DataFrame({"Series": list(metadata["latest_observation"]),
                                 "Latest matched date": list(metadata["latest_observation"].values()),
                                 "Missing days": [metadata["missing_by_column"][c]
                                                  for c in metadata["latest_observation"]]})
        st.dataframe(coverage, hide_index=True, width="stretch")
        st.caption(f"FRED transport: {metadata['fred_transport']}. "
                   "Latest observation dates refer to the matched SOFR/EFFR sample, not necessarily the latest standalone release.")

st.markdown("""
<div class="dashboard-footer">Engin Yılmaz · VeriDelisi ·
<a href="https://veridelisi.streamlit.app/">Research dashboard</a> ·
<a href="https://veridelisi.substack.com/">Research notes</a> ·
<a href="https://github.com/veridelisi/SOFR-EFFR-Spread">GitHub</a></div>
""", unsafe_allow_html=True)
