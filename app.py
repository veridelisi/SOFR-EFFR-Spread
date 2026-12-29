"""Primary Streamlit page: SOFR–IORB fixed-effects research."""
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from sofr_iorb import fetch_panel, feature_panel, estimate, regime_summary, CORE, DUMMY
from forecast_iorb import forecast_latest, next_session, append_unpublished, NAMES
from quantile_iorb import quantile_forecast, QCOLS
from potential_drivers import DRIVERS, panel_drivers, load_external, align_driver, correlations
from driver_charts import dual_driver_chart, settlement_chart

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
def load_panel_with_percentiles(start, end):
    return fetch_panel(start, end)

@st.cache_data(ttl=1800, max_entries=8, show_spinner=False)
def load_quantiles(panel, target, validation_dates):
    return quantile_forecast(panel, target, validation_dates)

@st.cache_data(ttl=1800, max_entries=24, show_spinner=False)
def load_potential(group, start, end):
    return load_external(group, start, end)

# One color per consecutive policy-rate spell, including repeated rate levels.
REGIME_COLORS = ("#0072B2", "#D55E00", "#009E73", "#A64CA6", "#B8860B", "#CC4461", "#56B4E9", "#6B7280")
CHART_CONFIG = {"scrollZoom": True, "displayModeBar": True, "displaylogo": False, "doubleClick": "reset"}

ZOOM_HELP = "Drag the handles on the date slider below any chart to zoom in. Drag across the plot or scroll to zoom; double-click or use Reset axes to restore."

def date_chart_layout(fig, ylabel, height=450, suffix="", buttons=True):
    fig.update_layout(
        template="plotly_white", height=height, dragmode="zoom", hovermode=fig.layout.hovermode or "x unified",
        margin=dict(l=25, r=20, t=60, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, x=0),
        xaxis=dict(type="date", fixedrange=False, showgrid=False,
                   rangeslider=dict(visible=True, thickness=0.12),
                   rangeselector=dict(visible=buttons, buttons=[
                       dict(count=7, label="1W", step="day", stepmode="backward"),
                       dict(count=1, label="1M", step="month", stepmode="backward"),
                       dict(count=3, label="3M", step="month", stepmode="backward"),
                       dict(count=6, label="6M", step="month", stepmode="backward"),
                       dict(count=1, label="1Y", step="year", stepmode="backward"),
                       dict(label="All", step="all")], x=0, y=1.02)),
        yaxis=dict(title=ylabel, fixedrange=False, rangemode="normal",
                   gridcolor="#E8EDF0", ticksuffix=suffix),
    )
    return fig

def daily_chart(frame, ylabel, bars=False):
    fig = go.Figure()
    colors = ["#173B54", "#D55E00"]
    for i, col in enumerate(frame):
        color = colors[i % len(colors)]
        if bars:
            fig.add_trace(go.Bar(x=frame.index, y=frame[col], name=col, marker_color=color))
        else:
            fig.add_trace(go.Scatter(x=frame.index, y=frame[col], name=col, mode="lines",
                                     line=dict(color=color, width=2), connectgaps=False))
    return date_chart_layout(fig, ylabel)

def driver_layout(fig, d, ylabel, dual=True):
    date_chart_layout(fig, ylabel, height=480)
    if dual:
        fig.update_layout(
            margin=dict(l=45,r=65,t=65,b=30),
            yaxis=dict(title=dict(text=ylabel,font=dict(color="#0072B2")),tickfont=dict(color="#0072B2")),
            yaxis2=dict(title=dict(text="SOFR − IORB (bps)",font=dict(color="#B5394C")),
                        tickfont=dict(color="#B5394C"),overlaying="y",side="right",
                        showgrid=False,zeroline=False,fixedrange=False))
        fig.add_shape(type="line",xref="paper",x0=0,x1=1,yref="y2",y0=0,y1=0,
                      line=dict(color="#ADBAC4",width=1,dash="dot"),layer="below")
    else:
        fig.add_hline(y=0,line_color="#ADBAC4",line_width=1)
    for i, (_,rows) in enumerate(d.dropna(subset=["regime"]).groupby("regime",sort=True)):
        if i:
            fig.add_vline(x=rows.index[0],line_width=1.3,line_dash="dot",
                          line_color=REGIME_COLORS[i%len(REGIME_COLORS)],opacity=.65)
    return fig

# Archived comparison for the fixed 60/120 sessions ending 23 Dec 2026.
ARCHIVED_DRIVER_SCORES = {
    "dispersion": (1.7103,.7578,1.8366,.7384),
    "iqr": (1.8180,.7264,1.8846,.7246),
    "upper_tail": (1.7838,.7366,1.8554,.7331),
    "lower_tail": (1.7166,.7560,1.7853,.7528),
}

def show_potential_drivers(d, start, end):
    st.subheader("Potential drivers — exploratory analysis")
    st.caption("Explore variables not included in the active forecast model. Data are requested only for the selected source and cached. Weekly data stay at their original observation dates.")
    label=st.selectbox("Potential driver",list(DRIVERS),key="potential_driver")
    col,group,unit,freq,description,source,bars=DRIVERS[label]
    st.markdown(f"{description}  \n[Data source]({source}) · {freq}")
    try:
        if group == "panel":
            frame=panel_drivers(d)
        else:
            with st.spinner("Loading selected official series…"):
                frame=load_potential(group, start, end)
        values=align_driver(frame,col,group,d.index)
        if values.dropna().empty:
            raise ValueError("No published observations for this series in the selected sample.")
        weekly=freq=="Weekly"
        fig=dual_driver_chart(values,d.gap,label,bars=bars,weekly=weekly)
        st.plotly_chart(driver_layout(fig,d,unit),width="stretch",config=CHART_CONFIG,key="potential_driver_zoom")
        st.caption(ZOOM_HELP+" Dotted vertical lines mark IORB regime changes. Blue: selected driver (left axis); red: SOFR − IORB (right axis).")
        same,lag=correlations(values,d.gap,weekly=weekly)
        def show_corr(v): return f"{v:.3f}" if pd.notna(v) else "—"
        if weekly:
            a,b=st.columns(2)
            a.metric("Same observation-date correlation",show_corr(same[0]))
            b.metric("Matched dates",str(same[1]))
            st.caption("Weekly observations are not interpolated. Same-date descriptive correlation uses only dates with SOFR observations; it is not a real-time forecast (weekly series have release lags).")
        else:
            a,b=st.columns(2)
            a.metric("Same-day Pearson r",show_corr(same[0]))
            b.metric("Previous-session Pearson r",show_corr(lag[0]))
            st.caption(f"Matched observations: same day {same[1]}; previous SOFR session {lag[1]}. Descriptive correlations on the selected sample; publication delays, mechanical overlap and revisions mean these are not causal or real-time forecast tests.")
        if col in ARCHIVED_DRIVER_SCORES:
            r60,q60,r120,q120=ARCHIVED_DRIVER_SCORES[col]
            st.markdown("**Archived forecast comparison**")
            result=pd.DataFrame([
                {"Test sessions":60,"Benchmark RMSE (bps)":1.7624,"With selected driver (bps)":r60,"Benchmark OOS R²":.7428,"With selected driver OOS R²":q60},
                {"Test sessions":120,"Benchmark RMSE (bps)":1.8630,"With selected driver (bps)":r120,"Benchmark OOS R²":.7309,"With selected driver OOS R²":q120}])
            st.dataframe(result,hide_index=True,width="stretch",column_config={c:st.column_config.NumberColumn(format="%.3f") for c in result.columns if c!="Test sessions"})
            st.caption("Historical expanding-window test through Dec 23, 2026. Added one previous-session driver to Dynamic OLS; not recomputed for the selected date range. No change to production forecasts.")
        else:
            st.caption("This display does not add the variable to the active regression. See Detailed methodology & research history for prior tests and specifications.")
        export=pd.concat([values.rename(label),d.gap.rename("SOFR − IORB (bps)")],axis=1).sort_index()
        st.download_button("Download selected potential driver (CSV)",export.to_csv(index_label="date"),"potential_driver.csv","text/csv")
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        st.warning(f"Selected potential driver unavailable: {exc}. Existing model data remain available.")

def forecast_chart(d, f, q):
    fig = go.Figure()
    target = f["date"]
    if q is not None:
        v = q["validation"]
        band = pd.concat([v[list(QCOLS)], pd.DataFrame([q["target"]], index=[target])])
        fig.add_trace(go.Scatter(x=band.index,y=band.q10,name="Q10",mode="lines",
                                 line=dict(width=0),showlegend=False,hovertemplate="Q10: %{y:.2f} bps<extra></extra>"))
        fig.add_trace(go.Scatter(x=band.index,y=band.q90,name="Q10–Q90 (80% nominal)",mode="lines",
                                 fill="tonexty",fillcolor="rgba(0,114,178,0.15)",line=dict(width=0),
                                 hovertemplate="Q90: %{y:.2f} bps<extra></extra>"))
        fig.add_trace(go.Scatter(x=band.index,y=band.q50,name="Quantile median",mode="lines+markers",
                                 line=dict(color="#0072B2",dash="dot",width=2),marker=dict(size=4)))
        actual = d.loc[(d.index >= v.index[0]) & (d.index <= target),"gap"]
    else:
        actual = d.loc[d.index <= target,"gap"].tail(60)
    fig.add_trace(go.Scatter(x=actual.index,y=actual,name="Actual spread",mode="lines+markers",
                             line=dict(color="#173B54",width=2),marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=[target],y=[f["forecast_bps"]],name="Selected point forecast",mode="markers",
                             marker=dict(color="#D55E00",size=13,symbol="diamond")))
    return date_chart_layout(fig,"SOFR − IORB (bps)",height=470)

def interactive_rate_chart(d, spread=False):
    fig = go.Figure()
    series = "gap" if spread else "sofr"
    label = "SOFR − IORB" if spread else "SOFR"
    unit = " bps" if spread else "%"
    fig.add_trace(go.Scatter(
        x=d.index, y=d[series], name=label, mode="lines",
        line=dict(color="#173B54", width=2), connectgaps=False,
        hovertemplate="%{y:.2f}" + unit + "<extra>" + label + "</extra>",
    ))
    regimes = d.dropna(subset=["regime", "iorb"]).groupby("regime", sort=True)
    for i, (regime, rows) in enumerate(regimes):
        color = REGIME_COLORS[i % len(REGIME_COLORS)]
        name = f"R{int(regime)} · IORB {rows.iorb.iloc[0]:.2f}%"
        if not spread:
            fig.add_trace(go.Scatter(
                x=rows.index, y=rows.iorb, name=name,
                mode="lines" if len(rows) > 1 else "markers",
                line=dict(color=color, width=3, dash="dot"),
                marker=dict(color=color, size=7),
                hovertemplate="%{y:.2f}%<extra>" + name + "</extra>",
                connectgaps=False,
            ))
        if i:
            fig.add_vline(x=rows.index[0], line_width=1.5,
                          line_dash="dot", line_color=color, opacity=0.65)
    if spread:
        fig.add_hline(y=0, line_color="#9CA3AF", line_width=1)
    return date_chart_layout(fig, "Basis points" if spread else "Rate (%)",
                             suffix="" if spread else "%")

today = datetime.now(ZoneInfo("America/New_York")).date()
with st.sidebar:
    st.markdown("### VeriDelisi")
    section = st.radio("Research dashboard", ["Market overview", "Model estimates", "Detailed methodology & research history"])
    with st.form("sample"):
        start = st.date_input("Start date", date(2025,1,1), min_value=date(2022,5,1), max_value=today)
        end = st.date_input("End date", today, min_value=date(2022,5,2), max_value=today)
        st.form_submit_button("Apply sample")
    if st.button("Refresh official data"): 
        load_panel_with_percentiles.clear()
        load_quantiles.clear()
        load_potential.clear()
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
            p = load_panel_with_percentiles(start.isoformat(), end.isoformat())
            d = feature_panel(p)
        if d.empty: raise ValueError("No SOFR observations")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        st.error(f"Official data could not be loaded: {exc}")
        st.stop()
    st.caption(f"{len(p):,} SOFR trading dates · {p.index[0]:%d %b %Y} – {p.index[-1]:%d %b %Y}")
    missing = p[["sofr","sofr_volume_bn","iorb","regime","net_coupon_bn","tga_bn",DUMMY]].isna().sum()
    if missing.any():
        st.warning("Some official observations are missing. Incomplete rows are excluded from models, not filled.")
    if section == "Market overview":
        a,b,c,e = st.columns(4)
        a.metric("SOFR", f"{d.sofr.iloc[-1]:.2f}%")
        b.metric("IORB", f"{d.iorb.iloc[-1]:.2f}%")
        c.metric("SOFR − IORB", f"{d.gap.iloc[-1]:+.1f} bps")
        e.metric("IORB regimes", str(d.regime.nunique()))
        st.subheader("SOFR vs IORB (%)")
        st.plotly_chart(interactive_rate_chart(d), width="stretch", config=CHART_CONFIG, key="rates_zoom")
        st.caption(ZOOM_HELP + " Dotted lines show consecutive IORB regimes.")
        st.subheader("SOFR − IORB (basis points)")
        st.plotly_chart(interactive_rate_chart(d, spread=True), width="stretch", config=CHART_CONFIG, key="spread_zoom")
        st.subheader("Consecutive IORB regimes")
        st.dataframe(regime_summary(p), hide_index=True, width="stretch",
                     column_config={"mean_gap_bps": st.column_config.NumberColumn(format="%.1f")})
        st.subheader("Daily drivers")
        st.caption("Variables used in the current model. The SOFR–IORB spread is shown alongside each driver.")
        label = st.selectbox("Series", ["SOFR volume","Net coupon issuance","TGA balance","Coupon settlement dummy"])
        col = {"SOFR volume":"sofr_volume_bn","Net coupon issuance":"net_coupon_bn","TGA balance":"tga_bn","Coupon settlement dummy":DUMMY}[label]
        if col == DUMMY:
            fig=driver_layout(settlement_chart(d,DUMMY),d,"SOFR − IORB (bps)",dual=False)
            st.caption("Red dots mark Treasury note or bond issue/settlement dates. Hover over a dot for the date, spread and gross/net coupon issuance.")
        else:
            fig=driver_layout(dual_driver_chart(d[col],d.gap,label,bars=col=="net_coupon_bn"),d,"USD billions")
            st.caption("Blue: driver (left axis). Red: SOFR − IORB (right axis).")
        st.plotly_chart(fig,width="stretch",config=CHART_CONFIG,key="daily_driver_zoom")
        st.caption(ZOOM_HELP+" Dotted vertical lines mark IORB regime changes.")
        st.download_button("Download daily data (CSV)",panel_drivers(d).to_csv(index_label="date"),"sofr_iorb_daily.csv","text/csv")
        st.divider()
        show_potential_drivers(d, start.isoformat(), p.index[-1].date().isoformat())
    else:
        st.subheader("Latest one-session forecast")
        last = p.index[-1]
        next_date = next_session(last)
        choices = [last]
        if next_date.date() <= today:
            choices.append(next_date)
        target = st.selectbox("Forecast target (SOFR effective date)", choices,
                              index=len(choices)-1, format_func=lambda t: t.strftime("%d %b %Y") +
                              (" — published, held out" if t == last else " — next candidate session, unpublished"))
        try:
            forecast_panel = p if target == last else append_unpublished(p, target)
            f = forecast_latest(forecast_panel, target)
            st.markdown(f"**Best forecast model:** {NAMES[f['best']]}")
            a, b, c, e, g = st.columns(5)
            a.metric("Forecast SOFR", f"{f['forecast_sofr']:.3f}%")
            b.metric("Forecast SOFR − IORB", f"{f['forecast_bps']:+.1f} bps")
            c.metric("Actual SOFR", f"{f['actual_sofr']:.2f}%" if f["actual_sofr"] is not None else "Not published")
            e.metric("Actual SOFR − IORB", f"{f['actual_bps']:+.1f} bps" if f["actual_bps"] is not None else "Not published")
            g.metric("Error (forecast − actual)", f"{f['forecast_bps']-f['actual_bps']:+.1f} bps" if f["actual_bps"] is not None else "—")
            val = f["validation"]
            st.caption(f"IORB: {f['iorb']:.2f}% · Trained through {f['training_end']:%d %b %Y} ({f['n_train']} complete dates). "
                       f"Selected by lowest walk-forward RMSE on {len(val)} preceding sessions; target excluded from fitting and selection.")
            if f["new_regime"]:
                st.info("New IORB regime: the previous regime effect is used until observations are available.")
            q = None
            st.subheader("Quantile regression — forecast uncertainty")
            try:
                with st.spinner("Estimating dynamic quantiles and walk-forward coverage…"):
                    q = load_quantiles(forecast_panel, target, tuple(val.index))
                z = q["target"]
                a,b,c,e = st.columns(4)
                a.metric("Median spread (Q50)", f"{z['q50']:+.1f} bps")
                b.metric("80% spread interval (Q10–Q90)", f"{z['q10']:+.1f} to {z['q90']:+.1f} bps")
                c.metric("80% SOFR interval", f"{f['iorb']+z['q10']/100:.3f}–{f['iorb']+z['q90']/100:.3f}%")
                e.metric("Observed 80% interval coverage", f"{q['coverage80']:.1%}")
                st.caption("Conditional forecast quantiles, not a coefficient confidence interval. "
                           "The nominal 80% interval is evaluated on the preceding walk-forward sessions; actual coverage may differ.")
                qt = pd.DataFrame([{"Quantile": k.upper(), "Spread (bps)": z[k],
                                    "Implied SOFR (%)": f["iorb"]+z[k]/100} for k in QCOLS])
                st.dataframe(qt, hide_index=True, width="stretch", column_config={
                    "Spread (bps)": st.column_config.NumberColumn(format="%.2f"),
                    "Implied SOFR (%)": st.column_config.NumberColumn(format="%.3f")})
                with st.expander("Quantile forecast validation"):
                    comparison = pd.DataFrame([{"Model":"Dynamic OLS", **f["scores"]["dynamic"]},
                                               {"Model":"Dynamic quantile median (Q50)", **q["scores"]}])
                    st.dataframe(comparison[["Model","rmse_bps","mae_bps","r2"]].rename(columns={
                        "rmse_bps":"RMSE (bps)","mae_bps":"MAE (bps)","r2":"R²"}),hide_index=True,width="stretch",
                        column_config={k:st.column_config.NumberColumn(format="%.3f") for k in ["RMSE (bps)","MAE (bps)","R²"]})
                    st.dataframe(pd.DataFrame(q["calibration"]),hide_index=True,width="stretch",
                                 column_config={"Pinball loss (bps)":st.column_config.NumberColumn(format="%.3f"),
                                                "Observed below / equal":st.column_config.NumberColumn(format="percent")})
                    st.caption(f"Q25–Q75 observed coverage: {q['coverage50']:.1%}. Q10–Q90 mean width: {q['width80']:.2f} bps. "
                               f"Raw quantile crossings on {q['crossings']} of {len(val)} validation dates; "
                               "all forecasts were monotonically rearranged before scoring. "
                               f"Target raw crossing: {'yes' if q['target_crossed'] else 'no'}.")
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                st.warning(f"Quantile forecast unavailable: {exc}")
            st.plotly_chart(forecast_chart(d,f,q), width="stretch", config=CHART_CONFIG, key="latest_forecast")
            st.caption(ZOOM_HELP)
            with st.expander("Forecast model comparison — preceding sessions"):
                ranking = pd.DataFrame([{"Model": NAMES[k], "RMSE (bps)": v["rmse_bps"], "MAE (bps)": v["mae_bps"],
                                         "R²": v["r2"], "Selected": k == f["best"]} for k,v in f["scores"].items()]).sort_values("RMSE (bps)")
                st.dataframe(ranking, hide_index=True, width="stretch",
                             column_config={k:st.column_config.NumberColumn(format="%.2f") for k in ["RMSE (bps)", "MAE (bps)", "R²"]})
            st.caption("Forecast inputs: previous published SOFR spread and volume; Treasury net coupon issuance and TGA lagged two SOFR sessions; "
                       "scheduled coupon settlement and known IORB. Historical results use today's published data, not point-in-time vintages. "
                       "Next candidate date uses a federal-holiday calendar; actual SOFR publication confirms the session.")
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            st.warning(f"Forecast unavailable: {exc}")
        st.divider()
        st.subheader("Same-day model estimates")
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
        st.plotly_chart(daily_chart(fitted[["actual",picked]].rename(columns={"actual":"Actual SOFR − IORB",picked:"Fitted"}), "Basis points"), width="stretch", config=CHART_CONFIG, key="fitted_zoom")
        st.subheader("Coefficients (Newey–West HAC, 5 lags)")
        co = pd.DataFrame(report["coefficients"])
        co["term"] = co.term.map(lambda x:labels.get(x,x))
        st.dataframe(co,hide_index=True,width="stretch")
        if report["dropped_nonidentified_terms"]:
            st.caption("Nonidentified terms: "+", ".join(report["dropped_nonidentified_terms"]))
        st.subheader("Model comparison — identical estimation dates")
        table = pd.DataFrame([{"Model":names[k],"R²":r["r2"],"Adjusted R²":r["adjusted_r2"],"Within R²":r["within_r2"],"RMSE (bps)":r["rmse_bps"]} for k,r in reports.items()])
        st.dataframe(table,hide_index=True,width="stretch",column_config={k:st.column_config.NumberColumn(format="%.4f") for k in ["R²","Adjusted R²","Within R²","RMSE (bps)"]})
        st.caption("Net coupon issuance and the settlement date indicator overlap strongly. The forecast comparison above uses release-lag-aware variants of these models.")
        st.download_button("Download fitted values (CSV)",fitted.to_csv(index_label="date"),"sofr_iorb_fitted.csv","text/csv")
st.divider()
st.caption("Engin Yılmaz · [VeriDelisi](https://veridelisi.streamlit.app/) · [USD funding map](https://usd-funding-map.streamlit.app/) · [Research notes](https://veridelisi.substack.com/)")
