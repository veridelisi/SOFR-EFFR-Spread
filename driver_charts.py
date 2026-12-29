"""Plotly chart traces for observed drivers and the SOFR–IORB spread."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

def dual_driver_chart(values, gap, label, bars=False, weekly=False):
    fig = go.Figure()
    if bars:
        fig.add_trace(go.Bar(x=values.index,y=values,name=label,marker_color="#0072B2",opacity=.72,
                             hovertemplate="%{y:,.2f}<extra>"+label+"</extra>"))
    else:
        fig.add_trace(go.Scatter(x=values.index,y=values,name=label,mode="markers" if weekly else "lines",
                                 marker=dict(color="#0072B2",size=7),line=dict(color="#0072B2",width=2),
                                 connectgaps=False,hovertemplate="%{y:,.2f}<extra>"+label+"</extra>"))
    fig.add_trace(go.Scatter(x=gap.index,y=gap,name="SOFR − IORB (right axis)",yaxis="y2",
                             mode="lines",line=dict(color="#B5394C",width=2),connectgaps=False,
                             hovertemplate="%{y:+.1f} bps<extra>SOFR − IORB</extra>"))
    return fig

def settlement_chart(d, dummy="coupon_settle"):
    fig = go.Figure(go.Scatter(x=d.index,y=d.gap,name="SOFR − IORB",mode="lines",
                    line=dict(color="#173B54",width=2),hovertemplate="Date: %{x|%d %b %Y}<br>SOFR − IORB: %{y:+.1f} bps%{customdata}<extra></extra>"))
    event = d.loc[d[dummy].eq(1)]
    gross = event["gross_coupon_bn"] if "gross_coupon_bn" in event else pd.Series(np.nan,index=event.index)
    def fmt(v): return f"${v:,.2f}B" if pd.notna(v) else "Unavailable"
    custom = np.column_stack([event.net_coupon_bn.map(fmt),gross.map(fmt)])
    # One date-specific tooltip for each daily point, including event days.
    # Do not borrow the nearest settlement marker on a non-settlement date.
    detail = pd.Series("<br>Coupon settlement: No", index=d.index, dtype=object)
    detail.loc[event.index] = [
        f"<br>Coupon settlement: Yes<br>Net coupon issuance: {net}<br>Gross coupon issuance: {gross}"
        for net, gross in custom
    ]
    fig.data[0].customdata = detail.to_numpy()
    fig.add_trace(go.Scatter(x=event.index,y=event.gap,name="Coupon settlement day",mode="markers",
                    customdata=custom,marker=dict(color="#BD334A",size=9,symbol="circle",line=dict(color="white",width=1)),
                    hovertemplate="Settlement date: %{x|%d %b %Y}<br>Spread: %{y:+.1f} bps<br>Net coupon issuance: %{customdata[0]}<br>Gross coupon issuance: %{customdata[1]}<extra></extra>"))
    fig.update_layout(hovermode="closest", hoverdistance=10)
    return fig
