import unittest
import numpy as np
import pandas as pd
from potential_drivers import panel_drivers, parse_ofr, align_driver, correlations, OFR_MNEMONICS
from driver_charts import dual_driver_chart, settlement_chart
from sofr_iorb import coupon_components

class DriverTests(unittest.TestCase):
    def setUp(self):
        self.idx=pd.to_datetime(["2026-11-23","2026-11-24","2026-11-25","2026-11-27","2026-11-30"])
        self.p=pd.DataFrame({"sofr":[3.92,3.94,3.95,3.98,4.03],"p1":[3.87,3.87,3.89,3.92,3.94],
                            "p25":[3.90,3.92,3.93,3.95,4],"p75":[3.97,3.99,4.01,4.03,4.07],
                            "p99":[3.99,4.02,4.03,4.08,4.10],"gap":[2,4,5,8,13],
                            "coupon_settle":[0,0,0,1,1],"net_coupon_bn":[0,0,0,28,81.5],
                            "gross_coupon_bn":[0,0,0,28,240.46]},index=self.idx)
    def test_percentile_arithmetic(self):
        p=panel_drivers(self.p)
        self.assertEqual(p.dispersion.tolist(),[12,15,14,16,16])
        self.assertEqual(p.upper_tail.tolist(),[7,8,8,10,7])
        np.testing.assert_allclose(p.dispersion,p.upper_tail+p.lower_tail)
    def test_ofr_no_imputation(self):
        raw={}
        for i,key in enumerate(OFR_MNEMONICS.values()):
            raw[key]={"timeseries":{"aggregation":[["2026-11-23",1e12],["2026-11-24",None if i==1 else 1e12]]}}
        p=parse_ofr(raw)
        self.assertEqual(p.repo_total.iloc[0],3000)
        self.assertTrue(pd.isna(p.repo_total.iloc[1]))
    def test_auction_absent_vs_missing(self):
        frame=pd.DataFrame({"dealer_awards":[4,np.nan]},index=self.idx[[0,2]])
        s=align_driver(frame,"dealer_awards","auction_date",self.idx)
        self.assertEqual(s.iloc[1],0)
        self.assertTrue(pd.isna(s.iloc[2]))
    def test_weekly_keeps_dates_and_does_not_lag(self):
        weekly=pd.Series([1.,2.],index=self.idx[[0,3]],name="reserves")
        value=align_driver(weekly.to_frame(),"reserves","reserves",self.idx)
        self.assertEqual(len(value),2)
        same,lag=correlations(value,self.p.gap,weekly=True)
        self.assertEqual(same[1],2); self.assertIsNone(lag)
    def test_daily_correlations_use_session_lag(self):
        a,b=correlations(pd.Series([4,5,8,13,20],index=self.idx),self.p.gap)
        self.assertEqual(a[1],5); self.assertEqual(b[1],4)
        self.assertAlmostEqual(b[0],1.)
    def test_chart_axes_and_event_markers(self):
        fig=dual_driver_chart(self.p.net_coupon_bn,self.p.gap,"Net coupon issuance",bars=True)
        self.assertEqual(fig.data[0].type,"bar")
        self.assertEqual(fig.data[1].yaxis,"y2")
        events=settlement_chart(self.p)
        self.assertEqual(events.data[1].mode,"markers")
        self.assertEqual(list(events.data[1].y),[8,13])
        self.assertEqual(events.data[1].customdata[1][1],"$240.46B")
    def test_settlement_hover_is_date_specific(self):
        p = self.p.copy()
        date = pd.Timestamp("2026-12-01")
        p.loc[date] = p.iloc[-1]
        p.loc[date, ["coupon_settle", "net_coupon_bn", "gross_coupon_bn", "gap"]] = [0, 0, 0, 12]
        fig = settlement_chart(p)
        self.assertEqual(fig.layout.hovermode, "closest")
        self.assertIn("Coupon settlement: No", fig.data[0].customdata[-1])
        self.assertNotIn("81.50", fig.data[0].customdata[-1])
        self.assertIn("$81.50B", fig.data[0].customdata[-2])
        self.assertNotIn(date, fig.data[1].x)
    def test_gross_and_net_coupon_units(self):
        r=pd.DataFrame([["2026-11-30","Marketable","Notes","Issues",220000],
                        ["2026-11-30","Marketable","Bonds","Issues",20000],
                        ["2026-11-30","Marketable","Notes","Redemptions",158000],
                        ["2026-11-30","Marketable","Bonds","Redemptions",0]],
                       columns=["record_date","security_market","security_type","transaction_type","transaction_today_amt"])
        p=coupon_components(r)
        self.assertEqual(p.gross_coupon_bn.iloc[0],240)
        self.assertEqual(p.net_coupon_bn.iloc[0],82)

if __name__=="__main__": unittest.main()
