import unittest
import numpy as np
import pandas as pd
from sofr_iorb import parse_coupon, settlement_dummy, policy_regimes, estimate
from test_pipeline import synthetic

class GapTests(unittest.TestCase):
    def test_coupon_units_and_missing(self):
        rows = pd.DataFrame([
            ["2025-01-02","Marketable","Notes","Issues","50000"],
            ["2025-01-02","Marketable","Notes","Redemptions","30000"],
            ["2025-01-02","Marketable","Bonds","Issues","20000"],
            ["2025-01-02","Marketable","Bonds","Redemptions","10000"],
            ["2025-01-03","Marketable","Notes","Issues","20000"],
        ], columns=["record_date","security_market","security_type","transaction_type","transaction_today_amt"])
        x = parse_coupon(rows)
        self.assertEqual(x.iloc[0], 30)
        self.assertTrue(np.isnan(x.iloc[1]))
    def test_repeated_rate_is_new_spell(self):
        dates = pd.date_range("2025-01-01",periods=5)
        s = pd.Series([4.4,4.4,4.15,4.4,4.4],index=dates)
        self.assertEqual(policy_regimes(s).tolist(), [1,1,2,3,3])
    def test_settlement_uses_issue_date_and_security_type(self):
        a = pd.DataFrame({"cusip":["a","b","c"], "security_type":["Bill","Note","Bond"],
                          "issue_date":["2025-01-02","2025-01-03","2025-01-03"]})
        idx = pd.to_datetime(["2025-01-02","2025-01-03","2025-01-06"])
        self.assertEqual(settlement_dummy(a,idx).tolist(), [0,1,0])
    def test_estimation_uses_common_sample_and_fixed_effect(self):
        p=synthetic(); rng=np.random.default_rng(41)
        p["regime"]=np.repeat([1,2], [85,85]);p.loc[p.regime==2,"iorb"]=4.15
        p["net_coupon_bn"]=rng.normal(5,20,len(p))
        p["coupon_settle"]=rng.integers(0,2,len(p))
        p.iloc[-1,p.columns.get_loc("net_coupon_bn")]=np.nan
        r, fitted, d=estimate(p)
        self.assertEqual(len(d),169)
        self.assertEqual(set(fitted.columns), {"actual","regime_only","core","settlement_only","full"})
        self.assertGreaterEqual(r["full"]["r2"]+1e-12,r["core"]["r2"])
        self.assertIn("regime_2",[x["term"] for x in r["full"]["coefficients"]])

if __name__ == "__main__": unittest.main()
