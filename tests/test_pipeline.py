import unittest
import numpy as np
import pandas as pd

from data import parse_bills, parse_tga
from models import describe, features, fit, walk_forward


class DataTests(unittest.TestCase):
    def test_tga_uses_closing_row_and_million_to_billion(self):
        d = pd.DataFrame({
            "record_date": ["2025-01-02"] * 2,
            "account_type": ["Treasury General Account (TGA) Opening Balance",
                             "Treasury General Account (TGA) Closing Balance"],
            "close_today_bal": ["null", "null"], "open_today_bal": ["700000", "800000"]})
        self.assertEqual(parse_tga(d).iloc[0, 0], 800)

    def test_bill_issues_and_redemptions(self):
        d = pd.DataFrame({
            "record_date": ["2025-01-02"] * 4 + ["2025-01-03"],
            "security_market": ["Marketable"] * 5,
            "security_type": ["Bills", "Bills", "Bills", "Notes", "Bills"],
            "transaction_type": ["Issues", "Issues", "Redemptions", "Issues", "Issues"],
            "transaction_today_amt": ["30000", "5000", "20000", "100000", "100"]})
        net = parse_bills(d).net_bills_bn
        self.assertEqual(net.iloc[0], 15)
        self.assertTrue(np.isnan(net.iloc[1]))  # missing redemption is not zero


def synthetic():
    rng = np.random.default_rng(28)
    dates = pd.bdate_range("2025-01-01", periods=170, name="date")
    return pd.DataFrame({
        "sofr": 4.4 + rng.normal(0, .03, len(dates)),
        "effr": 4.35 + rng.normal(0, .01, len(dates)),
        "iorb": 4.4, "sofr_volume_bn": rng.uniform(2000, 3500, len(dates)),
        "effr_volume_bn": rng.uniform(50, 120, len(dates)),
        "tga_bn": rng.uniform(650, 950, len(dates)), "net_bills_bn": rng.normal(0, 20, len(dates)),
    }, index=dates)


class ModelTests(unittest.TestCase):
    def test_identity_and_lags(self):
        p = synthetic()
        d = features(p)
        np.testing.assert_allclose(d.sofr_gap - d.effr_gap, d.spread, atol=1e-8)
        self.assertAlmostEqual(d.tga_100_l2.iloc[5], p.tga_bn.iloc[3] / 100)
        self.assertAlmostEqual(d.sofr_vol_100_l1.iloc[5], p.sofr_volume_bn.iloc[4] / 100)

    def test_constant_predictor_not_identified(self):
        p = synthetic()
        p["effr_volume_bn"] = 80.0
        d = features(p)
        report = describe(d, "effr_gap", ["effr_vol_10", "month_end"])
        self.assertEqual(report["dropped_nonidentified_terms"], ["effr_vol_10"])
        self.assertEqual(fit(d, "effr_gap", ["effr_vol_10", "month_end"])[1], 0.0)

    def test_on_rrp_is_not_required_or_used(self):
        p = synthetic()
        baseline, _, _ = walk_forward(features(p), test_days=4)
        p["on_rrp_bn"] = 999999
        p["on_rrp_rate"] = -999
        changed, _, _ = walk_forward(features(p), test_days=4)
        pd.testing.assert_frame_equal(baseline, changed)

    def test_current_day_changes_cannot_change_its_forecast(self):
        p = synthetic()
        f, _, _ = walk_forward(features(p), test_days=4)
        changed = p.copy()
        changed.iloc[-1, changed.columns.get_loc("sofr")] += 1
        changed.iloc[-1, changed.columns.get_loc("tga_bn")] += 100
        g, _, _ = walk_forward(features(changed), test_days=4)
        for name in ["separate_arx", "direct_arx", "direct_ar3", "direct_threshold_ar3", "naive"]:
            self.assertAlmostEqual(f[name].iloc[-1], g[name].iloc[-1])
        self.assertNotEqual(f.actual.iloc[-1], g.actual.iloc[-1])
        np.testing.assert_allclose(f.sofr_gap_pred - f.effr_gap_pred, f.separate_arx)


if __name__ == "__main__":
    unittest.main()
