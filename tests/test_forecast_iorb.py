import unittest
import numpy as np
import pandas as pd
from test_pipeline import synthetic
from forecast_iorb import forecast_latest, next_session

class ForecastTests(unittest.TestCase):
    def panel(self):
        p = synthetic()
        rng = np.random.default_rng(22)
        p["regime"] = np.repeat([1,2], [85,85])
        p.loc[p.regime == 2, "iorb"] = 4.15
        p["net_coupon_bn"] = rng.normal(0,20,len(p))
        p["coupon_settle"] = rng.integers(0,2,len(p))
        return p

    def test_target_realized_inputs_do_not_affect_forecast_or_selection(self):
        p = self.panel()
        f = forecast_latest(p)
        p.loc[p.index[-1], ["sofr","sofr_volume_bn","tga_bn","net_coupon_bn"]] = [9.,9999.,9999.,9999.]
        g = forecast_latest(p)
        self.assertEqual(f["best"],g["best"])
        self.assertEqual(f["estimates"],g["estimates"])
        self.assertEqual(f["scores"],g["scores"])
        self.assertNotEqual(f["actual_bps"],g["actual_bps"])
        self.assertLess(f["training_end"],f["date"])
        self.assertLess(f["validation"].index[-1],f["date"])

    def test_unpublished_target(self):
        p = self.panel()
        target = next_session(p.index[-1])
        p.loc[target] = np.nan
        p.loc[target, ["iorb","regime","coupon_settle"]] = [4.15, 2, 0]
        f = forecast_latest(p)
        self.assertIsNone(f["actual_sofr"])
        self.assertTrue(np.isfinite(f["forecast_sofr"]))
        self.assertEqual(f["best"],min(f["scores"],key=lambda k:(f["scores"][k]["rmse_bps"],f["scores"][k]["mae_bps"])))

    def test_new_regime_predictable(self):
        p = self.panel()
        p.loc[p.index[-1], ["iorb","regime"]] = [4.,3]
        self.assertTrue(forecast_latest(p)["new_regime"])

if __name__ == "__main__":
    unittest.main()
