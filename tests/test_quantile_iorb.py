import unittest
import numpy as np
import pandas as pd
from test_forecast_iorb import ForecastTests
from forecast_iorb import forecast_latest
from quantile_iorb import quantile_forecast, quantile_fit, QCOLS

class QuantileTests(unittest.TestCase):
    def test_intercept_only(self):
        y=np.arange(1.,10.)
        self.assertAlmostEqual(quantile_fit(np.ones((len(y),1)),y,.5)[0],5.)

    def test_forecast_order_and_no_target_leakage(self):
        p=ForecastTests().panel()
        t=p.index[-1]
        f=forecast_latest(p, validation_days=20)
        q=quantile_forecast(p,t,tuple(f["validation"].index))
        self.assertTrue(np.all(np.diff(list(q["target"].values()))>=0))
        self.assertTrue(np.all(np.diff(q["validation"][list(QCOLS)],axis=1)>=0))
        self.assertEqual(list(q["validation"].index),list(f["validation"].index))
        self.assertTrue(0<=q["coverage80"]<=1)
        p.loc[t,["sofr","sofr_volume_bn","net_coupon_bn","tga_bn"]]=[9.,9999.,9999.,9999.]
        g=quantile_forecast(p,t,tuple(f["validation"].index))
        self.assertEqual(q["target"],g["target"])
        pd.testing.assert_frame_equal(q["validation"],g["validation"])

if __name__=="__main__": unittest.main()
