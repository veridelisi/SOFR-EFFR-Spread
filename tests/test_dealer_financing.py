"""Weekly primary dealer financing driver tests."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from potential_drivers import (PD_FINANCING_IDS, aggregate_dealer_financing,
                               load_external, align_driver, correlations)

class DealerFinancingTests(unittest.TestCase):
    def setUp(self):
        self.idx = pd.to_datetime(["2026-11-18", "2026-11-25", "2026-12-02"])
        self.raw = pd.DataFrame({key: [100000., 120000., 140000.] if key.startswith("PDSORA")
                                 else [80000., 90000., 100000.] for key in PD_FINANCING_IDS},
                                index=self.idx)

    def test_complete_components_and_ratio(self):
        p = aggregate_dealer_financing(self.raw)
        np.testing.assert_allclose(p.dealer_net_repo, [120, 180, 240])
        np.testing.assert_allclose(p.dealer_repo_ratio, [1.25, 4/3, 1.4])

    def test_missing_components_and_zero_denominator(self):
        self.raw.loc[self.idx[1], PD_FINANCING_IDS[0]] = np.nan
        self.raw.loc[self.idx[2], list(PD_FINANCING_IDS[6:])] = 0
        p = aggregate_dealer_financing(self.raw)
        self.assertTrue(pd.isna(p.dealer_net_repo.iloc[1]))
        self.assertTrue(pd.isna(p.dealer_repo_ratio.iloc[1]))
        self.assertEqual(p.dealer_net_repo.iloc[2], 840)
        self.assertTrue(pd.isna(p.dealer_repo_ratio.iloc[2]))

    def test_api_date_alignment_and_weekly_correlation(self):
        def fake_json(url, params):
            key = url.rsplit("/", 1)[-1].removesuffix(".json")
            return {"pd":{"timeseries":[{"asofdate":str(date.date()), "keyid":key, "value":str(value)}
                                      for date,value in self.raw[key].items()]}}
        with patch("potential_drivers.get_json", side_effect=fake_json) as mocked:
            p=load_external("dealer_financing","2026-11-18","2026-12-02")
            self.assertEqual(mocked.call_count, 12)
        calendar=pd.to_datetime(["2026-11-18","2026-11-19","2026-12-02"])
        v=align_driver(p,"dealer_net_repo","dealer_financing",calendar)
        self.assertEqual(v.index.tolist(),self.idx.tolist())
        same,lag=correlations(v,pd.Series([0,1,9],index=calendar),weekly=True)
        self.assertEqual(same[1],2)
        self.assertIsNone(lag)

if __name__ == "__main__":
    unittest.main()
