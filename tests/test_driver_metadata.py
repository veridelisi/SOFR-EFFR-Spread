"""Regression tests for the metadata consumed by the potential-driver chart."""
import unittest

import pandas as pd

from potential_drivers import DRIVERS, align_driver, panel_drivers


class DriverMetadataTests(unittest.TestCase):
    def test_all_driver_entries_match_chart_contract(self):
        for label, metadata in DRIVERS.items():
            with self.subTest(driver=label):
                col, group, unit, freq, description, source, bars = metadata
                self.assertIn(freq, ("Daily", "Weekly"))
                self.assertIn(unit, ("Basis points", "USD billions", "Ratio (×)"))
                self.assertTrue(source.startswith("https://"))
                self.assertIsInstance(bars, bool)

    def test_percentile_drivers_prepare_daily_chart_values(self):
        index = pd.to_datetime(["2026-11-23", "2026-11-24"])
        panel = pd.DataFrame(
            {"sofr": [3.92, 3.94], "p1": [3.87, 3.87],
             "p25": [3.90, 3.92], "p75": [3.97, 3.99],
             "p99": [3.99, 4.02]}, index=index)
        frame = panel_drivers(panel)
        expected = {"dispersion": [12, 15], "upper_tail": [7, 8],
                    "lower_tail": [5, 7], "iqr": [7, 7]}
        for label, metadata in DRIVERS.items():
            if metadata[0] not in expected:
                continue
            with self.subTest(driver=label):
                col, group, unit, freq, description, source, bars = metadata
                self.assertEqual((group, unit, freq, bars),
                                 ("panel", "Basis points", "Daily", False))
                values = align_driver(frame, col, group, index)
                pd.testing.assert_index_equal(values.index, index)
                self.assertEqual(values.tolist(), expected[col])


if __name__ == "__main__":
    unittest.main()
