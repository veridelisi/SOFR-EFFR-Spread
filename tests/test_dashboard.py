"""Streamlit smoke test using synthetic observations; production uses official APIs."""
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from test_pipeline import synthetic


class DashboardTests(unittest.TestCase):
    def test_all_sections(self):
        p = synthetic()
        meta = {
            "latest_observation": {c: str(p.index[-1].date()) for c in p},
            "missing_by_column": {c: 0 for c in p},
            "fred_transport": "test fixture",
        }
        snapshot = (p, p[["tga_bn", "net_bills_bn"]], p[["iorb"]], meta)
        with patch("data.fetch_data", return_value=snapshot):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "legacy_app.py"), default_timeout=60).run()
            self.assertFalse(at.exception)
            self.assertIn("SOFR − EFFR", [m.label for m in at.metric])
            for section in ("Forecast comparison", "Model estimates", "Methodology"):
                at.sidebar.radio[0].set_value(section).run(timeout=60)
                self.assertFalse(at.exception, section)
                if section == "Forecast comparison":
                    self.assertIn("Lowest test RMSE", [m.label for m in at.metric])
                if section == "Model estimates":
                    next(r for r in at.radio if r.label == "Specification").set_value(
                        "Lagged dynamic regressions").run(timeout=60)
                    self.assertFalse(at.exception)
                    self.assertIn("In-sample R²", [m.label for m in at.metric])


if __name__ == "__main__":
    unittest.main()

class CurrentDashboardTests(unittest.TestCase):
    def test_current_sections(self):
        p = synthetic()
        p["regime"] = 1
        p["net_coupon_bn"] = p.net_bills_bn
        p["coupon_settle"] = (p.index.day % 3 == 0).astype(int)
        with patch("sofr_iorb.fetch_panel", return_value=p):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
            self.assertFalse(at.exception)
            self.assertIn("SOFR − IORB", [m.label for m in at.metric])
            for section in ("Model estimates", "Detailed methodology & research history"):
                at.sidebar.radio[0].set_value(section).run(timeout=60)
                self.assertFalse(at.exception, section)
                if section == "Model estimates":
                    self.assertIn("Within-regime R²", [m.label for m in at.metric])
