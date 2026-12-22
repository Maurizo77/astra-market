from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from reports import breakdown, records


class PerformanceReports(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        self.addCleanup(st.cache_data.clear)
        day = pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
        price = np.exp(np.random.default_rng(53).normal(.001, .02, 825).cumsum()) * 100
        bars = pd.DataFrame({"close": price, "open": price}, index=pd.date_range(end=day, periods=825))
        self.enterContext(patch("market_data.fetch_daily", return_value=(bars, "Test feed")))
        self.enterContext(patch("pipeline.context_for", return_value=(pd.DataFrame(), ())))
        self.private = self.enterContext(patch("paper_view.private_mode", return_value=False))
        self.ledger = self.enterContext(patch("reports.issued_report", return_value=pd.DataFrame()))
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                    default_timeout=120)

    def test_calls_exclude_abstentions_and_partial_months(self):
        scores = pd.DataFrame(dict(outcome_date=pd.date_range("2025-01-30", periods=3),
                                   forecast_class=[1, 1, 0], actual=[0, 1, 0],
                                   call=["Higher", "Abstain", "Abstain"]))
        table = breakdown(records(scores, "Astra"), ["month"])
        self.assertEqual(table["Calls"].tolist(), [1, 0])
        self.assertEqual(table["Accuracy"].tolist(), ["50.0%", "100.0%"])
        self.assertEqual(table["Call accuracy"].tolist(), ["0.0%", "—"])

    def test_same_strategy_in_public_view_comparison_and_replay(self):
        app = self.app.run()
        app.radio[0].set_value("Auto select").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("Selected model" in item.value for item in app.markdown))
        self.assertEqual(len(app.dataframe[-1].value), 180)
        app.button_group(key="page").set_value("Reports").run()
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[2].options, ["30"])
        self.assertEqual(len(app.dataframe[0].value), 4)
        self.assertFalse(app.download_button)
        app.button_group(key="page").set_value("Paper replay").run()
        app.radio(key="replay_strategy").set_value("Auto select").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[-1].value), 90)
        self.ledger.assert_not_called()

    @patch("paper_view.account_view")
    def test_private_owner_can_view_both_reports(self, account):
        self.private.return_value = True
        app = self.app.run()
        app.button_group(key="page").set_value("Reports").run()
        self.ledger.assert_called_once()
        app.radio[0].set_value("Walk-forward test").run()
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe), 3)
        self.assertEqual(app.dataframe[-1].value.Forecasts.sum(), 180)
        self.assertEqual(app.download_button[0].label, "Download performance report")
