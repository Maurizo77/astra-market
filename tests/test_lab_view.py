"""Exercise Model lab without any live market connections or account actions."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from lab_models import BOOSTERS, LIGHT, SENTIMENT
from model_lab import REGIME, STACKED


class LabDashboardTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        self.addCleanup(st.cache_data.clear)
        dates = pd.date_range(end=pd.Timestamp.now("UTC").tz_localize(None).normalize()
                              - pd.Timedelta(days=1), periods=820, name="date")
        close = 100 * np.exp(np.cumsum(np.random.default_rng(9).normal(.001, .018, len(dates))))
        self.bars = pd.DataFrame({"close": close, "open": close}, index=dates)
        self.enterContext(patch("market_data.fetch_daily", return_value=(self.bars, "Offline bars")))
        self.enterContext(patch("pipeline.context_for", return_value=(pd.DataFrame(), ())))
        self.enterContext(patch("paper_view.private_mode", return_value=False))
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                     default_timeout=120)

    @patch("history_audit.record_forecast")
    @patch("lab_view.fetch_crypto_sentiment")
    def test_opt_in_comparison(self, sentiment, ledger):
        sentiment.return_value = pd.Series(np.sin(np.arange(len(self.bars))/9), index=self.bars.index)
        app = self.app.run()
        app.button_group(key="page").set_value("Model lab").run()
        self.assertFalse(app.exception)
        sentiment.assert_not_called()
        app.button(key="run_lab").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.download_button[0].label, "Download comparison")
        models = set(app.dataframe[0].value["Model"])
        self.assertTrue({*LIGHT, *BOOSTERS, SENTIMENT, REGIME, STACKED}.issubset(models))
        self.assertIn("ECE", app.dataframe[0].value)
        self.assertIn("Net P&L (USD)", app.dataframe[1].value)
        self.assertIn("Two-sided p", app.dataframe[3].value)
        self.assertEqual(app.download_button[1].label, "Download dated audit")
        self.assertEqual(app.dataframe[2].value.shape[0], len(models))
        self.assertTrue(any("Alternative.me" in text.value for text in app.caption))
        app.selectbox[2].set_value(7).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.download_button)
        ledger.assert_not_called()

    @patch("lab_view._sentiment", side_effect=ValueError("Offline"))
    @patch("lab_view._fit")
    def test_missing_inputs_leave_public_forecast_available(self, train, sentiment):
        from lab_models import fit_candidates
        def limited(bars, dates, horizon, scores, models):
            if models != LIGHT:
                raise ImportError("Optional packages missing")
            return fit_candidates(bars, horizon, dates, ("EMA",))[0]
        train.side_effect = limited
        app = self.app.run()
        app.button_group(key="page").set_value("Model lab").run()
        with self.assertLogs(level="ERROR"):
            app.button(key="run_lab").click().run()
        self.assertFalse(app.exception)
        self.assertIn("without boosting", app.warning[0].value)
        self.assertIn("sentiment", app.info[0].value)
        app.button_group(key="page").set_value("Forecasts").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.download_button[0].label, "Download test results")
