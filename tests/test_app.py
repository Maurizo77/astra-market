"""Exercise the Streamlit controls without making network calls."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from market_data import MarketDataError


APP = Path(__file__).resolve().parents[1] / "app.py"


def example_bars():
    close = 50 + np.sin(np.arange(300) / 7)
    return pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close},
        index=pd.date_range("2024-01-01", periods=len(close), name="date"),
    )


class DashboardTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        self.addCleanup(st.cache_data.clear)
        self.app = AppTest.from_file(str(APP), default_timeout=40)

    def check_dashboard(self):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertEqual(len(self.app.tabs), 3)
        self.assertEqual(self.app.download_button[0].label, "Download test results")

    @patch("market_data.fetch_daily")
    def test_markets_refresh_and_charts(self, fetch):
        fetch.return_value = example_bars(), "Test data"
        app = self.app.run()
        self.check_dashboard()
        app.selectbox[1].set_value("ETH-USD").run()
        fetch.assert_called_with("ETH-USD")
        app.selectbox[2].set_value(7).run()
        self.check_dashboard()
        self.assertTrue(any("overlap" in x.value for x in app.caption))
        app.button_group(key="view").set_value("Candles").run()
        self.check_dashboard()
        app.button_group(key="window").set_value("All").run()
        self.check_dashboard()
        self.assertEqual(fetch.call_count, 2)
        app.button[0].click().run()
        self.assertEqual(fetch.call_count, 3)

    @patch("market_data.fetch_daily", side_effect=MarketDataError("No provider."))
    def test_unavailable_feed_requires_explicit_demo(self, fetch):
        app = self.app.run()
        self.assertIn("Cannot verify", app.warning[0].value)
        self.assertFalse(app.tabs)
        app.selectbox[0].set_value("Offline demo").run()
        self.check_dashboard()
        self.assertIn("Simulated", app.warning[0].value)
        self.assertEqual(fetch.call_count, 1)

    @patch("market_data.fetch_daily")
    def test_csv_upload_and_errors(self, fetch):
        fetch.return_value = example_bars(), "Test data"
        app = self.app.run()
        app.selectbox[0].set_value("Upload CSV").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.download_button[0].label, "Get a sample CSV")
        app.file_uploader[0].upload("bad.csv", b"date,close\n2024-02-02,1", "text/csv").run()
        self.assertIn("250", app.error[0].value)
        app.file_uploader[0].clear().run()
        csv = example_bars()[["close"]].to_csv().encode()
        app.file_uploader[0].upload("example.csv", csv, "text/csv").run()
        self.check_dashboard()
        self.assertEqual(fetch.call_count, 1)
