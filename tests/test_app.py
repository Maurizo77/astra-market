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
        self.enterContext(patch("pipeline.context_for", return_value=(pd.DataFrame(), ())))
        self.app = AppTest.from_file(str(APP), default_timeout=40)

    def check_dashboard(self):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertEqual(len(self.app.tabs), 3)
        self.assertEqual(self.app.download_button[0].label, "Download test results")

    @patch("history_audit.record_forecast")
    @patch("paper_view.private_mode", return_value=True)
    @patch("paper_view.account_view")
    @patch("market_data.fetch_daily")
    def test_private_dashboard_saves_only_online_results(self, fetch, account, private, record):
        bars = example_bars()
        bars.index = pd.date_range(end=pd.Timestamp.now("UTC").tz_localize(None).normalize()
                                   - pd.Timedelta(days=1), periods=len(bars))
        fetch.return_value = bars, "Offline fixture"
        record.return_value.summary = "Test ledger"
        record.return_value.forecasts = pd.DataFrame({"call": ["Abstain"]})
        record.return_value.changes = pd.DataFrame()
        app = self.app.run()
        app.button_group(key="page").set_value("Forecasts").run()
        self.check_dashboard()
        record.assert_called_once()
        self.assertEqual(record.call_args.args[0], "BTC-USD")
        self.assertEqual(app.download_button[1].label, "Download issued forecasts")
        app.selectbox[0].set_value("Offline demo").run()
        self.check_dashboard()
        record.assert_called_once()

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

    @patch("fx_rates.fetch_fx")
    @patch("market_data.fetch_daily")
    def test_forex_and_metals_are_forecasts_only(self, crypto, rates):
        crypto.return_value = example_bars(), "Test data"
        bars = example_bars()[["close"]]
        today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
        bars.index = pd.bdate_range(end=today - pd.offsets.BDay(1), periods=len(bars), name="date")
        bars.iloc[-1, 0] = 123.45678
        rates.return_value = bars, "Frankfurter · daily reference rate"
        app = self.app.run()

        def html():
            return " ".join(item.proto.body for item in app.get("html"))

        app.selectbox[0].set_value("Forex pairs").run()
        self.check_dashboard()
        self.assertEqual(len(app.selectbox[1].options), 11)
        self.assertIn("123.45678 USD", html())
        self.assertEqual(app.selectbox[2].options, ["1 session", "3 sessions", "7 sessions"])
        self.assertFalse(any(x.key == "view" for x in app.button_group))
        app.selectbox[1].set_value("USD-NGN").run()
        self.assertIn("123.46 NGN", html())
        self.assertTrue(any("NGN per USD" in x.value for x in app.caption))
        app.selectbox[1].set_value("USD-JPY").run()
        app.selectbox[2].set_value(7).run()
        self.assertIn("123.457 JPY", html())
        self.assertIn("After 7 sessions", html())
        self.assertEqual(rates.call_count, 3)
        app.button[0].click().run()
        self.assertEqual(rates.call_count, 4)
        rates.assert_called_with("USD-JPY")
        app.selectbox[0].set_value("Metals").run()
        rates.assert_called_with("XAU-USD")
        self.assertEqual(len(app.selectbox[1].options), 4)
        self.assertTrue(any("USD per troy ounce" in x.value for x in app.caption))
        app.selectbox[1].set_value("XAG-USD").run()
        app.selectbox[2].set_value(3).run()
        self.check_dashboard()
        self.assertIn("123.457 USD", html())
        self.assertIn("reference rate above", html())
        self.assertIn("Flat ", html())
        self.assertIn("Lower ", html())
        self.assertIn("Accuracy when calling a direction", html())
        self.assertIn("Probability quality and benchmark tests", [item.label for item in app.expander])
        self.assertIn("After 3 sessions", html())
        self.assertNotIn("closing above", html())
        self.assertEqual(crypto.call_count, 1)
        app.selectbox[0].set_value("Crypto markets").run()
        self.check_dashboard()
        self.assertIn("closing above", html())
        self.assertIn("1 day", app.selectbox[2].options)
        self.assertEqual(app.button_group(key="view").options, ["Line", "Candles"])

    @patch("fx_rates.fetch_fx", side_effect=MarketDataError("No reference rate."))
    @patch("market_data.fetch_daily")
    def test_missing_reference_does_not_show_previous_forecast(self, crypto, rates):
        crypto.return_value = example_bars(), "Test data"
        app = self.app.run()
        app.selectbox[0].set_value("Metals").run()
        rates.assert_called_once_with("XAU-USD")
        self.assertIn("No reference rate", app.warning[0].value)
        self.assertFalse(app.tabs)
        self.assertFalse(app.download_button)
        self.assertEqual(crypto.call_count, 1)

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
