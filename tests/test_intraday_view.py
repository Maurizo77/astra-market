"""Verify the actual Timeframes page without connecting to an exchange."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from intraday import INTERVALS, Window
from intraday_view import _comparison


def windows(symbol, minute):
    result = {}
    for m in INTERVALS:
        span = pd.Timedelta(minutes=m)
        dates = pd.date_range(end=minute.floor(span), periods=60, freq=span)
        bars = pd.DataFrame({"close": np.arange(60) + 100.}, index=dates)
        result[m] = Window("Test exchange", bars)
    return result


class TimeframeViewTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        self.addCleanup(st.cache_data.clear)
        today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
        prices = np.arange(280) + 100.
        daily = pd.date_range(end=today - pd.Timedelta(days=1), periods=len(prices))
        weekdays = pd.bdate_range(end=today - pd.offsets.BDay(1), periods=len(prices))
        self.bars = pd.DataFrame({"close": prices}, index=daily)
        rates = pd.DataFrame({"close": prices}, index=weekdays)
        self.enterContext(patch("market_data.fetch_daily", return_value=(self.bars, "Daily feed")))
        self.enterContext(patch("fx_rates.fetch_fx", return_value=(rates, "Daily reference")))
        self.enterContext(patch("pipeline.context_for", return_value=(pd.DataFrame(), ())))
        self.enterContext(patch("paper_view.private_mode", return_value=False))
        self.quotes = self.enterContext(patch("intraday_view.fetch_intraday", side_effect=windows))
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                     default_timeout=30)

    def test_daily_utc_end_and_stale_disagreement(self):
        minute = pd.Timestamp.now("UTC").floor("min")
        rows, _, (status, _) = _comparison(self.bars, "Daily", windows("BTC-USD", minute),
                                            True, True)
        self.assertEqual(status, "Incomplete")
        self.assertEqual(rows.iloc[-1]["Through"], minute.normalize().strftime("%d %b %H:%M"))

    @patch("history_audit.record_forecast")
    def test_daily_only_when_reference_feed(self, ledger):
        app = self.app.run()
        self.quotes.assert_not_called()
        app.button_group(key="page").set_value("Timeframes").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "All rising")
        self.assertEqual(list(app.dataframe[0].value.Interval), [*INTERVALS.values(), "Daily"])
        app.button_group(key="detail_interval").set_value("1 hour").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("1 hour · Rising" in t.value for t in app.markdown))
        self.quotes.reset_mock()
        for source in ("Forex pairs", "Metals"):
            app.selectbox[0].set_value(source).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("published daily" in t.value for t in app.info))
            self.assertEqual(list(app.dataframe[0].value.Interval), ["Daily"])
        self.quotes.assert_not_called()
        ledger.assert_not_called()

    def test_partial_feed_preserves_chart_but_withholds_alignment(self):
        def partial(symbol, minute):
            data = windows(symbol, minute)
            data[5] = Window("", None, "Rate limited")
            return data
        self.quotes.side_effect = partial
        app = self.app.run()
        app.button_group(key="page").set_value("Timeframes").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "Incomplete")
        self.assertEqual(app.dataframe[0].value.iloc[1]["Source"], "Rate limited")
        self.assertNotIn("5 minutes", app.button_group(key="detail_interval").options)

    def test_missing_previously_selected_chart_never_reuses_old_data(self):
        app = self.app.run()
        app.button_group(key="page").set_value("Timeframes").run()
        app.button_group(key="detail_interval").set_value("1 hour").run()
        def missing_hour(symbol, minute):
            data = windows(symbol, minute)
            data[60] = Window("", None, "Rate limited")
            return data
        self.quotes.side_effect = missing_hour
        app.selectbox[1].set_value("ETH-USD").run()
        self.assertFalse(app.exception)
        self.assertNotIn("1 hour", app.button_group(key="detail_interval").options)
        self.assertEqual(app.metric[0].value, "Incomplete")
