"""Exercise both Streamlit surfaces without touching the user's wallet file."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import paper_bot
import paper_view
from spot import Quote


class PaperViewTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                    default_timeout=35)
        self.context = self.enterContext(patch("pipeline.context_for", return_value=(pd.DataFrame(), ())))
        st.cache_data.clear()
        self.addCleanup(st.cache_data.clear)

    def test_private_requires_launch_flag_and_loopback(self):
        with patch.dict(os.environ, ASTRA_LOCAL_PAPER="1"), patch.object(st, "get_option") as option:
            option.return_value = "0.0.0.0"
            self.assertFalse(paper_view.private_mode())
            option.return_value = "127.0.0.1"
            self.assertTrue(paper_view.private_mode())
            del os.environ["ASTRA_LOCAL_PAPER"]
            self.assertFalse(paper_view.private_mode())

    @patch.dict(os.environ, ASTRA_LOCAL_PAPER="")
    @patch("paper_bot.snapshot", side_effect=AssertionError("Private account read from public app"))
    @patch("history_audit.record_forecast", side_effect=AssertionError("Saving a public forecast"))
    @patch("market_data.fetch_daily")
    def test_public_replay_keeps_wallet_private(self, fetch, record, snapshot):
        close = np.exp(np.random.default_rng(3).normal(0, .02, 540).cumsum()) * 120
        yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
        fetch.return_value = pd.DataFrame(
            {"open": close, "close": close}, index=pd.date_range(end=yesterday, periods=540)
        ), "Test feed"
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertNotIn("Paper account", app.button_group(key="page").options)
        app.button_group(key="page").set_value("Paper replay").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.slider), 6)
        self.assertEqual(len(app.tabs), 2)
        self.assertEqual(len(app.dataframe[-1].value), 90)
        self.assertTrue(any("abstained" in caption.value.lower() for caption in app.caption))
        app.selectbox[1].set_value(180).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[-1].value), 180)
        snapshot.assert_not_called()
        record.assert_not_called()

    @patch("paper_view.private_mode", return_value=True)
    def test_laptop_paper_controls(self, private):
        folder = self.enterContext(TemporaryDirectory())
        db = Path(folder) / "paper.sqlite3"
        paper_bot.initialize(db)
        read, control = paper_bot.snapshot, paper_bot.request
        self.enterContext(patch.object(paper_bot, "snapshot", side_effect=lambda: read(db)))
        self.enterContext(patch.object(paper_bot, "request", side_effect=lambda action: control(action, db)))
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertTrue(app.button[2].disabled)
        current = datetime.now(timezone.utc).replace(hour=7, minute=30, second=0)
        with patch.object(paper_bot, "_signal", return_value=(.65, "Feed", "Higher", "Test gate")):
            for i in range(2):
                stamp = current + timedelta(minutes=6*i)
                with patch.object(paper_bot, "now", return_value=stamp), patch.object(
                    paper_bot, "fetch_quote", return_value=Quote("BTC-USD", 99+i, "Feed", stamp)
                ):
                    paper_bot.cycle(db)
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Higher · Test gate" in caption.value for caption in app.caption))
        self.assertFalse(app.button[2].disabled)
        self.assertEqual(len(app.dataframe[0].value), 1)
        app.button[1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(read(db)[0]["mode"], "pause")
        app.button[2].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(read(db)[0]["mode"], "exit")
