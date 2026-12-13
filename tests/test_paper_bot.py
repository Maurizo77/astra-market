"""Offline integration checks for the virtual worker and its SQLite transactions."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

import paper_bot as bot
from spot import Quote, QuoteError


class PaperBotTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "test.sqlite3"
        self.clock = datetime(2025, 4, 16, 12, tzinfo=timezone.utc)
        self.price = 100.0
        self.p = 0.70
        self.now = self.enterContext(patch.object(bot, "now", side_effect=lambda: self.clock))
        self.quote = self.enterContext(patch.object(bot, "fetch_quote", side_effect=self.tick))
        self.daily = self.enterContext(patch.object(bot, "fetch_daily", side_effect=self.history))
        self.model = self.enterContext(patch.object(
            bot, "run_forecast", side_effect=lambda *_: SimpleNamespace(probability=self.p)
        ))
        bot.initialize(self.path)

    def tick(self, symbol):
        return Quote(symbol, self.price, "Test quote", self.clock)

    def history(self, symbol):
        yesterday = self.clock.date() - timedelta(days=1)
        return pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex([yesterday])), "Test daily"

    def check(self, seconds=0):
        self.clock += timedelta(seconds=seconds)
        bot.cycle(self.path)
        return bot.snapshot(self.path)

    def test_auto_uses_one_forecast_per_day_and_persists_fills(self):
        state, wallet, history, log = self.check()
        self.assertEqual(state["mode"], "auto")
        self.assertEqual(state["signal_day"], "2025-04-16")
        self.assertEqual(history.provider.tolist(), ["Test quote"])
        self.assertEqual(log.side.tolist(), ["BUY"])
        self.assertEqual(wallet.cash, 800.0)
        self.p = 0.30
        self.check(bot.INTERVAL)
        self.daily.assert_called_once_with("BTC-USD")
        self.model.assert_called_once()
        self.price = 102.0
        self.check(86400)
        bot.initialize(self.path)
        state, wallet, history, log = bot.snapshot(self.path)
        self.assertEqual(history.probability.tolist(), [0.70, 0.70, 0.30])
        self.assertEqual(log.side.tolist(), ["BUY", "SELL"])
        self.assertEqual(log.reason.iloc[-1], "Forecast exit")
        self.assertAlmostEqual(wallet.fees, log.fee.sum())
        self.assertAlmostEqual(wallet.equity, 1000 + log.pnl.sum())
        self.assertEqual(state["signal_day"], "2025-04-17")

    def test_pause_survives_restart_and_still_allows_risk_exits(self):
        bot.request("pause", self.path)
        bot.initialize(self.path)
        state, wallet, _, log = self.check()
        self.assertEqual(state["mode"], "pause")
        self.assertEqual(wallet.equity, 1000)
        self.assertTrue(log.empty)
        bot.request("auto", self.path)
        self.check(1)
        bot.request("pause", self.path)
        self.price = 107.0
        state, wallet, _, log = self.check(1)
        self.assertEqual(log.reason.iloc[-1], "Take profit")
        self.assertEqual(wallet.qty, 0.0)
        self.assertEqual(state["mode"], "pause")

    def test_stale_daily_data_blocks_entries_but_outage_allows_stops(self):
        stale = self.history(bot.SYMBOL)
        stale[0].index -= pd.Timedelta(days=1)
        self.daily.side_effect = None
        self.daily.return_value = stale
        state, wallet, _, log = self.check()
        self.assertTrue(state["error"])
        self.assertTrue(log.empty)
        self.assertEqual(wallet.qty, 0.0)
        self.model.assert_not_called()
        self.daily.side_effect = self.history
        self.check(bot.INTERVAL)
        self.daily.side_effect = bot.MarketDataError("Offline")
        self.price = 96.0
        state, wallet, history, log = self.check(86400)
        self.assertTrue(state["error"])
        self.assertTrue(pd.isna(history.probability.iloc[-1]))
        self.assertEqual(log.reason.iloc[-1], "Stop loss")
        self.assertEqual(wallet.qty, 0.0)

    def test_duplicate_older_and_prior_day_quotes_cannot_move_account(self):
        _, first, _, _ = self.check()
        initial = self.clock
        for offset in (0, -1, -86400):
            with self.subTest(offset=offset):
                self.quote.side_effect = None
                self.quote.return_value = Quote(
                    bot.SYMBOL, 50.0, "Duplicate", initial + timedelta(seconds=offset)
                )
                bot.request("check", self.path)
                state, wallet, history, log = self.check(1)
                self.assertTrue(state["error"])
                self.assertEqual(first, wallet)
                self.assertEqual(len(history), 1)
                self.assertEqual(log.side.tolist(), ["BUY"])

    def test_first_quote_before_utc_midnight_is_stale_even_if_recent(self):
        self.clock = self.clock.replace(hour=0, second=5)
        self.quote.side_effect = None
        self.quote.return_value = Quote(
            bot.SYMBOL, 100.0, "Yesterday", self.clock - timedelta(seconds=10)
        )
        state, wallet, history, log = self.check()
        self.assertTrue(state["error"])
        self.assertTrue(history.empty)
        self.assertTrue(log.empty)
        self.assertEqual(wallet.equity, 1000)

    def test_midnight_during_check_discards_yesterdays_signal(self):
        self.clock = self.clock.replace(hour=23, minute=59, second=59)

        def crossed_midnight(symbol):
            self.clock += timedelta(seconds=2)
            return self.tick(symbol)

        self.quote.side_effect = crossed_midnight
        state, wallet, _, log = self.check()
        self.assertTrue(state["error"])
        self.assertTrue(log.empty)
        self.assertEqual(wallet.qty, 0.0)
        self.assertNotEqual(state["signal_day"], self.clock.date().isoformat())
        self.quote.side_effect = self.tick
        state, _, _, log = self.check(bot.INTERVAL)
        self.assertEqual(log.side.tolist(), ["BUY"])
        self.assertEqual(state["signal_day"], "2025-04-17")
        self.assertEqual(self.model.call_count, 2)

    def test_manual_exit_waits_for_fresh_quote_then_pauses(self):
        self.check()
        bot.request("exit", self.path)
        self.quote.side_effect = QuoteError("No price")
        state, wallet, _, log = self.check(1)
        self.assertEqual(state["mode"], "exit")
        self.assertGreater(wallet.qty, 0)
        self.assertEqual(log.side.tolist(), ["BUY"])
        with self.assertRaises(ValueError):
            bot.request("auto", self.path)
        bot.request("check", self.path)
        self.quote.side_effect = self.tick
        state, wallet, _, log = self.check(1)
        self.assertEqual(state["mode"], "pause")
        self.assertEqual(wallet.qty, 0)
        self.assertEqual(log.reason.iloc[-1], "Manual exit")
        self.assertFalse(state["error"])

    def test_controls_invalidate_a_decision_while_fetching(self):
        def pause_before_return(symbol):
            bot.request("pause", self.path)
            return self.tick(symbol)

        self.quote.side_effect = pause_before_return
        state, wallet, history, log = self.check()
        self.assertEqual(state["mode"], "pause")
        self.assertTrue(history.empty)
        self.assertTrue(log.empty)
        self.assertEqual(wallet.equity, 1000)
        self.quote.side_effect = self.tick
        _, _, history, log = self.check(1)
        self.assertEqual(len(history), 1)
        self.assertTrue(log.empty)

    def test_second_worker_cannot_claim_a_pending_or_completed_check(self):
        def competing_check(symbol):
            # Use a separate SQLite connection while the first quote is in flight.
            self.quote.side_effect = self.tick
            bot.cycle(self.path)
            return self.tick(symbol)

        self.quote.side_effect = competing_check
        self.check()
        _, _, history, log = self.check(1)
        self.quote.assert_called_once_with("BTC-USD")
        self.assertEqual(len(history), 1)
        self.assertEqual(log.side.tolist(), ["BUY"])

    def test_expired_check_cannot_overwrite_a_more_recent_fill(self):
        def delayed_check(symbol):
            old = self.tick(symbol)
            self.quote.side_effect = self.tick
            self.price = 105.0
            self.check(100)
            return old

        self.quote.side_effect = delayed_check
        _, wallet, history, log = self.check()
        self.assertEqual(history.price.tolist(), [105.0])
        self.assertEqual(wallet.last_price, 105.0)
        self.assertEqual(log.side.tolist(), ["BUY"])
