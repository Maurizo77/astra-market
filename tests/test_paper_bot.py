"""Offline integration checks for the virtual worker and its SQLite transactions."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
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
        self.abstain = False
        self.now = self.enterContext(patch.object(bot, "now", side_effect=lambda: self.clock))
        self.quote = self.enterContext(patch.object(bot, "fetch_quote", side_effect=self.tick))
        self.daily = self.enterContext(patch.object(bot, "fetch_daily", side_effect=self.history))
        self.context = self.enterContext(patch.object(bot, "context_for", return_value=(pd.DataFrame(), ())))
        self.model = self.enterContext(patch.object(bot, "run_forecast", side_effect=self.forecast))
        bot.initialize(self.path)

    def tick(self, symbol):
        return Quote(symbol, self.price, "Test quote", self.clock)

    def history(self, symbol):
        yesterday = self.clock.date() - timedelta(days=1)
        return pd.DataFrame({"close": 100.0}, index=pd.date_range(end=yesterday, periods=3)), "Test daily"

    def forecast(self, bars, horizon, context, kind):
        call = "Abstain" if self.abstain else ("Higher" if self.p > .5 else "Lower")
        return SimpleNamespace(
            probability=self.p, down_probability=.99 - self.p, flat_probability=.01,
            call=call, reason="Test gate", context_used=tuple(context.columns),
        )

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
        self.context.assert_called_once_with("BTC-USD")
        self.model.assert_called_once()
        _, horizon, context, kind = self.model.call_args.args
        self.assertEqual((horizon, kind), (1, "crypto"))
        self.assertIs(context, self.context.return_value[0])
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
        self.assertEqual(state["signal_call"], "Lower")

    def test_switch_recomputes_without_changing_position_or_pause(self):
        _, before, _, _ = self.check()
        bot.request("pause", self.path)
        bot.choose_strategy(bot.AUTO, self.path)
        state, wallet, _, _ = bot.snapshot(self.path)
        self.assertEqual(wallet, before)
        self.assertEqual(state["mode"], "pause")
        self.assertEqual(state["signal_day"], "")
        self.assertIsNone(state["probability"])
        auto = self.forecast(None, 1, pd.DataFrame(), "crypto")
        auto.call = "Abstain"
        auto.latest = pd.Series(dict(selected_model="EMA", confidence=.51, confidence_n=20))
        with patch.object(bot, "automatic_forecast", return_value=auto) as predict:
            state, wallet, _, log = self.check(60)
        predict.assert_called_once()
        self.assertEqual(state["signal_call"], "Abstain")
        self.assertIn("EMA", state["signal_reason"])
        self.assertEqual(wallet.qty, before.qty)
        self.assertEqual(len(log), 1)
        bot.request("exit", self.path)
        with self.assertRaises(ValueError):
            bot.choose_strategy(bot.CLASSIC, self.path)

    def test_selection_failure_preserves_risk_exits(self):
        self.check()
        bot.choose_strategy(bot.AUTO, self.path)
        self.price = 90
        with self.assertLogs(level="ERROR"), patch.object(bot, "automatic_forecast", side_effect=RuntimeError):
            state, wallet, _, log = self.check(60)
        self.assertEqual(log.side.tolist(), ["BUY", "SELL"])
        self.assertEqual(wallet.qty, 0)
        self.assertIsNone(state["probability"])
        self.assertIn("disabled", state["error"])

    def test_issued_forecasts_use_a_separate_database_and_settle_only_once(self):
        self.check()
        self.check(bot.INTERVAL)
        self.check(86400)
        ledger = self.path.with_name("history.sqlite3")
        self.assertTrue(ledger.is_file())
        with bot.transaction(ledger) as db:
            rows = db.execute("""SELECT channel, origin, probability, call, outcome_date FROM forecasts
                                 ORDER BY origin""").fetchall()
            self.assertEqual([tuple(row) for row in rows], [
                ("paper", "2025-04-15", .70, "Higher", "2025-04-16"),
                ("paper", "2025-04-16", .70, "Higher", None),
            ])
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='wallet'").fetchone())
        with bot.transaction(self.path) as db:
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='forecasts'").fetchone())

    def test_upgrade_preserves_position_and_rechecks_pre_gate_signal(self):
        _, before, history, trades = self.check()
        bot.request("pause", self.path)
        # Recreate the legacy layout with a cached probability but no decision.
        with bot.transaction(self.path, write=True) as db:
            db.execute("ALTER TABLE wallet DROP COLUMN signal_call")
            db.execute("ALTER TABLE wallet DROP COLUMN signal_reason")
        bot.initialize(self.path)
        bot.initialize(self.path)
        state, account, marks, log = bot.snapshot(self.path)
        self.assertEqual(account, before)
        self.assertEqual(state["mode"], "pause")
        self.assertEqual(state["signal_call"], "")
        pd.testing.assert_frame_equal(marks, history)
        pd.testing.assert_frame_equal(log, trades)
        self.abstain = True
        state, wallet, _, log = self.check(1)
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(state["signal_call"], "Abstain")
        self.assertEqual(wallet.qty, before.qty)
        self.assertEqual(len(log), 1)

    def test_abstention_blocks_even_a_high_estimate_and_survives_restart(self):
        self.abstain = True
        self.check()
        bot.initialize(self.path)
        self.abstain = False
        state, account, history, log = self.check(bot.INTERVAL)
        self.assertEqual(state["signal_call"], "Abstain")
        self.assertIn("Price features only", state["signal_reason"])
        self.assertEqual(history.reason.tolist(), ["Model abstained", "Model abstained"])
        self.assertEqual(account.cash, 1000)
        self.assertTrue(log.empty)
        self.model.assert_called_once()
        self.assertEqual(self.check(86400)[-1].side.tolist(), ["BUY"])

    def test_abstention_blocks_forecast_exit_but_retains_price_stop(self):
        self.check()
        self.abstain, self.p = True, .30
        state, account, marks, log = self.check(86400)
        self.assertEqual(state["signal_call"], "Abstain")
        self.assertGreater(account.qty, 0)
        self.assertEqual(marks.reason.iloc[-1], "Holding position")
        self.assertEqual(log.side.tolist(), ["BUY"])
        self.price = 96.0
        _, account, _, log = self.check(bot.INTERVAL)
        self.assertEqual(account.qty, 0)
        self.assertEqual(log.reason.iloc[-1], "Stop loss")

    def test_manual_exit_can_override_abstention(self):
        self.check()
        self.abstain, self.p = True, .30
        self.check(86400)
        bot.request("exit", self.path)
        state, wallet, _, log = self.check(1)
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(state["mode"], "pause")
        self.assertEqual(wallet.qty, 0)
        self.assertEqual(log.reason.tolist(), ["Forecast entry", "Manual exit"])

    def test_ledger_failure_is_visible_and_keeps_safety_exits_active(self):
        self.check()
        self.price = 107
        with patch.object(bot, "record_forecast", side_effect=sqlite3.OperationalError("read only")):
            state, wallet, _, log = self.check(86400)
        self.assertIn("History could not be saved", state["signal_reason"])
        self.assertEqual(log.reason.iloc[-1], "Take profit")
        self.assertEqual(wallet.qty, 0)

    def test_incomplete_crypto_candles_cannot_trigger_buys(self):
        bars, name = self.history(bot.SYMBOL)
        self.daily.side_effect = None
        for invalid in [bars.drop(bars.index[1]), bars.shift(periods=1, freq="h")]:
            self.daily.return_value = invalid, name
            state, account, _, log = self.check(bot.INTERVAL)
            self.assertTrue(state["error"])
            self.assertEqual(account.qty, 0)
            self.assertTrue(log.empty)
        self.context.assert_not_called()
        self.model.assert_not_called()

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
