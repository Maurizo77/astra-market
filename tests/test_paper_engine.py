"""No network or wall clock is needed to exercise the virtual account."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
import unittest

from paper_engine import Account, Rules, step


T0 = datetime(2026, 11, 1, 12, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
FREE = Rules(fee=0.0, slippage=0.0)


class PaperEngineTests(unittest.TestCase):
    def test_fees_slippage_and_accounting(self):
        start = Account()
        bought, entry, _ = step(start, T0, 100, 0.55)
        self.assertEqual(start, Account())
        self.assertEqual(bought.cash, 800)
        self.assertEqual(entry.side, "BUY")
        self.assertAlmostEqual(entry.price, 100.05)
        self.assertAlmostEqual(entry.qty, 200 / 1.001 / 100.05)
        self.assertAlmostEqual(entry.fee, 200 / 1.001 * 0.001)
        self.assertAlmostEqual(bought.cost, 200)
        self.assertAlmostEqual(bought.equity, 1000 + bought.unrealized)
        self.assertLess(bought.unrealized, 0)
        sold, exit_trade, _ = step(bought, T0 + HOUR, 102, 0.45)
        self.assertEqual(exit_trade.side, "SELL")
        self.assertEqual(exit_trade.reason, "Forecast exit")
        self.assertAlmostEqual(exit_trade.price, 102 * 0.9995)
        expected = entry.qty * 102 * 0.9995 * 0.999 - 200
        self.assertAlmostEqual(exit_trade.pnl, expected)
        self.assertAlmostEqual(sold.realized, expected)
        self.assertAlmostEqual(sold.equity, 1000 + expected)
        self.assertAlmostEqual(sold.fees, entry.fee + exit_trade.fee)
        self.assertEqual((sold.qty, sold.entry, sold.cost, sold.unrealized), (0, 0, 0, 0))
        with self.assertRaises(FrozenInstanceError):
            bought.cash = 0
        with self.assertRaises(FrozenInstanceError):
            entry.side = "SELL"

    def test_full_allocation_includes_fee_and_never_borrows(self):
        rules = Rules(allocation=1)
        held, trade, _ = step(Account(), T0, 40000, 0.9, rules)
        self.assertEqual(held.cash, 0)
        self.assertAlmostEqual(trade.price * trade.qty + trade.fee, 1000)
        again, repeat, _ = step(held, T0 + DAY, 40000, 0.9, rules)
        self.assertIsNone(repeat)
        self.assertEqual(again.qty, held.qty)

    def test_idle_signal_paused_and_force_exit_never_buy(self):
        for signal, controls in [(0.54, {}), (None, {}), (1, {"allow_entry": False}),
                                 (1, {"force_exit": True})]:
            flat, trade, reason = step(Account(), T0, 100, signal, **controls)
            self.assertIsNone(trade)
            self.assertTrue(reason)
            self.assertEqual(flat.equity, 1000)
            self.assertEqual(flat.last_time, T0.isoformat())

    def test_stop_target_and_force_exit_when_paused(self):
        held, _, _ = step(Account(), T0, 100, 0.9, FREE)
        for price, force, reason in [(97, False, "Stop loss"), (106, False, "Take profit"),
                                     (101, True, "Manual exit")]:
            flat, trade, _ = step(held, T0 + HOUR, price, None, FREE,
                                  allow_entry=False, force_exit=force)
            self.assertEqual(trade.reason, reason)
            self.assertEqual(flat.realized, 2 * (price - 100))
            self.assertEqual(flat.qty, 0.0)
        _, trade, _ = step(held, T0 + HOUR, 100, 0.20, FREE, allow_entry=False)
        self.assertEqual(trade.side, "SELL")

    def test_cooldown_blocks_repeat_entry_until_next_day(self):
        held, _, _ = step(Account(), T0, 100, 0.9, FREE)
        flat, _, _ = step(held, T0 + HOUR, 110, 0.9, FREE)
        idle, trade, _ = step(flat, T0 + 2 * HOUR, 100, 0.9, FREE)
        self.assertIsNone(trade)
        self.assertFalse(idle.locked)
        next_day, trade, _ = step(idle, T0 + DAY, 100, 0.9, FREE)
        self.assertEqual(trade.side, "BUY")
        self.assertEqual(next_day.day_open, 1020)

    def test_midnight_gap_uses_last_known_mark_and_actual_quote(self):
        held, _, _ = step(Account(), T0, 100, 0.9, FREE)
        held, _, _ = step(held, T0 + HOUR, 105, None, FREE)
        flat, trade, _ = step(held, T0 + DAY, 80, None, FREE)
        self.assertEqual(flat.day_open, 1010)
        self.assertEqual(trade.price, 80)
        self.assertEqual(trade.reason, "Daily loss limit")
        self.assertTrue(flat.locked)
        self.assertEqual(flat.cash, 960)
        idle, trade, _ = step(flat, T0 + DAY + HOUR, 101, 0.99, FREE)
        self.assertTrue(idle.locked)
        self.assertIsNone(trade)
        reopened, trade, _ = step(idle, T0 + 2 * DAY, 101, 0.99, FREE)
        self.assertFalse(reopened.locked)
        self.assertEqual(trade.side, "BUY")

    def test_exit_costs_cross_daily_limit(self):
        rules = Rules(allocation=1, fee=0.001, slippage=0, daily_loss=0.01)
        held, _, _ = step(Account(), T0, 100, 0.9, rules)
        self.assertGreater(held.qty * 99.15, 990)
        flat, trade, _ = step(held, T0 + HOUR, 99.15, 0.1, rules)
        self.assertEqual(trade.reason, "Forecast exit")
        self.assertLess(flat.cash, 990)
        self.assertTrue(flat.locked)

    def test_costly_entry_cannot_immediately_breach_loss_limit(self):
        flat, trade, _ = step(Account(), T0, 100, 0.9, Rules(daily_loss=0.00001))
        self.assertIsNone(trade)
        self.assertEqual(flat.cash, 1000)

    def test_quotes_must_advance_in_utc(self):
        marked, _, _ = step(Account(), T0, 100, 0.5)
        for timestamp in [T0, T0 - HOUR, T0.replace(tzinfo=None),
                          (T0 + HOUR).astimezone(timezone(HOUR)), "invalid"]:
            with self.assertRaises(ValueError):
                step(marked, timestamp, 100, 0.9)

    def test_invalid_numbers_and_settings(self):
        for value in [0, -1, float("inf"), float("nan"), True, "100", None]:
            with self.assertRaises(ValueError):
                step(Account(), T0, value, 0.5)
        for value in [-0.1, 1.1, float("nan"), False, "0.5"]:
            with self.assertRaises(ValueError):
                step(Account(), T0, 100, value)
        for key, value in [("buy", 0.45), ("sell", 1), ("fee", -0.1), ("slippage", 1),
                           ("allocation", 1.1), ("stop_loss", 0), ("take_profit", -1),
                           ("daily_loss", float("nan"))]:
            with self.assertRaises(ValueError):
                replace(FREE, **{key: value})
        with self.assertRaises(ValueError):
            Account(cash=-100)
        with self.assertRaises(ValueError):
            Account(qty=1)
