from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from audit_worker import check_outcomes, issued_report, pending_symbols, settle_prices
from history_audit import record_forecast


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.db = Path(self.enterContext(TemporaryDirectory())) / "test.db"
        self.bars = pd.DataFrame({"close": [100, 99, 103, 100, 98, 104]},
                                 index=pd.date_range("2024-01-08", periods=6))
        self.result = SimpleNamespace(probability=.62, flat_probability=.02,
                                      down_probability=.36, call="Higher",
                                      latest={"selected_model": "EMA", "excluded_models": "LSTM",
                                              "confidence": .59, "confidence_n": 14})

    def issue(self, horizon=1, day="2024-01-11"):
        return record_forecast("BTC-USD", "Test", self.bars.iloc[:3], horizon,
                               self.result, path=self.db, channel="auto", now=day)

    def test_move_and_interval_are_frozen_and_scored_on_both_surfaces(self):
        self.result.call = "Abstain"
        self.result.latest.update(expected_move=np.float32(.023), expected_return=-.005,
                                  return_p10=100/103 - 1, return_p90=.005, probability_gap=.26,
                                  move_n=np.int64(51), uncertainty="High", trend_state="Falling",
                                  regime="Normal")
        pending = self.issue().forecasts.iloc[0]
        for key in ("realized_return", "absolute_move_error", "in_range"):
            self.assertTrue(pd.isna(pending[key]))
        self.issue(3)
        self.result.latest.update(expected_move=.15, return_p90=.99, uncertainty="Lower")
        self.assertIn("preserved", self.issue(day="2024-01-11T12:00Z").summary)
        settle_prices(self.db, "BTC-USD", "Test", self.bars, "2024-01-14")
        rows = issued_report(self.db).sort_values("horizon")
        self.assertEqual(rows.in_range.tolist(), [True, False])
        self.assertTrue(rows.call_correct.isna().all())
        self.assertEqual(rows.move_n.tolist(), [51, 51])
        self.assertEqual(rows.uncertainty.tolist(), ["High", "High"])
        self.assertEqual(rows.trend_state.tolist(), ["Falling", "Falling"])
        self.assertEqual(rows.regime.tolist(), ["Normal", "Normal"])
        self.assertEqual(rows.probability_gap.tolist(), [.26, .26])
        self.assertEqual(rows.expected_return.tolist(), [-.005, -.005])
        saved = record_forecast("BTC-USD", "Test", self.bars, 1, self.result, path=self.db,
                                channel="auto", now="2024-01-14T12:00Z").forecasts.iloc[-1]
        for row in (rows.iloc[0], saved):
            self.assertAlmostEqual(row.expected_move, .023)
            self.assertAlmostEqual(row.realized_return, -3/103)
            self.assertAlmostEqual(row.absolute_move_error, abs(3/103 - .023))
            self.assertTrue(row.in_range)

    def test_upgrade_retains_original_forecast_without_backfilling_estimates(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("""CREATE TABLE forecasts (
                symbol TEXT, channel TEXT, horizon INTEGER, origin TEXT, issued_utc TEXT,
                provider TEXT, reference REAL, probability REAL, flat_probability REAL,
                down_probability REAL, call TEXT, reason TEXT, context_used TEXT,
                outcome_date TEXT, outcome_close REAL, resolved_utc TEXT,
                PRIMARY KEY (symbol, channel, horizon, origin))""")
            db.execute("""INSERT INTO forecasts VALUES (
                'BTC-USD','auto',1,'2024-01-10','2024-01-11T00:00:00+00:00',
                'Test',103,.62,.02,.36,'Higher','','',NULL,NULL,NULL)""")
        self.result.latest.update(expected_move=.01, return_p10=-.1, return_p90=.1)
        self.assertIn("preserved", self.issue(day="2024-01-11T12:00Z").summary)
        settle_prices(self.db, "BTC-USD", "Test", self.bars, "2024-01-14")
        row = issued_report(self.db).iloc[0]
        self.assertAlmostEqual(row.realized_return, -3/103)
        for name in ("expected_move", "absolute_move_error", "in_range", "regime", "move_n"):
            self.assertTrue(pd.isna(row[name]))

    def test_null_estimates_remain_unknown_and_bad_bounds_are_rejected(self):
        self.result.latest.update(expected_move=pd.NA, return_p10=.02, return_p90=-.02)
        with self.assertRaises(ValueError):
            self.issue()
        self.result.latest.update(return_p10=np.nan, move_n=pd.NA)
        self.issue()
        settle_prices(self.db, "BTC-USD", "Test", self.bars, "2024-01-14")
        row = issued_report(self.db).iloc[0]
        self.assertTrue(pd.isna(row.absolute_move_error))
        self.assertTrue(pd.isna(row.in_range))

    def test_no_backfill_pending_then_settled(self):
        self.assertEqual(pending_symbols(self.db), [])
        self.assertTrue(issued_report(self.db).empty)
        self.issue()
        self.issue(3)
        self.assertEqual(pending_symbols(self.db, "2024-01-11"), [])
        self.assertEqual(pending_symbols(self.db, "2024-01-12"), ["BTC-USD"])
        self.assertTrue(issued_report(self.db).correct.isna().all())
        settle_prices(self.db, "BTC-USD", "Other", self.bars, "2024-01-14")
        self.assertTrue(issued_report(self.db).actual.isna().all())
        stop = Event()
        with patch("audit_worker.fetch_daily", return_value=(self.bars, "Test")) as fetch:
            check_outcomes(stop, self.db)
            check_outcomes(stop, self.db)
            fetch.assert_called_once_with("BTC-USD")
        revised = self.bars.copy()
        revised.iloc[-1, 0] = 20
        settle_prices(self.db, "BTC-USD", "Test", revised)
        rows = issued_report(self.db).sort_values("horizon")
        self.assertEqual(rows.actual.tolist(), ["Lower", "Higher"])
        self.assertEqual(rows.correct.tolist(), [False, True])
        self.assertEqual(rows.call_correct.tolist(), [False, True])
        self.assertEqual(rows.selected_model.tolist(), ["EMA", "EMA"])
        self.assertEqual(rows.confidence_n.tolist(), [14, 14])
        self.assertEqual(pending_symbols(self.db), [])

    def test_abstentions_and_missing_days(self):
        self.issue(day="2024-01-12")
        self.assertTrue(issued_report(self.db).empty)
        self.result.call = "Abstain"
        self.issue()
        with self.assertRaises(ValueError):
            settle_prices(self.db, "BTC-USD", "Test", self.bars.drop(self.bars.index[3]))
        self.assertTrue(issued_report(self.db).actual.isna().all())
        settle_prices(self.db, "BTC-USD", "Test", self.bars)
        row = issued_report(self.db).iloc[0]
        self.assertTrue(pd.isna(row.call_correct))
        self.assertFalse(row.correct)
