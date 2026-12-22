from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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
        record_forecast("BTC-USD", "Test", self.bars.iloc[:3], horizon,
                        self.result, path=self.db, channel="auto", now=day)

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
