import unittest

import numpy as np
import pandas as pd

from forecast import run_forecast
from paper_engine import Rules
from paper_replay import replay


class PaperReplayTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2025-01-01", periods=5)
        self.bars = pd.DataFrame({"open": 100.0, "close": 100.0}, index=self.dates)
        self.probs = pd.Series([0.50, 0.95, 0.10, 0.50], index=self.dates[:-1])

    def test_only_previous_days_signal_reaches_open(self):
        self.bars.loc[self.dates[2], "open"] = 101.0
        self.bars.loc[self.dates[3], "open"] = 102.0
        account, history, log = replay(self.bars, self.probs, days=4)
        self.assertEqual(log.side.tolist(), ["BUY", "SELL"])
        self.assertEqual(pd.to_datetime(log.time, utc=True).tolist(),
                         self.dates[2:4].tz_localize("UTC").tolist())
        self.assertAlmostEqual(log.price.iloc[0], 101 * (1 + Rules().slippage))
        self.assertAlmostEqual(log.price.iloc[1], 102 * (1 - Rules().slippage))
        self.assertAlmostEqual(account.cash, 1000 + log.pnl.sum())
        self.assertAlmostEqual(account.fees, log.fee.sum())
        self.assertEqual(history.probability.tolist(), self.probs.tolist())
        self.assertEqual(history.equity.iloc[-1], account.equity)
        self.assertEqual(list(history), [
            "time", "price", "equity", "cash", "qty", "probability", "benchmark", "reason",
        ])

    def test_ignores_intraday_extremes_but_allows_close_risk_exit(self):
        bars = self.bars.assign(high=200.0, low=1.0)
        bars.loc[self.dates[3], "close"] = 108.0
        account, history, log = replay(bars, self.probs * 0 + 0.9, days=3)
        self.assertEqual(log.side.tolist(), ["BUY", "SELL", "BUY"])
        self.assertEqual(pd.Timestamp(log.time.iloc[1]), pd.Timestamp("2025-01-04T23:59:59Z"))
        self.assertEqual(history.reason.iloc[1], log.reason.iloc[1])
        self.assertGreater(account.qty, 0)
        self.assertAlmostEqual(account.equity, account.cash + account.qty * 100)

    def test_abstentions_are_shifted_to_the_next_open_and_keep_exits_active(self):
        calls = pd.Series(["Abstain", "Higher", "Abstain", "Abstain"], index=self.dates[:-1])
        probabilities = pd.Series([.88, .83, .20, .10], index=self.dates[:-1])
        self.bars.loc[self.dates[-1], "close"] = 108.
        account, marks, log = replay(self.bars, probabilities, 4, calls=calls)
        self.assertEqual(log.reason.tolist(), ["Forecast entry", "Take profit"])
        self.assertEqual(marks.reason.tolist(), [
            "Model abstained", "Forecast entry", "Holding position", "Take profit",
        ])
        self.assertEqual(pd.to_datetime(log.time.iloc[0]), self.dates[2].tz_localize("UTC"))
        self.assertEqual(account.qty, 0.)

    def test_missing_or_invalid_calls_cannot_be_treated_as_trades(self):
        calls = pd.Series("Higher", index=self.dates[:-1])
        for bad in (calls.shift(-1), calls.iloc[:-1], calls.replace("Higher", "Maybe"),
                    pd.concat([calls, calls.tail(1)])):
            with self.assertRaises(ValueError):
                replay(self.bars, self.probs, 4, calls=bad)

    def test_empty_ledger_and_comparable_buy_and_hold(self):
        self.bars.loc[self.dates[-2], "open"] = 80.0
        self.bars.loc[self.dates[-1], "close"] = 120.0
        rules = Rules(fee=0.002, slippage=0.001)
        account, history, log = replay(self.bars, self.probs * 0, days=2, rules=rules)
        self.assertTrue(log.empty)
        self.assertEqual(list(log), ["time", "side", "price", "qty", "fee", "pnl", "reason"])
        self.assertEqual(account.equity, 1000)
        self.assertTrue((history.equity == 1000).all())
        self.assertAlmostEqual(history.benchmark.iloc[-1], 1000 / (80 * 1.001 * 1.002) * 120)

    def test_invalid_or_missing_inputs_never_create_fills(self):
        for bars, probs in [
            (self.bars.drop(self.dates[1]), self.probs),
            (self.bars.iloc[::-1], self.probs),
            (self.bars.drop(columns="open"), self.probs),
            (self.bars.assign(open=0), self.probs),
            (self.bars.assign(close=np.inf), self.probs),
            (self.bars, self.probs.iloc[:-1]),
            (self.bars, self.probs.shift(-1)),
            (self.bars, self.probs + 1),
            (self.bars, pd.concat([self.probs, self.probs.tail(1)])),
            (self.bars, self.probs.rename(index=lambda date: date + pd.Timedelta(hours=1))),
        ]:
            with self.subTest(shape=bars.shape), self.assertRaises(ValueError):
                replay(bars, probs, days=3)
        for length in [0, -1, 5, True, 1.0]:
            with self.subTest(length=length), self.assertRaises(ValueError):
                replay(self.bars, self.probs, days=length)

    def test_real_model_outputs_and_forward_only_marks(self):
        prices = 100 + 3 * np.sin(np.arange(500) / 7)
        bars = pd.DataFrame(
            {"open": prices + 0.1, "close": prices},
            index=pd.date_range("2023-01-01", periods=500),
        )
        scores = run_forecast(bars, 1, kind="crypto").predictions
        probs = scores.probability
        for length in (30, 90, 180):
            with self.subTest(days=length):
                _, history, _ = replay(bars, probs, length, calls=scores.call)
                self.assertEqual(len(history), length)
                np.testing.assert_allclose(history.probability, probs.tail(length))
        bars.iloc[-1, 1] *= 1.5
        _, altered, _ = replay(bars, probs, 180, calls=scores.call)
        pd.testing.assert_frame_equal(altered.iloc[:-1], history.iloc[:-1])
