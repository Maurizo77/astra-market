"""Data quality checks before caching weekday rates."""

import unittest
from unittest.mock import patch

import pandas as pd

from market_data import MarketDataError, SYMBOLS
from markets import REFERENCES, load_reference


@patch("markets._today", new=lambda: pd.Timestamp("2026-12-17"))
@patch("fx_rates.fetch_fx")
class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.bars = pd.DataFrame(
            {"close": range(1, 351)},
            index=pd.bdate_range(end="2026-12-16", periods=350, name="date"),
        )

    def test_accepts_short_holiday_gaps_without_inventing_rates(self, fetch):
        history = self.bars.drop(self.bars.index[-4:-2])
        fetch.return_value = history, "Provider"
        actual, source = load_reference("EUR-USD")
        pd.testing.assert_frame_equal(actual, history)
        self.assertEqual(source, "Provider")

    def test_rejects_stale_duplicate_short_flat_or_sparse_data(self, fetch):
        for bars in (
            self.bars.iloc[:-5], self.bars.iloc[-249:], self.bars.assign(close=1.5),
            pd.concat([self.bars, self.bars.tail(1)]), self.bars.drop(self.bars.index[10:20]),
            self.bars.drop(self.bars.index[::5]),
        ):
            fetch.return_value = bars, "Provider"
            with self.subTest(rows=len(bars)), self.assertRaises(MarketDataError):
                load_reference("XAG-USD")

    def test_no_crossover_with_crypto_symbols(self, fetch):
        self.assertTrue(set(SYMBOLS).isdisjoint(REFERENCES))
        for symbol in ("BTC-USD", "ZZZ-USD"):
            with self.assertRaises(MarketDataError):
                load_reference(symbol)
        fetch.assert_not_called()
