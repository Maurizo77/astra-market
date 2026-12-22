import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

import intraday as it


NOW = pd.Timestamp("2026-03-05 00:07:32", tz="UTC")


def candles(minutes, now=NOW):
    """60 completed candles followed by an open one with a conspicuous value."""
    span = pd.Timedelta(minutes=minutes)
    times = pd.date_range(end=now.floor(span), freq=span, periods=it.HISTORY + 1)
    prices = np.arange(len(times)) + 100.
    prices[-1] = 50000
    return pd.DataFrame({"time": [int(time.timestamp()) for time in times],
                         "open": prices, "high": prices + .1, "low": prices - .1,
                         "close": prices, "volume": 10.})


class IntradayTests(unittest.TestCase):
    def test_only_completed_bars_utc_timestamps_and_time_zone_conversion(self):
        with patch("intraday._bitstamp", side_effect=lambda _, m: candles(m)) as source:
            data = it.fetch_intraday("BTC-USD", NOW.tz_convert("Asia/Kolkata"))
        self.assertEqual(source.call_count, 4)
        self.assertEqual(list(data), [1, 5, 15, 60])
        for minutes, window in data.items():
            self.assertEqual(window.source, "Bitstamp")
            self.assertEqual(len(window.bars), 60)
            self.assertEqual(window.bars.index[-1], NOW.floor(f"{minutes}min"))
            self.assertEqual(window.bars.close.iloc[-1], 159)
            self.assertTrue(window.bars.index.is_monotonic_increasing)

    def test_rejects_gaps_duplicates_invalid_quotes_and_stale_data(self):
        data = candles(5)
        for bad in [data.drop(15), data.drop(59), pd.concat([data, data.iloc[[12]]]),
                    data.assign(time=data.time + 1), data.assign(high=1.),
                    data.assign(volume=0.), data.assign(open=np.inf), data.assign(close=False)]:
            with self.assertRaises(ValueError):
                it._completed(bad, 5, NOW)
        with self.assertRaises(ValueError):
            it.fetch_intraday("EUR-USD", NOW)
        with self.assertRaises(ValueError):
            it.fetch_intraday("BTC-USD", NOW.tz_localize(None))

    def test_fallback_uses_one_complete_source(self):
        data = candles(15)
        records = data.iloc[::-1][["time", "low", "high", "open", "close", "volume"]]
        wrong_market = {"data": {"pair": "SOL/USD", "ohlc": []}}
        with patch("intraday._request", side_effect=[wrong_market, records.values.tolist()]) as read:
            window = it._one_interval("ETH-USD", 15, NOW)
        self.assertEqual(read.call_args_list[0].kwargs["step"], 900)
        self.assertEqual(read.call_args_list[0].kwargs["exclude_current_candle"], "true")
        self.assertEqual(read.call_args_list[1].kwargs["granularity"], 900)
        self.assertEqual(window.source, "Coinbase Exchange")
        self.assertEqual(window.bars.close.iloc[-1], 159)

    def test_kraken_drops_uncommitted_final_row(self):
        data = candles(60)
        records = data.assign(vwap=data.close, count=10)[
            ["time", "open", "high", "low", "close", "vwap", "volume", "count"]]
        reply = {"error": [], "result": {"XXBTZUSD": records.values.tolist(), "last": 0}}
        with patch("intraday._request", return_value=reply) as read:
            rows = it._kraken("BTC-USD", 60)
            self.assertEqual(read.call_args.kwargs["interval"], 60)
            self.assertEqual(rows.close.iloc[-1], 159)
            with self.assertRaises(ValueError):
                it._kraken("ETH-USD", 60)

    def test_rate_limit_and_timeout_are_local_to_one_window(self):
        response = requests.Response()
        response.status_code = 429
        with patch("intraday._request", side_effect=[
                requests.Timeout(), requests.HTTPError(response=response), {}]):
            window = it._one_interval("SOL-USD", 1, NOW)
        self.assertIsNone(window.bars)
        self.assertEqual(window.issue, "Rate limited")

    def test_indicators_are_backward_looking(self):
        bars = it._completed(candles(5), 5, NOW)
        features = it.indicators(bars)
        pd.testing.assert_frame_equal(it.indicators(bars.iloc[:40]), features.iloc[:40])
        self.assertAlmostEqual(features.iloc[-1].change_5, 159 / 154 - 1)
        self.assertEqual(features.iloc[-1].trend_state, "Rising")
        self.assertEqual(it.alignment(["Rising"]*5)[0], "All rising")
        self.assertEqual(it.alignment(["Rising"]*4)[0], "Incomplete")
        self.assertEqual(it.alignment(["Rising"]*4 + ["Falling"])[0], "Mixed")
