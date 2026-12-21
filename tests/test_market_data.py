"""Offline checks for CSV validation and public provider boundaries."""

import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

import market_data as md


class CsvTests(unittest.TestCase):
    def test_only_date_and_close_required(self):
        data = b"\xef\xbb\xbf Date ,Close,ignored\r\n2024-03-04, 3.5 ,x\r\n2024-03-01,2,y\r\n"
        bars = md.parse_csv(data)
        self.assertEqual(list(bars), ["close"])
        self.assertIsInstance(bars.index, pd.DatetimeIndex)
        self.assertIsNone(bars.index.tz)
        self.assertEqual(bars.index.name, "date")
        self.assertEqual(list(bars.close), [2.0, 3.5])
        self.assertEqual((bars.index[1] - bars.index[0]).days, 3)

    def test_ohlcv(self):
        bars = md.parse_csv(
            b"Date,Volume,High,Low,Open,Close\n2024-01-03,0,4,1,2,3\n"
        )
        self.assertEqual(list(bars), ["open", "high", "low", "close", "volume"])
        self.assertEqual(list(bars.iloc[0]), [2, 4, 1, 3, 0])

    def test_bad_rows_and_columns(self):
        for data in (
            b"",
            b"date,close\n",
            b"date,close, Close\n2024-01-01,4,3",
            b"date,volume\n2024-01-01,20",
            b"date,close\n01/02/2023,1",
            b"date,close\n2024-02-31,4",
            b"date,close\n2099-01-01,1",
            b"date,close\n2024-01-02,1\n2024-01-02,2",
            b"date,close\n2024-01-01,NaN",
            b"date,close\n2024-01-01,inf",
            b"date,close\n2024-01-01,0",
            b"date,close\n2024-01-01,-2",
            b"date,close\n2024-01-01,1,2",
            b"date,close,volume\n2024-01-01,1,-5",
            b"date,close,high\n2024-01-01,1,0.5",
            b"date,close,low\n2024-01-01,1,2",
            b"date,close\n2024-01-01,\xff",
            b'date,close\n2024-01-01,"1',
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                md.parse_csv(data)

    def test_limits(self):
        with self.assertRaisesRegex(ValueError, "MiB"):
            md.parse_csv(b"x" * (md.MAX_CSV_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "rows"):
            md.parse_csv(b"date,close\n" + b"2024-01-01,1\n" * (md.MAX_CSV_ROWS + 1))


TODAY = pd.Timestamp("2025-12-01")


def bitstamp_payload(include_open=False):
    end = TODAY if include_open else TODAY - pd.Timedelta(days=1)
    rows = [
        {
            "timestamp": str(int(day.timestamp())),
            "open": "4.5",
            "high": "7",
            "low": "3",
            "close": "5",
            "volume": "8.1",
        }
        for day in pd.date_range(end=end, periods=720)
    ]
    return {"data": {"pair": "BTC/USD", "ohlc": rows}}


def kraken_payload():
    rows = [
        [int(day.timestamp()), "2", "4", "1", "3", "2", "6", 12]
        for day in pd.date_range(end=TODAY, periods=720)
    ]
    return {"error": [], "result": {"XXBTZUSD": rows, "last": 123}}


def coinbase_page(url, **params):
    start = pd.Timestamp(params["start"]) - pd.Timedelta(days=1)
    end = pd.Timestamp(params["end"])
    # This provider may include overlapping rows and return newest first.
    return [
        [int(day.timestamp()), 5, 10, 6, 8, 20]
        for day in pd.date_range(start, end)[::-1]
    ]


@patch.object(md, "_today", return_value=TODAY)
class ProviderTests(unittest.TestCase):
    @patch.object(md, "_bitstamp_page")
    def test_warmup_page_requires_consistent_overlap_and_daily_dates(self, page, today):
        index = pd.date_range(end=TODAY-pd.Timedelta(days=1), periods=1500)
        prices = pd.DataFrame({"open": 10., "high": 11., "low": 9.,
                               "close": 10., "volume": 42.}, index=index)
        latest = prices.tail(1000)
        older = prices.iloc[:505]
        page.side_effect = [latest, older]
        full = md._bitstamp("BTC-USD", TODAY)
        self.assertTrue(full.index.equals(index))
        for invalid in (older.assign(close=10.5), older.drop(index[20]),
                        older.iloc[:500], requests.Timeout()):
            page.side_effect = [latest, invalid]
            pd.testing.assert_frame_equal(md._bitstamp("BTC-USD", TODAY), latest)

    @patch.object(md.requests, "get")
    def test_bitstamp_is_first_and_keeps_yesterday(self, get, today):
        get.return_value.json.return_value = bitstamp_payload()
        bars, provider = md.fetch_daily("BTC-USD")
        self.assertEqual(provider, "Bitstamp")
        get.assert_called_once_with(
            "https://www.bitstamp.net/api/v2/ohlc/btcusd/",
            params={"step": 86400, "limit": 1000, "exclude_current_candle": "true"},
            timeout=(6, 12),
            allow_redirects=False,
        )
        self.assertEqual(len(bars), 720)
        self.assertEqual(bars.index[-1], TODAY - pd.Timedelta(days=1))
        self.assertEqual(list(bars.iloc[-1]), [4.5, 7, 3, 5, 8.1])

    @patch.object(md, "_request")
    def test_bitstamp_discards_unfinished_day_if_returned(self, request, today):
        request.return_value = bitstamp_payload(include_open=True)
        bars, provider = md.fetch_daily("BTC-USD")
        self.assertEqual(provider, "Bitstamp")
        self.assertEqual(len(bars), 719)
        self.assertEqual(bars.index[-1], TODAY - pd.Timedelta(days=1))

    @patch.object(md.requests, "get")
    def test_kraken_removes_current_row(self, get, today):
        response = Mock()
        response.json.return_value = kraken_payload()
        get.side_effect = [requests.Timeout(), response]
        bars, provider = md.fetch_daily("BTC-USD")
        self.assertEqual(provider, "Kraken")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args.kwargs["params"], {"interval": 1440, "pair": "XBTUSD"})
        self.assertIn("timeout", get.call_args.kwargs)
        self.assertEqual(len(bars), 719)
        self.assertEqual(bars.index[-1], TODAY - pd.Timedelta(days=1))
        self.assertEqual(list(bars.iloc[-1]), [2, 4, 1, 3, 6])

    @patch.object(md, "_request")
    def test_missing_day_triggers_full_fallback(self, request, today):
        payload = kraken_payload()
        del payload["result"]["XXBTZUSD"][100]
        def reply(url, **params):
            if "bitstamp" in url:
                return {"data": {"pair": "BTC/USD", "ohlc": []}}
            return payload if "kraken" in url else coinbase_page(url, **params)

        request.side_effect = reply
        bars, provider = md.fetch_daily("BTC-USD")
        self.assertEqual(provider, "Coinbase Exchange")
        self.assertEqual(request.call_count, 8)
        self.assertEqual(len(bars), 1500)
        self.assertEqual(list(bars.iloc[0]), [6, 10, 5, 8, 20])
        self.assertTrue((bars.close == 8).all())
        self.assertEqual(bars.index[-1], TODAY - pd.Timedelta(days=1))
        self.assertTrue(bars.index.is_unique and bars.index.is_monotonic_increasing)

    @patch.object(md, "_request")
    def test_unavailable_feeds_never_substitute_fake_prices(self, request, today):
        for first in (requests.Timeout("secret"), {"error": ["secret"]}, {"result": {}}):
            request.side_effect = [first, requests.Timeout(), requests.ConnectionError("secret")]
            with self.assertRaises(md.MarketDataError) as caught:
                md.fetch_daily("ETH-USD")
            self.assertNotIn("secret", str(caught.exception))
            self.assertIn("CSV", str(caught.exception))

    @patch.object(md, "_request")
    def test_wrong_pair_or_stale_history_is_rejected(self, request, today):
        stale = kraken_payload()
        stale["result"]["XXBTZUSD"].pop()
        stale_bitstamp = bitstamp_payload()
        stale_bitstamp["data"]["ohlc"].pop()
        for symbol, first, second in (
            ("ETH-USD", bitstamp_payload(), kraken_payload()),
            ("BTC-USD", stale_bitstamp, stale),
        ):
            request.side_effect = [first, second, []]
            with self.subTest(symbol=symbol), self.assertRaises(md.MarketDataError):
                md.fetch_daily(symbol)

    @patch.object(md, "_request")
    def test_unsupported_symbol(self, request, today):
        with self.assertRaises(ValueError):
            md.fetch_daily("/unknown")
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
