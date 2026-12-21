"""Offline checks for the optional Alternative.me sentiment series."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import requests

from sentiment import fetch_crypto_sentiment, load_sentiment_csv


def observation(day, score):
    timestamp = pd.Timestamp(day, tz="UTC").timestamp()
    return {"timestamp": str(int(timestamp)), "value": score}


def response(*rows):
    return {"data": list(rows), "metadata": {"error": None}}


class SentimentTests(unittest.TestCase):
    @patch("sentiment._today", return_value=pd.Timestamp("2026-10-15"))
    @patch("sentiment._get")
    def test_releases_are_delayed_sorted_and_never_filled(self, get, today):
        get.return_value.json.return_value = response(
            observation("2026-10-14", "10"), observation("2026-10-13", "90"),
            observation("2026-10-12", "50"), observation("2026-10-10 05:00", "100"),
            observation("2026-10-09", "0"),
        )
        scores = fetch_crypto_sentiment()
        get.assert_called_once_with("https://api.alternative.me/fng/", limit=0)
        self.assertEqual(scores.name, "sentiment")
        self.assertEqual(scores.index.name, "date")
        self.assertIsNone(scores.index.tz)
        expected = pd.to_datetime(["2026-10-11", "2026-10-12", "2026-10-14"])
        self.assertEqual(scores.index.tolist(), list(expected))
        self.assertEqual(scores.tolist(), [-1., 1., 0.])
        self.assertTrue(pd.isna(scores.reindex([pd.Timestamp("2026-10-13")]).iloc[0]))

    @patch("sentiment._get")
    def test_invalid_rows_and_provider_errors_are_rejected(self, get):
        good = observation("2026-06-01", "25")
        for body in (None, {}, response(), response(None), response({}),
                     {"metadata": {"error": "unavailable"}, "data": [good]},
                     response(good, observation("2026-06-01 05:00", 90)),
                     response(dict(good, timestamp="1760000000000")),
                     *(response(dict(good, value=v)) for v in (101, -1, None, True, "7.5", "NaN"))):
            with self.subTest(body=body), self.assertRaises(ValueError):
                get.return_value.json.return_value = body
                fetch_crypto_sentiment()

    @patch("sentiment._get", side_effect=requests.Timeout)
    def test_outage_is_explicit(self, get):
        with self.assertRaises(requests.Timeout):
            fetch_crypto_sentiment()

    @patch("sentiment._today", return_value=pd.Timestamp("2026-11-01"))
    def test_local_csv_uses_exact_market_and_utc_publication_day(self, today):
        header = "symbol,published_at,sentiment\n"
        a = "USD-NGN,2026-10-02T00:30:00+01:00,-0.75\n"
        b = "XAU-USD,2026-10-01T00:30:00Z,0.4\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sentiment.csv"
            path.write_text(header+a+b, encoding="utf-8")
            scores = load_sentiment_csv(path, "USD-NGN")
            self.assertEqual(scores.to_dict(), {pd.Timestamp("2026-10-03"): -.75})
            with self.assertRaises(ValueError):
                load_sentiment_csv(path, "EUR-USD")
            for bad in (a+a, a.replace("+01:00", ""), a.replace("-0.75", "1.01")):
                path.write_text(header+bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_sentiment_csv(path, "USD-NGN")
