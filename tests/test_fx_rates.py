"""Offline checks for Frankfurter's daily forex and precious metal reference rates."""

import unittest
from unittest.mock import patch

import pandas as pd
import requests

from fx_rates import fetch_fx
from market_data import MarketDataError


EUR_USD = {"base": "EUR", "quote": "USD", "date": "2026-12-16", "rate": 1.12}


@patch("fx_rates._today", new=lambda: pd.Timestamp("2026-12-17"))
@patch("fx_rates.requests.get")
class FxRateTests(unittest.TestCase):
    def test_returns_sorted_completed_weekdays_in_requested_range(self, get):
        get.return_value.status_code = 200
        get.return_value.json.return_value = [
            EUR_USD,
            dict(EUR_USD, date="2026-12-17"),
            dict(EUR_USD, date="2026-12-18"),
            dict(EUR_USD, date="2026-12-12"),
            dict(EUR_USD, date="2026-12-13"),
            dict(EUR_USD, date="2026-12-11", rate=1.09),
            dict(EUR_USD, date="2023-12-15"),
        ]
        rates, provider = fetch_fx("EUR-USD")
        self.assertIn("Frankfurter", provider)
        expected = pd.DataFrame(
            {"close": [1.09, 1.12]},
            index=pd.DatetimeIndex(["2026-12-11", "2026-12-16"], name="date"),
        )
        pd.testing.assert_frame_equal(rates, expected)
        self.assertEqual(get.call_args.args[0], "https://api.frankfurter.dev/v2/rates")
        self.assertEqual(
            get.call_args.kwargs["params"],
            {"base": "EUR", "quotes": "USD", "from": "2023-12-18", "to": "2026-12-16"},
        )
        self.assertFalse(get.call_args.kwargs["allow_redirects"])
        self.assertTrue(get.call_args.kwargs["timeout"])

    def test_direct_quote_direction(self, get):
        get.return_value.status_code = 200
        for base, quote, rate in (
            ("GBP", "JPY", 190.8), ("USD", "NGN", 1500),
            ("XAU", "USD", 2600), ("XAG", "USD", 28.7),
            ("XPT", "USD", 905), ("XPD", "USD", 1088),
        ):
            with self.subTest(base=base, quote=quote):
                get.return_value.json.return_value = [
                    dict(EUR_USD, base=base, quote=quote, rate=rate)
                ]
                frame, _ = fetch_fx(f"{base}-{quote}")
                self.assertEqual(frame.close.iloc[0], rate)
                params = get.call_args.kwargs["params"]
                self.assertEqual((params["base"], params["quotes"]), (base, quote))

    def test_rejects_wrong_market_or_invalid_data(self, get):
        get.return_value.status_code = 200
        for payload in (
            [], {}, [None], [EUR_USD, {}],
            [dict(EUR_USD, date="2026-12-13")],
            [dict(EUR_USD, base="USD", quote="EUR")],
            [EUR_USD, dict(EUR_USD, quote="GBP")],
            [dict(EUR_USD, date="2026-02-30")],
            [dict(EUR_USD, date=None)],
            [dict(EUR_USD, date="2026-12-11T12:00:00")],
        ):
            with self.subTest(payload=payload), self.assertRaises(MarketDataError):
                get.return_value.json.return_value = payload
                fetch_fx("EUR-USD")

    def test_rejects_invalid_rates(self, get):
        get.return_value.status_code = 200
        for rate in (False, True, 0, -1, "1.12", None, float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(MarketDataError):
                get.return_value.json.return_value = [dict(EUR_USD, rate=rate)]
                fetch_fx("EUR-USD")

    def test_download_errors(self, get):
        for status in (302, 429, 503):
            get.return_value.status_code = status
            with self.subTest(status=status), self.assertRaises(MarketDataError):
                fetch_fx("EUR-USD")
        get.return_value.status_code = 200
        get.return_value.json.side_effect = ValueError("invalid JSON")
        with self.assertRaises(MarketDataError):
            fetch_fx("EUR-USD")
        get.side_effect = requests.Timeout()
        with self.assertRaises(MarketDataError):
            fetch_fx("EUR-USD")

    def test_invalid_pair_format_never_requested(self, get):
        with self.assertRaises(MarketDataError):
            fetch_fx("EUR-USD,GBP")
        get.assert_not_called()
