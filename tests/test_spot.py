"""Offline quote checks with a fixed UTC clock."""

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

import requests

import spot


NOW = datetime(2026, 2, 2, 10, tzinfo=timezone.utc)


def reply(payload, status=200):
    response = Mock(status_code=status)
    response.json.return_value = payload
    return response


def ticker(offset=0):
    return {"last": "50203.3", "timestamp": str(NOW.timestamp() + offset), "market_type": "SPOT"}


class SpotTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(spot, "_now", return_value=NOW))
        self.get = self.enterContext(patch.object(spot.requests, "get"))

    def test_bitstamp_last_price_and_freshness_boundaries(self):
        for seconds in (-180, 0, 15):
            self.get.return_value = reply(ticker(seconds))
            quote = spot.fetch_quote()
            self.assertEqual(quote, spot.Quote("BTC-USD", 50203.3, "Bitstamp",
                                                NOW + timedelta(seconds=seconds)))
            self.get.assert_called_once_with(
                "https://www.bitstamp.net/api/v2/ticker/btcusd/",
                timeout=(3, 5), allow_redirects=False,
            )
            self.get.reset_mock()

    def test_stale_primary_falls_back_to_coinbase(self):
        self.get.side_effect = [
            reply(ticker(-181)),
            reply({"price": "50300", "time": "2026-02-02T11:00:00+01:00", "product_id": "BTC-USD"}),
        ]
        quote = spot.fetch_quote()
        self.assertEqual(quote, spot.Quote("BTC-USD", 50300, "Coinbase Exchange", NOW))
        self.assertIs(quote.timestamp.tzinfo, timezone.utc)
        self.assertEqual(self.get.call_count, 2)

    def test_invalid_primary_never_supplies_a_fill(self):
        for bad in (
            [], None, {}, {"last": "1"}, ticker(-181), ticker(15.5),
            dict(ticker(), market_type="PERPETUAL"), dict(ticker(), pair="BTC/USDT"),
            dict(ticker(), market="ETH/USD"), dict(ticker(), timestamp="stale"),
            dict(ticker(), timestamp=1e30),
            *(dict(ticker(), last=x) for x in (0, -1, "abc", True, "inf", None, "NaN")),
        ):
            self.get.side_effect = [reply(bad), requests.Timeout()]
            with self.subTest(bad=bad), self.assertRaises(spot.QuoteError):
                spot.fetch_quote()

    def test_invalid_fallback_ticker(self):
        valid = {"price": "50300", "time": "2026-02-02T10:00:00Z"}
        for bad in (
            {}, dict(valid, product_id="ETH-USD"), dict(valid, time="2026-02-02T10:00:00"),
            dict(valid, time="2026-02-02T09:50:00Z"), dict(valid, time=None),
            dict(valid, price=False),
        ):
            self.get.side_effect = [reply(ticker(), status=302), reply(bad)]
            with self.subTest(bad=bad), self.assertRaises(spot.QuoteError):
                spot.fetch_quote()

    def test_provider_failure_is_sanitized(self):
        self.get.side_effect = [requests.Timeout("hidden detail"), requests.ConnectionError("secret")]
        with self.assertRaises(spot.QuoteError) as caught:
            spot.fetch_quote()
        self.assertNotIn("secret", str(caught.exception))
        self.assertNotIn("hidden detail", str(caught.exception))

    def test_unsupported_symbol_never_contacts_an_exchange(self):
        with self.assertRaises(ValueError):
            spot.fetch_quote("BTC-USDT")
        self.get.assert_not_called()
