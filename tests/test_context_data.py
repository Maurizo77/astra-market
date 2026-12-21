"""Offline availability, session and provider checks for forecast context."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests

import context_data as context


DATE = pd.Timestamp("2026-12-20")


class AvailabilityTests(unittest.TestCase):
    def test_temporary_connection_error_is_retried_once_but_redirect_is_refused(self):
        ok = Mock(status_code=200)
        with patch("context_data.requests.get", side_effect=[requests.ConnectionError(), ok]) as get:
            self.assertIs(context._get("https://example.com"), ok)
            self.assertEqual(get.call_count, 2)
        with patch("context_data.requests.get", return_value=Mock(status_code=302)) as get:
            with self.assertRaises(ValueError):
                context._get("https://example.com")
            self.assertEqual(get.call_count, 1)

    def test_release_delay_holiday_limit_and_no_backfill(self):
        dates = pd.date_range("2026-12-10", periods=10, name="date")
        raw = pd.DataFrame({"x": [1., 2.]}, index=dates[[1, 7]])
        out = context._align(raw, dates, 3)
        self.assertTrue(out.x.iloc[:3].isna().all())
        self.assertEqual(out.x.iloc[3:7].tolist(), [1.] * 4)
        self.assertTrue(out.x.iloc[7:9].isna().all())
        self.assertEqual(out.x.iloc[-1], 2.)
        no_fill = context._align(raw, dates, 0)
        self.assertEqual(no_fill.x.dropna().tolist(), [1., 2.])
        with self.assertRaises(ValueError):
            context._align(pd.concat([raw, raw]), dates, 3)

    @patch("context_data._get")
    def test_treasury_yield_curve_and_year(self, get):
        get.return_value.content = b"Date,1 Yr,2 Yr,10 Yr\n01/02/2026,3.00,4.50,5.10\n"
        raw = context._yields(2026)
        self.assertAlmostEqual(raw.yield_curve.iloc[0], .60)
        self.assertAlmostEqual(raw.yield_10y.iloc[0], 5.10)
        with self.assertRaises(ValueError):
            context._yields(2025)

    @patch("context_data._get")
    def test_dollar_direction_weekends_and_incomplete_basket(self, get):
        rows = [
            {"base": "USD", "quote": symbol, "date": f"2026-12-{day}", "rate": rate}
            for symbol in context._BASKET
            for day, rate in [(11, 1.), (12, .95), (14, 1.1), (15, 1.2), (16, 1.3)]
            if not (day == 15 and symbol == "EUR")
        ]
        get.return_value.json.return_value = rows
        series = context._dollar(DATE - 15 * context._DAY, DATE).dollar_return
        self.assertNotIn(pd.Timestamp("2026-12-12"), series.index)
        self.assertAlmostEqual(series.loc["2026-12-14"], np.log(1.1))
        self.assertTrue(series.loc["2026-12-15":].isna().all())
        rows[0]["base"] = "GBP"
        with self.assertRaises(ValueError):
            context._dollar(DATE - 15 * context._DAY, DATE)

    @patch("context_data._get")
    def test_deribit_utc_boundaries_and_partial_bar_exclusion(self, get):
        start, stop = DATE - 4 * context._DAY, DATE - 2 * context._DAY
        tick = start.value // 1_000_000
        get.return_value.json.return_value = {
            "result": {"data": [[tick, 42, 55, 40, 52], [tick + 172800000, 52, 62, 40, 50]]}
        }
        result = context._dvol(start, stop)
        self.assertEqual(result.implied_vol.tolist(), [52])
        self.assertEqual(get.call_args.kwargs["end_timestamp"], stop.value // 1_000_000 - 1)
        get.return_value.json.return_value = {
            "result": {"ticks": [tick + 8 * 3600000], "close": [74.], "volume": [10.]}
        }
        leg = context._bitcoin_leg("BTC-PERPETUAL", start, stop)
        self.assertEqual(leg.index[0], start)
        get.return_value.json.return_value["result"]["ticks"] = [tick]
        with self.assertRaises(ValueError):
            context._bitcoin_leg("BTC-PERPETUAL", start, stop)
        get.return_value.json.return_value["testnet"] = True
        with self.assertRaises(ValueError):
            context._bitcoin_leg("BTC-PERPETUAL", start, stop)

    @patch.dict(os.environ, {"ASTRA_LOCAL_PAPER": "0"})
    @patch("context_data._today", return_value=DATE)
    @patch("context_data._bitcoin_leg")
    @patch("context_data._yields")
    @patch("context_data._dollar", side_effect=requests.Timeout)
    @patch("context_data._dvol", side_effect=ValueError)
    def test_partial_failure_and_crypto_premium(self, vol, dollar, yields, leg, today):
        idx = pd.to_datetime(["2026-12-15", "2026-12-17"])

        def year_rates(year):
            if year == 2026:
                return pd.DataFrame({"yield_10y": [2., 3.], "yield_curve": [1., 1.]}, index=idx)
            raise requests.Timeout

        yields.side_effect = year_rates
        leg.side_effect = lambda symbol, *_: pd.Series(
            [101., 99.] if symbol == "BTC-PERPETUAL" else [100., 100.], index=idx,
        )
        crypto, notes = context.fetch_context(True)
        self.assertTrue(crypto[["dollar_return", "implied_vol"]].isna().all().all())
        self.assertTrue(any("partial history" in note for note in notes))
        self.assertEqual(crypto.yield_10y.iloc[-1], 3.)
        self.assertAlmostEqual(crypto.btc_basis.iloc[-3], np.log(1.01))
        self.assertTrue(pd.isna(crypto.btc_basis.iloc[-2]))
        self.assertAlmostEqual(crypto.btc_basis.iloc[-1], np.log(.99))
        leg.reset_mock()
        other, _ = context.fetch_context(False)
        self.assertNotIn("btc_basis", other)
        leg.assert_not_called()

    @patch("context_data._today", return_value=DATE)
    @patch("context_data.requests.get", side_effect=requests.Timeout())
    def test_offline_frame_and_private_vix_opt_in(self, get, today):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            path.write_text("DATE,CLOSE\n12/17/2026,17.2\n12/18/2026,24.0\n", encoding="utf-8")
            with patch.dict(os.environ, {"ASTRA_VIX_CSV": str(path), "ASTRA_LOCAL_PAPER": "0"}):
                public, notes = context.fetch_context(False)
                self.assertTrue(public.isna().all().all())
                self.assertEqual(public.shape, (2350, 4))
                self.assertIn("two calendar days", notes[0])
                self.assertTrue(all("unavailable" in note for note in notes[1:]))
                self.assertFalse(any("Local VIX" in note for note in notes))
                self.assertFalse(get.call_args.kwargs["allow_redirects"])
                self.assertTrue(get.call_args.kwargs["timeout"])
                os.environ["ASTRA_LOCAL_PAPER"] = "1"
                private, notes = context.fetch_context(True)
                self.assertEqual(private.index[-1], DATE - context._DAY)
                self.assertIsNone(private.index.tz)
                self.assertEqual(private.implied_vol.dropna().tolist(), [17.2])
                self.assertIn("btc_basis", private)
                self.assertTrue(all(str(path) not in note for note in notes))
                self.assertTrue(any("Local VIX" in note for note in notes))
