"""All audit writes stay in a temporary directory. No provider calls."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import pandas as pd

from history_audit import audit_history, record_forecast


def history(*values, first="2026-12-14", freq="D"):
    index = pd.date_range(first, periods=len(values), freq=freq)
    return pd.DataFrame({"close": values}, index=index)


def forecast(up=.6, call="Higher"):
    return SimpleNamespace(probability=up, flat_probability=.05,
                           down_probability=.95 - up, call=call)


class QualityTests(unittest.TestCase):
    def test_completed_utc_date_and_duplicate_checks(self):
        good = history(1., 2., 3.)
        result = audit_history(good, True, today="2026-12-17T01:10:00+01:00")
        self.assertEqual(result.stale, 0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit_history(good, True, today="2026-12-17T00:10:00+01:00")
        for index in (good.index + pd.Timedelta(seconds=1), good.index.tz_localize("Africa/Lagos"),
                      good.index[[0, 1, 1]], good.index[::-1]):
            with self.subTest(index=index), self.assertRaises(ValueError):
                audit_history(good.set_axis(index), True, today="2026-12-17")

    def test_missing_weekdays_and_flat_runs(self):
        rates = history(1., 5., 5., 6., 6., 6., first="2026-12-11", freq="B")
        # Drop Monday. 11 Dec was Friday. 18 Dec is the last published rate.
        check = audit_history(rates.drop(rates.index[1]), False, today="2026-12-21")
        self.assertEqual((check.missing, check.stale, check.flat, check.flat_run), (1, 0, 2, 2))
        self.assertIn("50.0%", check.summary)
        self.assertEqual(audit_history(rates, False, today="2026-12-22").stale, 1)
        self.assertEqual(audit_history(rates, True, today="2026-12-21").stale, 2)
        weekend = history(1., 2., first="2026-12-18")
        with self.assertRaisesRegex(ValueError, "weekday"):
            audit_history(weekend, False, today="2026-12-21")


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.db = Path(self.enterContext(TemporaryDirectory())) / "audit.sqlite3"

    def save(self, bars, now, result=None, symbol="BTC-USD", provider="Bitstamp",
             horizon=1, channel="dashboard"):
        return record_forecast(symbol, provider, bars, horizon, result or forecast(),
                               path=self.db, now=now, channel=channel)

    def test_first_prediction_and_outcome_stay_frozen_through_revisions(self):
        model = forecast()
        model.context_used = ("volatility", "dollar strength")
        model.reason = "Passed"
        initial = self.save(history(95, 100), "2026-12-16T09:00Z", model)
        self.assertTrue(initial.changes.empty)
        self.assertTrue(initial.forecasts.actual.isna().all())
        again = self.save(history(95, 102), "2026-12-16T12:00Z", forecast(.2, "Lower"))
        self.assertIn("preserved", again.summary)
        self.assertEqual(len(again.forecasts), 1)
        self.assertEqual(again.forecasts.iloc[0].probability, .6)
        self.assertEqual(again.changes.iloc[0].kind, "Revision")
        self.assertAlmostEqual(again.changes.iloc[0].change_pct, 2.)
        later = self.save(history(95, 102, 101), "2026-12-17T08:00Z")
        original = later.forecasts.iloc[-1]
        self.assertEqual((original.actual, original.correct), ("Higher", True))
        self.assertEqual((original.reference, original.outcome_close), (100, 101))
        self.assertEqual(original.context_used, "volatility, dollar strength")
        self.assertEqual(original.reason, "Passed")
        self.assertAlmostEqual(original.forward_return, .01)
        revised = self.save(history(95, 102, 99), "2026-12-17T12:00Z")
        self.assertEqual(revised.forecasts.iloc[-1].outcome_close, 101)
        self.assertEqual(len(revised.changes), 2)
        unchanged = self.save(history(95, 102, 99), "2026-12-17T13:00Z")
        pd.testing.assert_frame_equal(revised.changes, unchanged.changes)

    def test_provider_change_does_not_settle_forecast_from_another_exchange(self):
        self.save(history(95, 100), "2026-12-16", channel="paper")
        other = self.save(history(95, 103, 105), "2026-12-17", provider="Kraken")
        self.assertEqual(other.changes.kind.tolist(), ["Different provider"])
        self.assertTrue(other.forecasts.actual.isna().all())
        same = self.save(history(95, 100, 100), "2026-12-17T12:00Z", channel="paper")
        self.assertEqual(len(same.forecasts), 3)
        flat = same.forecasts.iloc[-1]
        self.assertEqual((flat.channel, flat.actual, flat.correct), ("paper", "Flat", False))

    def test_no_backdating_private_uploads_or_unverified_crypto_dates(self):
        for data, symbol in [(history(1, 2), "upload"), (history(1, 2), "demo"),
                             (history(1, 2, 3).iloc[[0, 2]], "BTC-USD")]:
            with self.assertRaises(ValueError):
                self.save(data, "2026-12-17", symbol=symbol)
        self.assertFalse(self.db.exists())
        delayed = self.save(history(1, 2), "2026-12-17")
        self.assertTrue(delayed.forecasts.empty)
        self.assertIn("Delayed", delayed.summary)

    def test_malformed_forecasts_never_overwrite_history(self):
        for model in (forecast(1.05), forecast(float("nan")), forecast(.6, "Buy")):
            with self.subTest(model=model), self.assertRaises(ValueError):
                self.save(history(1, 2), "2026-12-16", model)
        self.assertFalse(self.db.exists())

    def test_multi_session_reference_uses_actual_weekday_observations(self):
        def fx(bars, now):
            return self.save(bars, now, forecast(.49, "Abstain"), symbol="USD-NGN",
                             provider="Frankfurter", horizon=3)

        fx(history(10, 9, first="2026-12-17"), "2026-12-19")
        rates = history(10, 9, 10, 11, 12, 8, first="2026-12-17", freq="B")
        rates = rates.drop(rates.index[3])  # Missing Tuesday is never filled.
        partial = fx(rates.iloc[:-1], "2026-12-24")
        self.assertTrue(partial.forecasts.actual.isna().all())
        done = fx(rates, "2026-12-25").forecasts.iloc[-1]
        self.assertEqual((done.outcome_date, done.actual), ("2026-12-24", "Lower"))
        self.assertTrue(pd.isna(done.correct))
