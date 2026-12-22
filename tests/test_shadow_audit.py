"""Prospective comparisons use temporary files and synthetic prices only."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from direction import comparison, score
from shadow_audit import check_shadow


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "private" / "test.sqlite3"

    def check(self, day, value=102., *, save=True, provider="A", symbol="BTC-USD", h=1,
              now=None, omit=None, revision=None, prob=.6):
        dates = pd.date_range(end=day, periods=300, freq="D" if symbol == "BTC-USD" else "B")
        bars = pd.DataFrame({"close": 100.}, index=dates)
        bars.iloc[-1, 0] = value
        if revision:
            bars.loc["2026-12-14", "close"] = revision
        if omit:
            bars = bars.drop(pd.Timestamp(omit))
        f = pd.DataFrame(index=bars.index[-10:])
        for prefix in ("", "repeat_", "drift_"):
            f[prefix + ("down" if prefix else "down_probability")] = .9 - prob
            f[prefix + ("flat" if prefix else "flat_probability")] = .1
            f[prefix + "probability"] = prob
        frame = comparison(bars, h, f)
        return check_shadow(symbol, provider, bars, h, frame, save=save, path=self.path,
                            now=now or pd.Timestamp(day) + pd.Timedelta(hours=25))

    def test_read_only_and_stale_create_nothing(self):
        self.assertTrue(self.check("2026-12-14", save=False).empty)
        self.assertTrue(self.check("2026-12-14", now="2026-12-16").empty)
        self.assertFalse(self.path.parent.exists())

    def test_first_origin_provider_and_outcome_are_frozen(self):
        first = self.check("2026-12-14", 100.)
        self.assertEqual(first.status.to_list(), ["Pending"])
        again = self.check("2026-12-14", 100., prob=.2)
        pd.testing.assert_frame_equal(first, again)
        pd.testing.assert_frame_equal(first, self.check("2026-12-15", save=False))
        other = self.check("2026-12-15", provider="B")
        self.assertEqual(other.status.to_list(), ["Pending", "Pending"])
        settled = self.check("2026-12-15")
        self.assertEqual(settled.provider.to_list(), ["B", "A"])
        self.assertEqual(settled.status.to_list(), ["Pending", "Verified"])
        self.assertEqual(score(settled).loc["Astra", "hits"], 1)
        self.assertTrue(settled.delayed.isna().all())
        later = self.check("2026-12-18", 90.)
        self.assertEqual(len(later), 3)
        self.assertEqual(later.iloc[-1].outcome_close, 102.)
        pd.testing.assert_frame_equal(later, self.check("2026-12-18", save=False))

    def test_reference_publication_timing_and_flat_weekend(self):
        self.check("2026-12-14", 100., symbol="EUR-USD")
        daily = self.check("2026-12-15", symbol="EUR-USD")
        self.assertEqual(daily.iloc[-1].status, "Check timing")
        self.assertTrue(daily.actual.isna().all())
        self.check("2026-12-18", 100., symbol="XAU-USD")
        monday = self.check("2026-12-21", 100., symbol="XAU-USD")
        self.assertEqual(monday.iloc[-1].actual, 0)

    def test_gap_and_early_revision_remain_excluded(self):
        self.check("2026-12-14", 100.)
        gapped = self.check("2026-12-16", omit="2026-12-15")
        self.assertEqual(gapped.iloc[-1].status, "Gap")
        self.check("2026-12-14", 100., h=3)
        self.check("2026-12-15", h=3, revision=101.)
        revised = self.check("2026-12-17", h=3)
        self.assertEqual(revised.iloc[-1].status, "Revised")
        self.assertTrue(revised.actual.isna().all())
