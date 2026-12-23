"""Conditional accuracy, calibration and fixed-notional fills in Model lab."""
import json
import unittest

import numpy as np
import pandas as pd

from lab_metrics import _paired_calls, summarize
from paper_engine import Rules


def market():
    dates = pd.date_range("2025-01-01", periods=6)
    bars = pd.DataFrame({"close": [91., 100., 110., 110., 90., 95.],
                         "open": [90., 92., 102., 108., 109., 96.]}, index=dates)
    p = pd.DataFrame({
        "down_probability": [0., .8, .85, .8], "probability": [1., .11, .15, .1],
        "flat_probability": [0., .09, 0., .1], "actual": [1, 0, -1, 1],
        "forecast_class": [1, -1, -1, -1], "call": ["Higher", "Abstain", "Lower", "Lower"],
        "outcome_date": dates[2:],
    }, index=dates[1:-1])
    repeat = p.assign(forecast_class=[1, 1, 0, -1], call=["Higher", "Higher", "Abstain", "Lower"])
    return bars, {"Astra": p, "Repeat": repeat, "Drift": p.assign(call="Abstain")}


class PairedMetricsTests(unittest.TestCase):
    def test_fixed_notional_uses_long_and_short_fills_and_excludes_unresolved(self):
        bars, scored = market()
        rows = summarize(bars, 1, True, scored)
        json.dumps(rows, allow_nan=False)
        row, _, idle = rows
        rules = Rules()

        def cashflow(side, entry, exit_price):
            buy = entry * (1 + side*rules.slippage)
            sell = exit_price * (1 - side*rules.slippage)
            return 1000 * (side*(sell - buy) - rules.fee*(buy + sell)) / entry

        self.assertAlmostEqual(row["net_pnl_usd"], cashflow(1, 102, 110)
                               + cashflow(-1, 109, 90) + cashflow(-1, 96, 95))
        self.assertEqual(row["excluded_calls"], 0)
        self.assertEqual(idle["net_pnl_usd"], 0.)
        self.assertIsNone(idle["call_delta"])
        self.assertIsNone(idle["p_call_repeat"])
        delayed = summarize(bars.drop(columns="open"), 1, False, scored)[0]
        self.assertEqual(delayed["excluded_calls"], 1)
        self.assertEqual(delayed["unresolved_calls"], 1)
        self.assertAlmostEqual(delayed["net_pnl_usd"], cashflow(1, 110, 110)
                               + cashflow(-1, 90, 95))

    def test_all_dates_ece_and_conditional_gap(self):
        bars, scored = market()
        row = summarize(bars, 1, True, scored)[0]
        # The 1.00 probability was correct. The other three belong to the
        # same bin including a pass and a realized flat.
        self.assertAlmostEqual(row["ece"], abs(.11 + .15 + .1 - 1.) / 4)
        self.assertAlmostEqual(row["call_delta"], 1/3)
        self.assertEqual(row["call_differences"], 1)
        self.assertIn("30", row["call_test_note"])
        self.assertIsNone(row["call_ci_low"])

    def test_sparse_or_degenerate_comparisons_have_no_inference(self):
        actual = np.ones(180, dtype=int)
        side = actual.copy()
        for disagreement, reason in ((0, "10"), (40, "blocks"), (180, "variation")):
            repeat = actual.copy()
            repeat[:disagreement] = -1
            stats = _paired_calls(side, repeat, actual, 7)
            self.assertIn(reason, stats["call_test_note"])
            for field in ("p_call_repeat", "call_ci_low", "call_ci_high"):
                self.assertIsNone(stats[field])

    def test_replicates_full_session_block_resampling_with_clustered_calls(self):
        rng = np.random.default_rng(207)
        n = 180
        actual = rng.choice([-1, 0, 1], n)
        repeat = rng.choice([-1, 1], n)
        side = rng.choice([-1, 1], n)
        side[np.arange(n) % 17 < 5] = 0
        for h, length in ((1, 7), (7, 14)):
            result = _paired_calls(side, repeat, actual, h)
            self.assertEqual(result, _paired_calls(side, repeat, actual, h))
            self.assertEqual(result["call_block"], length)
            self.assertFalse(result["call_test_note"])
            # Independent implementation using raw date indices. Preserve
            # abstentions within the blocks and filter *after* resampling.
            starts = np.random.default_rng(41).integers(n, size=(1999, (n+length-1)//length))
            index = (starts[:, :, None] + np.arange(length)).reshape(1999, -1)[:, :n] % n
            calls = side[index] != 0
            m = (calls & (side[index] == actual[index])).sum(1)
            r = (calls & (repeat[index] == actual[index])).sum(1)
            delta = ((side == actual)[side != 0].mean() - (repeat == actual)[side != 0].mean())
            gaps = (m - r) / calls.sum(1)
            self.assertAlmostEqual(result["call_delta"], delta)
            np.testing.assert_allclose([result["call_ci_low"], result["call_ci_high"]],
                                       np.percentile(gaps, [2.5, 97.5]))
            extreme = np.sum(abs(gaps-delta) >= abs(delta)-1e-12)
            self.assertAlmostEqual(result["p_call_repeat"], (extreme+1)/2000)
