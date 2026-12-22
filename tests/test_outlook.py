"""Distribution, timing, and signal suppression tests with deterministic prices."""
import unittest
import numpy as np
import pandas as pd

from forecast import run_forecast
from outlook import _distribution, add_outlook


def sample_frame(dates):
    return pd.DataFrame(dict(down_probability=.25, flat_probability=.05, probability=.70,
                             confidence=.70, confidence_n=23, call="Higher", reason="Passed"),
                        index=dates)


class OutlookTests(unittest.TestCase):
    def setUp(self):
        t = pd.date_range("2023-01-01", periods=600)
        self.close = pd.Series(100 * np.exp(np.cumsum(
            np.random.default_rng(12).normal(0., .02, len(t)))), index=t)

    def test_exact_direction_mixture_and_zero_atom(self):
        moves = np.array([[-.02, .04, 0., .04, -.02]] * 2)
        valid = np.ones_like(moves, dtype=bool)
        dist = _distribution(moves, valid, valid, np.array([[.25, .10, .65], [.03, .94, .03]]))
        self.assertAlmostEqual(dist["expected_move"][0], .25 * .02 + .65 * .04)
        self.assertAlmostEqual(dist["expected_return"][0], .65 * .04 - .25 * .02)
        np.testing.assert_allclose(dist["return_p10"], [-.02, 0.])
        np.testing.assert_allclose(dist["return_p90"], [.04, 0.])

    def test_embargo_counts_only_prior_labels_and_no_future_prices(self):
        dates = self.close.index[425:445]
        for h in (1, 3, 7):
            history = add_outlook(self.close, h, sample_frame(dates))
            prefix = self.close.loc[:dates[-1]]
            last = add_outlook(prefix, h, sample_frame(dates[-1:]))
            pd.testing.assert_series_equal(last.iloc[0], history.iloc[-1])
            valid = (prefix.shift(-h) / prefix - 1).iloc[:-h-1].tail(365)
            self.assertEqual(last.up_sample.iloc[0], int((valid > 0).sum()))
            self.assertEqual(last.down_sample.iloc[0], int((valid < 0).sum()))
            self.assertTrue(history.expected_return.abs().le(history.expected_move + 1e-12).all())
            self.assertTrue(history.return_p10.le(history.return_p90).all())
            self.assertTrue(history.return_p10.ge(-1).all())

    def test_one_sided_history_and_flat_market_produce_no_trade(self):
        for step in (0., .1):
            prices = pd.Series(100 + step * np.arange(len(self.close)), index=self.close.index)
            row = add_outlook(prices, 1, sample_frame(prices.index[-1:])).iloc[0]
            self.assertEqual(row.call, "Abstain")
            self.assertEqual(row.uncertainty, "High")
            if step == 0:
                self.assertEqual((row.expected_return, row.expected_move, row.return_p90), (0., 0., 0.))

    def test_ambiguity_low_support_surge_and_disagreement_suppress_signals(self):
        frame = sample_frame(self.close.index[-1:])
        self.assertEqual(add_outlook(self.close, 1, frame).call.iloc[0], "Higher")
        falling = frame.assign(probability=.25, down_probability=.70, call="Lower")
        self.assertEqual(add_outlook(self.close, 1, falling).call.iloc[0], "Lower")
        self.assertEqual(add_outlook(self.close, 1, falling.assign(confidence_n=2)).call.iloc[0],
                         "Abstain")
        for change in ({"confidence_n": 9}, {"confidence": .51}, {"agreement": .5},
                       {"down_probability": .47, "probability": .48}):
            row = add_outlook(self.close, 1, frame.assign(**change)).iloc[0]
            self.assertEqual(row.call, "Abstain")
            self.assertEqual(row.uncertainty, "High")
            self.assertNotEqual(row.uncertainty_reason, "")
        volatile = self.close.copy()
        volatile.iloc[-1] *= 3
        row = add_outlook(volatile, 1, frame).iloc[0]
        self.assertEqual(row.call, "Abstain")
        self.assertIn("surged", row.reason)
        self.assertEqual(add_outlook(self.close, 1, frame.assign(call="Abstain")).call.iloc[0],
                         "Abstain")

    def test_current_decision_and_every_backtest_obey_same_uncertainty_rule(self):
        result = run_forecast(self.close.to_frame("close"), 3)
        self.assertEqual((result.call, result.reason), (result.latest.call, result.latest.reason))
        scores = result.predictions
        high = scores.uncertainty.eq("High")
        self.assertTrue(high.any())
        self.assertTrue(scores.loc[high, "call"].eq("Abstain").all())
        self.assertTrue(scores.expected_move.ge(0).all())
        self.assertTrue(scores.trend_state.isin(["Rising", "Falling", "Range"]).all())
