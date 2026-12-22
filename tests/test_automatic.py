"""End-to-end checks for the strategy shared by daily forecasts and paper trading."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from automatic import automatic_forecast, select_from_candidates
from evaluation import evaluate
from forecast import reliability_text, run_forecast
from model_lab import EVALUATION, PROBS


class AutomaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(137)
        changes = rng.normal(0., .01, 825)
        changes[::21] = 0
        cls.bars = pd.DataFrame({"close": 100*np.exp(changes.cumsum())},
                                index=pd.bdate_range("2021-01-01", periods=len(changes)))
        cls.base = run_forecast(cls.bars, 7, kind="forex")

    def test_seven_session_historical_record_matches_an_independent_as_of_fit(self):
        saved = self.base.predictions.copy()
        result = automatic_forecast(self.bars, 7, "forex", self.base)
        pd.testing.assert_frame_equal(self.base.predictions, saved)
        self.assertEqual(set(result.weights.index),
                         {"Astra", "Repeat", "Drift", "EMA", "Random Forest", "LSTM",
                          "XGBoost", "LightGBM", "CatBoost"})
        self.assertEqual(result.weights.idxmax(), result.latest.selected_model)
        self.assertEqual(result.weights.sum(), 1.)
        history = result.predictions
        self.assertEqual(len(history), EVALUATION)
        self.assertTrue(history.index.equals(saved.index[-EVALUATION:]))
        self.assertEqual(history.outcome_date.iloc[-1], self.bars.index[-1])
        self.assertTrue(np.isfinite(evaluate(history, self.bars, 7, False).astra.log_loss))
        origin = history.index[-18]
        prefix = self.bars.loc[:origin]
        earlier = automatic_forecast(prefix, 7, "forex", run_forecast(prefix, 7, kind="forex"))
        # Compare model scores, confidence, abstention, winner and exclusions too.
        pd.testing.assert_series_equal(earlier.latest, history.loc[origin, earlier.latest.index],
                                       check_exact=False, atol=1e-9, rtol=1e-9)
        self.assertFalse({"actual", "forward_return", "outcome_date"}.intersection(earlier.latest.index))
        for prefix in ("repeat_", "drift_"):
            columns = [prefix + s for s in ("down", "flat", "probability")]
            np.testing.assert_allclose(history[columns], saved[columns].tail(EVALUATION))

    def test_stale_suppresses_latest_call_without_rewriting_resolved_history(self):
        current = select_from_candidates(self.bars, 7, "forex", self.base, {})
        delayed = select_from_candidates(self.bars, 7, "forex", self.base, {}, stale=True)
        pd.testing.assert_frame_equal(current.predictions, delayed.predictions)
        self.assertEqual(delayed.call, "Abstain")
        self.assertIn("Feed delay", delayed.reason)
        self.assertEqual(delayed.latest.reason, delayed.reason)
        self.assertEqual(delayed.probability, current.probability)

    def test_rejects_a_changed_history_or_wrong_horizon_before_fitting(self):
        shuffled = self.base.predictions.copy()
        shuffled.iloc[-1, shuffled.columns.get_loc("outcome_date")] = shuffled.index[-1]
        invalid = replace(self.base, predictions=shuffled)
        revised = self.bars.copy()
        revised.iloc[-1, 0] *= 1.01
        with patch("automatic.fit_candidates") as train:
            for bars, h, base in ((self.bars, 1, self.base), (self.bars, 7, invalid),
                                  (revised, 7, self.base), (self.bars.iloc[::-1], 7, self.base)):
                with self.assertRaises(ValueError):
                    automatic_forecast(bars, h, "crypto", base)
            train.assert_not_called()
        with self.assertRaises(ValueError):
            select_from_candidates(self.bars, 7, "forex", self.base, {"Repeat": None})
        for price in (0., -1., np.nan, np.inf):
            revised.iloc[0, 0] = price
            with self.assertRaises(ValueError):
                select_from_candidates(revised, 7, "forex", self.base, {})

    def test_missing_challenger_does_not_silently_change_the_strategy(self):
        with patch("automatic.fit_candidates", return_value=({}, {})), self.assertRaises(RuntimeError):
            automatic_forecast(self.bars, 7, "crypto", self.base)

    def test_classic_confidence_uses_prior_resolutions_and_probability_band(self):
        row = self.base.latest
        direction = row[PROBS].to_numpy(float).argmax()-1
        strong = row[PROBS].max() >= .55
        sample = self.base.predictions.iloc[-91:-1]
        self.assertLess(sample.outcome_date.max(), row.name)
        mask = ((sample.regime == row.regime) & (sample.forecast_class == direction)
                & ((sample[PROBS].max(axis=1) >= .55) == strong))
        n = mask.sum()
        hit = (sample.loc[mask, "actual"] == direction).sum()
        confidence, cases = row.confidence, row.confidence_n
        self.assertEqual(cases, n)
        self.assertAlmostEqual(confidence, (hit + 35) / (n + 70))

    def test_prior_only_and_very_small_samples_stay_unscored_on_screen(self):
        self.assertEqual(reliability_text(.5, 0), "Insufficient history")
        self.assertEqual(reliability_text(.69, 9), "Insufficient history")
        self.assertEqual(reliability_text(.58, 10), "58.0%")
