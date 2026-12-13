import unittest

import numpy as np
import pandas as pd

from forecast import run_forecast


def price_series(count=650):
    rng = np.random.default_rng(23)
    index = pd.bdate_range("2020-01-02", periods=count)
    close = 100 * np.exp(rng.normal(0.0005, 0.02, count).cumsum())
    return pd.DataFrame({"close": close}, index=index)


class ForecastTests(unittest.TestCase):
    def test_alignment_probabilities_and_scores(self):
        for horizon in (1, 3, 7):
            with self.subTest(horizon=horizon):
                bars = price_series(250)
                prices = bars.close
                result = run_forecast(bars, horizon)
                p = result.predictions
                self.assertEqual(result.train_count, len(bars) - 21 - horizon)
                self.assertEqual(len(p), result.train_count // 2)
                self.assertEqual(p.index[-1], bars.index[-1 - horizon])
                expected = (prices.shift(-horizon) / prices - 1).iloc[21:-horizon]
                np.testing.assert_allclose(p.forward_return, expected.loc[p.index])
                np.testing.assert_array_equal(p.actual, expected.loc[p.index] > 0)
                self.assertAlmostEqual(result.baseline_probability, (expected > 0).mean())
                self.assertTrue(0 <= result.probability <= 1)
                self.assertTrue(np.isfinite(result.feature_importance).all())
                for col in ["probability", "baseline_probability"]:
                    self.assertTrue(p[col].between(0, 1).all())
                self.assertAlmostEqual(result.accuracy, ((p.probability >= 0.5) == p.actual).mean())
                self.assertAlmostEqual(result.baseline_accuracy, p.actual.mean())
                self.assertAlmostEqual(result.brier, ((p.probability - p.actual) ** 2).mean())
                self.assertAlmostEqual(
                    result.baseline_brier, ((p.baseline_probability - p.actual) ** 2).mean()
                )

    def test_block_start_matches_refit_on_data_available_that_day(self):
        bars = price_series()
        for horizon in (1, 3, 7):
            with self.subTest(horizon=horizon):
                predictions = run_forecast(bars, horizon).predictions
                for day, row in predictions.iloc[[0, 30]].iterrows():
                    prefix = run_forecast(bars.loc[:day], horizon)
                    self.assertAlmostEqual(row.probability, prefix.probability)
                    self.assertAlmostEqual(row.baseline_probability, prefix.baseline_probability)

    def test_future_prices_cannot_change_earlier_estimates(self):
        bars = price_series()
        before = run_forecast(bars, 7).predictions
        day = before.index[41]
        bars.loc[bars.index > day, "close"] *= 100
        after = run_forecast(bars, 7).predictions
        columns = ["probability", "baseline_probability"]
        pd.testing.assert_frame_equal(before.loc[:day, columns], after.loc[:day, columns])
        self.assertNotEqual(before.at[day, "forward_return"], after.at[day, "forward_return"])

    def test_one_class_fallback_including_unchanged_closes(self):
        for slope in (0, 1, -1):
            with self.subTest(slope=slope):
                bars = price_series(250)
                bars["close"] = 500 + slope * np.arange(len(bars))
                result = run_forecast(bars)
                self.assertEqual(result.baseline_probability, float(slope > 0))
                self.assertTrue(0 < result.probability < 1)
                self.assertEqual(result.probability > 0.5, slope > 0)
                self.assertEqual(result.accuracy, 1.0)
                self.assertTrue((result.feature_importance == 0).all())

    def test_latest_data_and_reproducibility(self):
        bars = price_series(1200)
        original = bars.copy()
        first = run_forecast(bars)
        second = run_forecast(bars)
        pd.testing.assert_frame_equal(bars, original)
        self.assertEqual(len(first.predictions), 365)
        self.assertEqual(first.probability, second.probability)
        pd.testing.assert_frame_equal(first.predictions, second.predictions)

    def test_invalid_horizons(self):
        bars = price_series()
        for horizon in (0, -1, 2, True, 1.0, "7", None):
            with self.subTest(horizon=horizon), self.assertRaises(ValueError):
                run_forecast(bars, horizon)

    def test_bad_data(self):
        bars = price_series()
        cases = [
            bars.head(249),
            bars.drop(columns="close"),
            bars.iloc[::-1],
            bars.reset_index(),
            pd.concat([bars, bars.tail(1)]),
        ]
        for bad in (np.nan, np.inf, -1, 0, "abc", True):
            cases.append(bars.assign(close=bad))
        for i, case in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                run_forecast(case)


if __name__ == "__main__":
    unittest.main()
