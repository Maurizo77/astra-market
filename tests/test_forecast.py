import unittest

import numpy as np
import pandas as pd

from evaluation import evaluate
from forecast import EMBARGO, EXPERTS, MEMORY, WARMUP, features, run_forecast


PROBS = ["down_probability", "flat_probability", "probability"]


def price_series(count=650):
    rng = np.random.default_rng(23)
    index = pd.bdate_range("2020-01-02", periods=count)
    close = 100 * np.exp(rng.normal(0.0005, 0.02, count).cumsum())
    return pd.DataFrame({"close": close}, index=index)


class ForecastTests(unittest.TestCase):
    def test_alignment_probabilities_and_scores(self):
        bars = price_series(250)
        # Include exact ties at all three horizons.
        bars.iloc[-12:] = bars.close.iloc[-12]
        for horizon in (1, 3, 7):
            with self.subTest(horizon=horizon):
                prices = bars.close
                result = run_forecast(bars, horizon)
                p = result.predictions
                expected = (prices.shift(-horizon) / prices - 1).iloc[WARMUP:-horizon]
                self.assertEqual(EMBARGO, 1)
                self.assertEqual(result.train_count, len(expected) - EMBARGO)
                self.assertEqual(len(p), len(expected) // 2)
                self.assertEqual(p.index[-1], bars.index[-1 - horizon])
                np.testing.assert_array_equal(p.outcome_date, bars.index[-len(p):])
                np.testing.assert_allclose(p.forward_return, expected.loc[p.index])
                np.testing.assert_array_equal(p.actual, np.sign(expected.loc[p.index]))
                self.assertEqual(set(p.actual), {-1, 0, 1})
                for cols in (PROBS, ["repeat_down", "repeat_flat", "repeat_probability"],
                             ["drift_down", "drift_flat", "drift_probability"]):
                    for probs in (p[cols].to_numpy(), result.latest[cols].to_numpy(dtype=float)):
                        self.assertTrue(((probs >= 0) & (probs <= 1)).all())
                        np.testing.assert_allclose(probs.sum(axis=-1), 1)
                np.testing.assert_allclose(result.latest[PROBS].astype(float),
                                           [result.down_probability, result.flat_probability,
                                            result.probability])
                direction = p[PROBS].to_numpy().argmax(axis=1) - 1
                np.testing.assert_array_equal(direction, p.forecast_class)
                report = evaluate(p, bars, horizon, crypto=False)
                self.assertAlmostEqual(report.astra.accuracy, (direction == p.actual).mean())
                previous_move = np.sign(prices.diff().loc[p.index])
                self.assertAlmostEqual(report.repeat.accuracy, (previous_move == p.actual).mean())
                target = np.eye(3)[p.actual + 1]
                brier = ((p[PROBS].to_numpy() - target) ** 2).sum(axis=1).mean()
                self.assertAlmostEqual(report.astra.brier, brier)

                # Neither the prior nor ensemble selection may use labels ending today.
                past = expected.iloc[:-1]
                prior = ((past > 0).sum() + .5) / (len(past) + 1.5)
                self.assertAlmostEqual(result.latest.prior_up, prior)
                resolved = p[p.outcome_date < prices.index[-1]].tail(MEMORY)
                losses = resolved[["loss_" + name for name in EXPERTS]].sum().to_numpy()
                weights = np.exp(-.5 * losses / horizon)
                np.testing.assert_allclose(result.weights, weights / weights.sum())
                self.assertEqual(result.call, "Abstain")

    def test_historical_origin_matches_daily_refit_at_each_horizon(self):
        bars = price_series(305)
        # Context dates denote first permitted use. Future observations are deliberately
        # present when computing the historical path, then removed for the daily fit.
        context = pd.DataFrame({"dollar_return": np.sin(np.arange(len(bars)) / 8),
                                "implied_vol": np.arange(len(bars)) % 9}, index=bars.index)
        day = bars.index[278]
        for horizon in (1, 3, 7):
            with self.subTest(horizon=horizon):
                row = run_forecast(bars, horizon, context, "forex").predictions.loc[day]
                prefix = run_forecast(bars.loc[:day], horizon, context.loc[:day], "forex")
                pd.testing.assert_series_equal(row[prefix.latest.index], prefix.latest,
                                               check_exact=False, rtol=1e-9, atol=1e-10)
                self.assertEqual(row.call, prefix.call)
                self.assertEqual(row.reason, prefix.reason)

    def test_future_prices_cannot_change_earlier_estimates(self):
        bars = price_series(280)
        original = run_forecast(bars, 7)
        before = original.predictions
        day = before.index[41]
        bars.loc[bars.index > day, "close"] *= 100
        after = run_forecast(bars, 7).predictions
        columns = original.latest.index
        pd.testing.assert_frame_equal(before.loc[:day, columns], after.loc[:day, columns])
        self.assertNotEqual(before.at[day, "forward_return"], after.at[day, "forward_return"])

    def test_delayed_macro_has_no_effect_before_release(self):
        bars = price_series(280)
        dates = bars.index[-65:]
        macro = pd.DataFrame({"dollar_return": np.arange(len(dates)) * .001,
                              "implied_vol": np.cos(np.arange(len(dates)))}, index=dates)
        x = features(bars.close, macro, kind="forex")
        self.assertTrue(x.loc[x.index < dates[0], macro.columns].isna().all().all())
        self.assertTrue(pd.isna(x.loc[dates[0], "dollar_lead"]))
        self.assertEqual(x.loc[dates[2], "dollar_lead"], macro.dollar_return.iloc[1])
        self.assertTrue(x.loc[dates[14]:, "dollar_correlation"].notna().all())
        base = run_forecast(bars, 1, kind="forex")
        added = run_forecast(bars, 1, context=macro, kind="forex")
        old, new = base.predictions, added.predictions
        pd.testing.assert_frame_equal(old[old.index < dates[0]], new[new.index < dates[0]])
        self.assertGreater(abs(old.probability - new.probability).max(), 1e-5)
        self.assertEqual(added.context_used, tuple(macro.columns))

    def test_one_class_fallback_including_unchanged_closes(self):
        for slope in (0, 1, -1):
            with self.subTest(slope=slope):
                bars = price_series(250)
                bars["close"] = 500 + slope * np.arange(len(bars))
                result = run_forecast(bars)
                probs = result.latest[PROBS].to_numpy(dtype=float)
                self.assertTrue(((0 < probs) & (probs < 1)).all())
                self.assertGreater(probs[slope + 1], .5)
                self.assertTrue(result.predictions.actual.eq(slope).all())
                self.assertTrue(result.predictions.forecast_class.eq(slope).all())
                self.assertTrue(np.isfinite(result.weights).all())
                if slope == 0:
                    self.assertEqual(result.call, "Abstain")
                    self.assertTrue(result.predictions.call.eq("Abstain").all())

    def test_latest_data_and_reproducibility(self):
        bars = price_series(752)
        original = bars.copy()
        first = run_forecast(bars, kind="forex")
        second = run_forecast(bars, kind="forex")
        pd.testing.assert_frame_equal(bars, original)
        self.assertEqual(first.train_count, 720)
        self.assertEqual(first.latest.name, bars.index[-1])
        self.assertEqual(len(first.predictions), 365)
        self.assertEqual(first.probability, second.probability)
        pd.testing.assert_frame_equal(first.predictions, second.predictions)
        p = first.predictions
        # A test period may have no reliable examples of one direction.
        self.assertTrue(set(p.call) <= {"Higher", "Lower", "Abstain"})
        self.assertIn("Abstain", set(p.call))
        self.assertTrue(p.loc[p.uncertainty.eq("High"), "call"].eq("Abstain").all())
        self.assertTrue(p.loc[p.call == "Higher", "probability"].ge(.55).all())
        self.assertTrue(p.loc[p.call == "Lower", "down_probability"].ge(.55).all())
        active = p[p.call != "Abstain"]
        self.assertFalse(active.empty)
        self.assertTrue(active.confidence_n.ge(10).all())
        self.assertTrue(active.confidence.ge(.55).all())
        self.assertTrue(active.probability_gap.ge(.10 - 1e-12).all())
        self.assertTrue(active.log_loss_edge.gt(.005).all())
        self.assertTrue(active.regime_n.ge(18).all())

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
