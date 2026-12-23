"""Causality and alignment checks for the optional forecast comparison."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from forecast import WARMUP, run_forecast
from lab_metrics import summarize
from lab_context import CONTEXT_MODELS
from lab_models import BOOSTERS, LIGHT, SENTIMENT, L2_LSTM, fit_candidates, trend_features
from lab_stack import STACKED
from model_lab import (ADAPTIVE, EQUAL, EVALUATION, HALF_LIFE, LOOKBACK, PROBS,
                       REGIME, run_lab)


def prices(n=840):
    rng = np.random.default_rng(314)
    moves = rng.normal(.0004, .015, n)
    moves[::17] = 0
    return pd.DataFrame({"close": 100 * np.exp(moves.cumsum())},
                        index=pd.date_range("2022-01-01", periods=n))


class ModelLabTests(unittest.TestCase):
    def test_boosters_match_a_prefix_and_conserve_probability_mass(self):
        bars = prices()
        dates = bars.index[-16:]
        p, _ = fit_candidates(bars, 7, dates, BOOSTERS)
        subset, _ = fit_candidates(bars.loc[:dates[5]], 7, dates[:6], BOOSTERS)
        for name in BOOSTERS:
            np.testing.assert_allclose(p[name].sum(axis=1), 1., atol=1e-12, rtol=0.)
            np.testing.assert_allclose(p[name][:6], subset[name], atol=1e-10)

    def test_late_sentiment_and_invalid_horizons(self):
        bars = prices()
        late = pd.Series([.5], index=bars.index[-1:])
        predictions, _ = fit_candidates(bars, 1, bars.index[-10:], ("EMA",), late)
        self.assertNotIn(SENTIMENT, predictions)
        for bad in (1.0, True, 0, 2, 8):
            with self.assertRaises(ValueError):
                fit_candidates(bars, bad, bars.index[-10:])

    def test_monthly_training_purges_outcomes_at_and_after_month_start(self):
        bars = prices()
        dates = pd.to_datetime(["2024-03-14", "2024-03-24"])
        start = bars.index.get_loc("2024-03-01")
        # Independent label construction by outcome date. The last usable
        # seven-session move ends on the final February close.
        outcomes = bars.close.diff(7).iloc[WARMUP + 7:start].tail(720)
        with patch("lab_models._binary", side_effect=lambda name, x, y, test:
                   np.full(len(test), .6)) as fit:
            preds, _ = fit_candidates(bars, 7, dates, models=("EMA",))
        fit.assert_called_once()
        _, train, labels, test = fit.call_args.args
        np.testing.assert_array_equal(labels, outcomes.gt(0).astype(int))
        self.assertEqual(len(train), len(outcomes))
        self.assertEqual(len(test), 7 + 24)  # carry seven unlabeled observations
        flat_share = (outcomes.eq(0).sum() + .5) / (outcomes.le(0).sum() + 1)
        np.testing.assert_allclose(preds["EMA"][:, 1], .4 * flat_share)

    def test_later_sentiment_and_prices_cannot_change_earlier_predictions(self):
        bars = prices(420)
        dates = bars.index[-40:]
        cutoff = dates[20]
        sentiment = pd.Series(np.sin(np.arange(len(bars)) / 13), index=bars.index)
        before, _ = fit_candidates(bars, 3, dates, sentiment=sentiment)
        self.assertEqual(set(before), {*LIGHT, SENTIMENT})
        altered = sentiment.copy()
        altered.loc[altered.index > cutoff] *= -1
        after, _ = fit_candidates(bars, 3, dates, sentiment=altered)
        for name in before:
            np.testing.assert_allclose(before[name][:21], after[name][:21], atol=1e-10)
            if name in LIGHT:
                np.testing.assert_allclose(before[name], after[name], atol=1e-10)
        self.assertGreater(np.max(abs(before[SENTIMENT][21:] - after[SENTIMENT][21:])), 1e-6)
        changed = bars.copy()
        changed.loc[changed.index > cutoff, "close"] *= 10
        future, _ = fit_candidates(changed, 3, dates, sentiment=sentiment)
        for name in before:
            np.testing.assert_allclose(before[name][:21], future[name][:21], atol=1e-10)

    def test_walk_forward_matches_a_fresh_run_ending_at_a_historical_origin(self):
        bars = prices()
        h = 7
        forecast = run_forecast(bars, h)
        saved = forecast.predictions.copy()
        with patch("model_lab.summarize", wraps=summarize) as metrics:
            result = run_lab(bars, h, "custom", forecast)
        scored = metrics.call_args.args[3]
        pd.testing.assert_frame_equal(forecast.predictions, saved)
        expected = {"Astra", "Repeat", "Drift", *LIGHT, ADAPTIVE, REGIME, EQUAL,
                    STACKED, *CONTEXT_MODELS, L2_LSTM}
        self.assertEqual(set(scored), expected)
        self.assertEqual(result.first, saved.index[-EVALUATION])
        self.assertEqual(result.last, bars.index[-1])
        self.assertTrue(all(row["n"] == EVALUATION for row in result.metrics))
        json.dumps(result.metrics, allow_nan=False)
        pd.testing.assert_series_equal(scored["Astra"].call, saved.call.tail(EVALUATION))

        day = saved.index[-18]
        prefix = bars.loc[:day]
        then = run_lab(prefix, h, "custom", run_forecast(prefix, h))
        latest = then.latest.set_index("model")[["lower", "flat", "higher"]]
        for name, frame in scored.items():
            with self.subTest(model=name):
                np.testing.assert_allclose(latest.loc[name], frame.loc[day, PROBS].to_numpy(float),
                                           rtol=1e-8, atol=1e-10)

        # Reconstruct today's weights independently. Exclude outcomes that end
        # exactly today, then double the importance of the same market state.
        eligible = saved.index[saved.outcome_date < bars.index[-1]][-LOOKBACK:]
        trend = trend_features(bars.close).trend_state
        same = ((trend.loc[eligible] == trend.iloc[-1])
                & (saved.regime.loc[eligible] == forecast.latest.regime))
        decay = np.exp2(np.arange(1 - LOOKBACK, 1) / HALF_LIFE)
        importance = decay * (1. + same.to_numpy())
        importance *= decay.sum() / importance.sum()
        self.assertEqual(set(result.weights.index),
                         {"Astra", "Repeat", "Drift", "EMA", "Random Forest", L2_LSTM, *CONTEXT_MODELS})
        log_probabilities = []
        for name in result.weights.index:
            rows = scored[name].loc[eligible]
            p = rows[PROBS].to_numpy()[np.arange(LOOKBACK), rows.actual.to_numpy() + 1]
            log_probabilities.append(np.log(p.clip(min=1e-9)))
        scores = np.stack(log_probabilities)
        weights = np.exp(.5 * (scores @ importance) / h)
        np.testing.assert_allclose(result.regime_weights, weights / weights.sum())
        latest = result.latest.set_index("model")[["lower", "flat", "higher"]]
        pool = latest.loc[result.weights.index]
        np.testing.assert_allclose(latest.loc[REGIME], result.regime_weights @ pool)
        np.testing.assert_allclose(latest.loc[STACKED], result.weights @ pool)
        np.testing.assert_allclose(latest.loc[EQUAL], pool.mean())
        adaptive = np.exp(.5 * (scores @ decay) / h)
        np.testing.assert_allclose(latest.loc[ADAPTIVE], (adaptive / adaptive.sum()) @ pool)

    def test_flat_prices_and_short_history(self):
        bars = prices(760).assign(close=100.)
        result = run_lab(bars, 1, "forex", run_forecast(bars, 1, kind="forex"))
        self.assertTrue((result.latest.flat > .5).all())
        self.assertTrue(all(row["calls"] == 0 for row in result.metrics))
        self.assertTrue(np.isfinite(result.weights).all())
        self.assertAlmostEqual(result.weights.sum(), 1.)
        short = bars.iloc[:250]
        with patch("model_lab.fit_candidates") as train, self.assertRaises(ValueError):
            run_lab(short, 1, "custom", run_forecast(short))
        train.assert_not_called()
        for dates in (short.index[25:28], short.index[-10:][::-1], short.index[[-1, -1]]):
            with self.assertRaises(ValueError):
                fit_candidates(short, 1, dates)


if __name__ == "__main__":
    unittest.main()
