"""Independent checks of the forecast, calibration and execution diagnostics."""

from math import erfc, sqrt
import unittest

import numpy as np
import pandas as pd

from evaluation import evaluate
from forecast import run_forecast
from paper_engine import Rules


def sample(close, h=1, opens=None):
    bars = pd.DataFrame({"close": close}, index=pd.bdate_range("2021-04-06", periods=len(close)))
    if opens is not None:
        bars["open"] = opens
    p = pd.DataFrame(index=bars.index[1:-h])
    p["outcome_date"] = bars.index[h+1:]
    p["forward_return"] = bars.close.shift(-h) / bars.close - 1
    p["actual"] = np.sign(p.forward_return)
    p["call"] = "Abstain"
    p["probability"], p["flat_probability"], p["down_probability"] = .45, .10, .45
    for name in ("drift_", "repeat_"):
        p[name + "down"], p[name + "flat"], p[name + "probability"] = .10, .10, .80
    return p, bars


class EvaluationTests(unittest.TestCase):
    def test_uses_raw_repeat_direction_and_counts_flats_separately(self):
        p, bars = sample([105, 100, 110, 110, 95, 105])
        p["call"] = ["Higher", "Abstain", "Lower", "Lower"]
        probs = np.array([[.1, .1, .8], [.15, .7, .15], [.6, .1, .3], [.6, .1, .3]])
        p[["down_probability", "flat_probability", "probability"]] = probs
        report = evaluate(p, bars, 1, False)
        self.assertEqual(report.astra.accuracy, .75)
        self.assertEqual(report.repeat.accuracy, 0)
        self.assertEqual(report.drift.accuracy, .5)
        self.assertEqual(report.repeat.log_loss, report.drift.log_loss)
        self.assertEqual(report.calls, 3)
        self.assertEqual(report.coverage, .75)
        self.assertAlmostEqual(report.conditional_accuracy, 2 / 3)
        brier = ((probs - np.eye(3)[[2, 1, 0, 2]]) ** 2).sum(axis=1)
        self.assertAlmostEqual(report.astra.brier, brier.mean())
        self.assertAlmostEqual(report.conditional_brier, brier[[0, 2, 3]].mean())
        self.assertAlmostEqual(report.astra.log_loss, -np.log([.8, .7, .6, .3]).mean())
        self.assertAlmostEqual(report.conditional_log_loss, -np.log([.8, .6, .3]).mean())
        self.assertIsNone(report.p_repeat)
        self.assertIsNone(report.p_drift)

    def test_calibration_slope_and_ece_up_versus_rest(self):
        p, bars = sample([100, 100, 101, 100, 99, 99, 100, 101, 102, 102])
        # The first four outcomes include one rise, the next four include three.
        p["probability"] = np.repeat([.25, .75], 4)
        p["down_probability"] = .90 - p.probability
        report = evaluate(p, bars, 1, False)
        self.assertAlmostEqual(report.astra.slope, 1, places=6)
        self.assertAlmostEqual(report.astra.ece, 0)
        self.assertEqual(report.strong_count, 4)
        self.assertEqual(report.strong_mean, .75)
        self.assertEqual(report.strong_hit_rate, .75)
        self.assertIsNone(report.drift.slope)
        self.assertAlmostEqual(report.drift.ece, .30)

    def test_no_calls_and_flat_results_do_not_suggest_a_return(self):
        p, bars = sample([100] * 90)
        p["flat_probability"], p["probability"], p["down_probability"] = 1., 0., 0.
        report = evaluate(p, bars, 1, False)
        self.assertEqual(report.astra.accuracy, 1)
        self.assertEqual(report.astra.brier, 0)
        self.assertEqual(report.repeat.accuracy, 1)
        self.assertEqual(report.repeat.trades, 0)
        self.assertEqual(report.coverage, 0)
        self.assertEqual(report.strong_count, 0)
        self.assertEqual(report.trades, 0)
        for value in (report.conditional_accuracy, report.conditional_brier, report.conditional_log_loss,
                      report.sharpe, report.mean_net_return, report.net_hit_rate, report.strong_mean,
                      report.strong_hit_rate, report.p_repeat, report.p_drift, report.astra.slope):
            self.assertIsNone(value)

    def test_fills_at_next_open_and_sharpe_includes_idle_sessions(self):
        p, bars = sample([100, 200, 102, 99, 999], opens=[30, 50, 100, 100, 100])
        p["call"] = ["Higher", "Lower", "Abstain"]
        report = evaluate(p, bars, 1, True)
        # Independent fill calculations for one unit of notional at the entry quote.
        fee, slip = Rules().fee, Rules().slippage
        buy = (1 + slip) * (1 + fee)
        sell = (1 - slip) * (1 - fee)
        long, short = 1.02 * sell - buy, sell - .99 * buy
        self.assertEqual(report.trades, 2)
        self.assertAlmostEqual(report.mean_net_return, (long + short) / 2)
        self.assertEqual(report.net_hit_rate, 1.)
        daily = np.array([long, short, 0.])
        self.assertAlmostEqual(report.sharpe, sqrt(365) * daily.mean() / daily.std(ddof=1))

    def test_close_only_proxy_waits_and_skips_unresolved_trade(self):
        p, bars = sample([100, 100, 200, 200.2, 400])
        p["call"] = ["Higher", "Abstain", "Higher"]
        report = evaluate(p, bars, 1, False)
        self.assertIn("Delayed", report.cost_basis)
        self.assertEqual(report.calls, 2)
        self.assertEqual(report.trades, 1)
        self.assertLess(report.mean_net_return, 0)  # 0.1% gain cannot cover costs.
        self.assertEqual(report.net_hit_rate, 0)
        self.assertIsNone(report.sharpe)

    def test_nonoverlapping_trades_and_no_reinvestment_while_open(self):
        p, bars = sample([100] * 10, h=3, opens=[100] * 10)
        p["call"] = "Higher"
        result = evaluate(p, bars, 3, True)
        self.assertEqual(result.calls, 6)
        self.assertEqual(result.trades, 2)
        self.assertAlmostEqual(result.mean_net_return, -2 * (Rules().slippage + Rules().fee))
        self.assertEqual(result.net_hit_rate, 0)

    def test_hac_matches_direct_bartlett_covariance(self):
        rng = np.random.default_rng(123)
        p, bars = sample(np.exp(rng.normal(0, .015, 120).cumsum()), h=7)
        report = evaluate(p, bars, 7, False)
        diff = np.where(p.actual == 1, np.log(.80 / .45),
                        np.where(p.actual == -1, np.log(.10 / .45), 0.))
        ix = np.arange(len(diff))
        # 13 included lags for h=7. No assumption of independent forecast errors.
        kernel = np.maximum(1 - np.abs(ix[None, :] - ix[:, None]) / 14, 0)
        residual = diff - diff.mean()
        se = np.sqrt(residual @ kernel @ residual) / len(diff)
        expected = erfc(abs(diff.mean()) / (sqrt(2) * se))
        self.assertAlmostEqual(report.p_repeat, expected)
        self.assertAlmostEqual(report.p_drift, expected)

    def test_alignment_and_data_errors(self):
        p, bars = sample([100, 101, 102, 102, 103, 104])
        for bad in (p.iloc[0:0], p.drop(p.index[1]), p.assign(outcome_date=p.index),
                    p.assign(actual=1), p.assign(call="Unexpected"), p.assign(drift_flat=np.nan),
                    p.assign(repeat_flat=-1), p.assign(probability=.65)):
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                evaluate(bad, bars, 1, False)
        with self.assertRaises(ValueError):
            evaluate(p, bars.assign(open=0.), 1, True)

    def test_forecast_output_contract(self):
        p, bars = sample(100 + np.sin(np.arange(260) / 6))
        preds = run_forecast(bars, 7).predictions
        before = preds.copy()
        report = evaluate(preds, bars, 7, False)
        self.assertAlmostEqual(report.astra.accuracy, (preds.forecast_class == preds.actual).mean())
        self.assertAlmostEqual(report.repeat.log_loss, preds["loss_Repeat"].mean())
        self.assertAlmostEqual(report.drift.log_loss, preds["loss_Drift"].mean())
        pd.testing.assert_frame_equal(preds, before)
