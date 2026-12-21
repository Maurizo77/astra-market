"""Check fair alignment and costs for research-only comparisons."""

import json
import unittest

import numpy as np
import pandas as pd

from evaluation import evaluate
from forecast import run_forecast
from lab_metrics import summarize


def examples():
    dates = pd.bdate_range("2023-01-02", periods=6)
    bars = pd.DataFrame({"close": [105, 100, 110, 110, 95, 105],
                         "open": [105, 105, 100, 110, 110, 105]}, index=dates)
    astra = pd.DataFrame({
        "actual": [1, 0, -1, 1], "forecast_class": [1, 0, -1, -1],
        "down_probability": [.1, .15, .6, .6], "flat_probability": [.1, .7, .1, .1],
        "probability": [.8, .15, .3, .3], "outcome_date": dates[2:],
        "call": ["Higher", "Abstain", "Lower", "Lower"],
    }, index=dates[1:-1])
    repeat = astra.assign(forecast_class=[-1, 1, 0, -1],
                          call=["Lower", "Higher", "Abstain", "Lower"])
    return bars, {"Astra": astra, "Repeat": repeat, "Drift": astra.assign(call="Abstain")}


class LabMetricsTests(unittest.TestCase):
    def test_distinguishes_calls_costs_and_raw_repeat_even_on_flats(self):
        bars, scored = examples()
        rows = summarize(bars, 1, True, scored)
        json.dumps(rows, allow_nan=False)
        self.assertEqual([row["model"] for row in rows], list(scored))
        astra, repeat, drift = rows
        self.assertEqual(astra["n"], 4)
        self.assertEqual(astra["accuracy"], .75)
        self.assertEqual(astra["calls"], 3)
        self.assertEqual(astra["coverage"], .75)
        self.assertEqual(astra["call_accuracy"], 2 / 3)
        self.assertEqual(astra["repeat_on_calls"], 0.)
        self.assertEqual(astra["trades"], 3)
        self.assertEqual(astra["wins"], 2)
        self.assertEqual(astra["net_hit_rate"], 2 / 3)
        self.assertEqual(repeat["accuracy"], 0.)
        self.assertEqual(repeat["log_loss"], astra["log_loss"])
        self.assertAlmostEqual(astra["log_loss"], -np.log([.8, .7, .6, .3]).mean())
        self.assertEqual(drift["trades"], 0)
        self.assertEqual(drift["wins"], 0)
        for key in ("net_hit_rate", "mean_net_return", "sharpe", "call_accuracy",
                    "repeat_on_calls", "p_astra", "p_drift", "p_repeat"):
            self.assertIsNone(drift[key])
        # Reference rates enter one session later. The final signal cannot resolve.
        reference = summarize(bars.drop(columns="open"), 1, False, scored)[0]
        self.assertEqual(reference["trades"], 2)
        self.assertEqual(reference["wins"], 0)

    def test_dashboard_parity_and_paired_tests_on_seven_session_forecasts(self):
        rng = np.random.default_rng(823)
        bars = pd.DataFrame({"close": 100 * np.exp(rng.normal(0, .01, 400).cumsum())},
                            index=pd.bdate_range("2022-01-01", periods=400))
        p = run_forecast(bars, 7).predictions.tail(180)
        report = evaluate(p, bars, 7, False)
        scored = {"Astra": p, "Candidate": p.copy()}
        for prefix in ("repeat", "drift"):
            probs = p[[prefix + "_down", prefix + "_flat", prefix + "_probability"]]
            direction = (np.sign(bars.close.diff().loc[p.index]).to_numpy() if prefix == "repeat"
                         else probs.to_numpy().argmax(axis=1) - 1)
            scored[prefix.title()] = p.assign(
                down_probability=probs.iloc[:, 0], flat_probability=probs.iloc[:, 1],
                probability=probs.iloc[:, 2], forecast_class=direction,
                call=np.select([direction == 1, direction == -1], ["Higher", "Lower"], "Abstain"))
        rows = summarize(bars, 7, False, scored)
        json.dumps(rows, allow_nan=False)
        astra, candidate, repeat, drift = rows
        for row, score in [(astra, report.astra), (candidate, report.astra),
                           (repeat, report.repeat), (drift, report.drift)]:
            for field in ("accuracy", "brier", "log_loss", "trades", "net_hit_rate",
                          "mean_net_return", "sharpe"):
                self.assertEqual(row[field], getattr(score, field))
        self.assertIsNone(candidate["p_astra"])
        self.assertAlmostEqual(candidate["p_repeat"], report.p_repeat)
        self.assertAlmostEqual(candidate["p_drift"], report.p_drift)
        self.assertAlmostEqual(repeat["p_astra"], report.p_repeat)
        self.assertAlmostEqual(drift["p_astra"], report.p_drift)

    def test_rejects_noncomparable_results(self):
        bars, scored = examples()
        p = scored["Astra"]
        for bad in (p.iloc[1:], p.iloc[::-1], p.assign(outcome_date=p.index), p.assign(actual=1),
                    p.assign(forecast_class=2), p.assign(call="Unknown"), p.assign(probability=.1),
                    p.assign(probability=np.nan), p.assign(flat_probability=-.1)):
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                summarize(bars, 1, False, {**scored, "Candidate": bad})
        with self.assertRaises(ValueError):
            summarize(bars.assign(open=0.), 1, False, scored)
        with self.assertRaises(ValueError):
            summarize(bars, 1, False, {**scored, "Repeat": p})
        with self.assertRaises(ValueError):
            summarize(bars, 1, False, {"Astra": p})


if __name__ == "__main__":
    unittest.main()
