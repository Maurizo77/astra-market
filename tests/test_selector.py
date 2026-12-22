"""Causal decision tests with exactly known winners and probability errors."""

import unittest

import numpy as np
import pandas as pd

from selector import LOOKBACK, select_forecasts


def inputs(n=210, h=1):
    def votes(up):
        return np.tile([1 - up, 0., up], (n, 1))
    return dict(
        probs={"Astra": votes(.61), "Repeat": votes(.60), "Drift": votes(.59), "EMA": votes(.80)},
        truth=np.ones(n, dtype=int), stop=np.maximum(np.arange(n)-h, 0),
        states=np.full(n, "Rising-Normal", dtype=object), horizon=h, kind="crypto",
        blocked=np.zeros(n, dtype=bool),
    )


class SelectorTests(unittest.TestCase):
    def test_regime_can_reverse_the_winner_and_sparse_states_have_fallbacks(self):
        data = inputs()
        data["states"][1::2] = "Falling-Normal"
        data["truth"][1::2] = -1
        data["probs"]["LSTM"] = data["probs"]["EMA"][:, ::-1]
        data["states"][-2:] = ["Range-Normal", "Rising-High"]
        result = select_forecasts(**data)
        self.assertTrue(result.selected_model.iloc[:LOOKBACK + 1].eq("Astra").all())
        self.assertTrue(result.call.iloc[:LOOKBACK + 1].eq("Abstain").all())
        rise, fall, rare, new = (result.iloc[i] for i in range(-4, 0))
        self.assertEqual((rise.selected_model, fall.selected_model), ("EMA", "LSTM"))
        self.assertEqual(rise.selection_scope, "Trend and volatility")
        self.assertEqual(fall.selection_n, 30)
        self.assertAlmostEqual(rise.score_EMA, -np.log(.8))
        self.assertAlmostEqual(fall.score_LSTM, -np.log(.8))
        self.assertEqual((rare.selection_scope, rare.selection_n), ("Volatility only", LOOKBACK))
        self.assertEqual((new.selection_scope, new.selection_n), ("All conditions", LOOKBACK))
        self.assertEqual(new.call, "Abstain")
        self.assertEqual(new.confidence_n, 0)
        self.assertEqual(new.confidence, .5)

    def test_dropped_challenger_is_still_measured_and_can_return(self):
        data = inputs()
        data["probs"]["EMA"][:100] = [.90, 0., .10]
        result = select_forecasts(**data)
        # Two periods of poor outcomes. At 131 only the older period remains poor.
        self.assertEqual(result.excluded_models.iloc[100], "EMA")
        self.assertEqual(result.weight_EMA.iloc[100], 0)
        self.assertEqual(result.excluded_models.iloc[131], "")
        self.assertAlmostEqual(result.score_EMA.iloc[131], -np.log([.10, .80]).mean())
        self.assertEqual(result.weight_EMA.iloc[161], 1)
        self.assertEqual(result.selected_model.iloc[161], "EMA")
        self.assertTrue((result.filter(like="weight_").sum(axis=1) == 1).all())

    def test_embargoed_gap_cannot_create_two_bad_periods(self):
        data = inputs(h=7)
        end = data["stop"][-1]
        # Two 27-origin blocks separated by six origins for seven-session labels.
        data["probs"]["EMA"][end - 60:end - 27] = [.99, 0., .01]
        row = select_forecasts(**data).iloc[-1]
        self.assertEqual(row.excluded_models, "")
        data["probs"]["EMA"][end - 27:end] = [.99, 0., .01]
        self.assertEqual(select_forecasts(**data).excluded_models.iloc[-1], "EMA")

    def test_current_or_unresolved_outcomes_cannot_change_any_past_decision(self):
        for h in (1, 3, 7):
            with self.subTest(horizon=h):
                data = inputs(h=h)
                prior = select_forecasts(**data)
                today = 183
                # Includes the label ending exactly today and all later labels.
                data["truth"][today - h:] = -1
                data["states"][today + 1:] = "Falling-High"
                data["probs"]["EMA"][today + 1:] = [.99, 0., .01]
                changed = select_forecasts(**data)
                pd.testing.assert_frame_equal(prior.loc[:today], changed.loc[:today])
                self.assertNotEqual(prior.score_EMA.iloc[today+1], changed.score_EMA.iloc[today+1])

    def test_no_trade_filters_confidence_and_reference_rate_margin(self):
        data = inputs(h=3)
        row = select_forecasts(**data).iloc[-1]
        self.assertEqual(row.call, "Higher")
        self.assertEqual(row.confidence_hits, row.confidence_n)
        self.assertAlmostEqual(row.confidence, (90 + 15) / (90 + 30))
        data["blocked"][-1] = True
        self.assertEqual(select_forecasts(**data).call.iloc[-1], "Abstain")
        data["blocked"][-1] = False
        for name in ("Astra", "Drift", "Repeat"):
            data["probs"][name][-1] = [.85, 0., .15]
        row = select_forecasts(**data).iloc[-1]
        self.assertEqual(row.call, "Abstain")
        self.assertEqual(row.agreement, .25)
        self.assertIn("majority", row.reason)
        data = inputs()
        data["probs"]["Repeat"][:] = [.201, 0., .799]
        self.assertEqual(select_forecasts(**data).call.iloc[-1], "Higher")
        for kind in ("forex", "metal"):
            data["kind"] = kind
            row = select_forecasts(**data).iloc[-1]
            self.assertEqual(row.call, "Abstain")
            self.assertIn("advantage", row.reason)

    def test_streaks_of_wrong_calls_or_a_flat_prediction_block_a_signal(self):
        data = inputs()
        data["truth"][-45:] = -1
        for p in data["probs"].values():
            p[:] = [.35, 0., .65]
        row = select_forecasts(**data).iloc[-1]
        self.assertLess(row.confidence, .55)
        self.assertIn("reliability", row.reason)
        self.assertEqual(row.call, "Abstain")
        for p in data["probs"].values():
            p[-1] = [.1, .8, .1]
        row = select_forecasts(**data).iloc[-1]
        self.assertEqual((row.forecast_class, row.call, row.reason), (0, "Abstain", "Flat is most likely"))

    def test_invalid_inputs_fail_closed(self):
        for key, bad in (("horizon", True), ("horizon", 2), ("kind", "unknown"),
                         ("states", [None]*210), ("stop", np.arange(210)+1),
                         ("stop", np.zeros(210)), ("truth", np.full(210, 2)),
                         ("blocked", np.full(210, np.nan))):
            data = inputs()
            data[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                select_forecasts(**data)
        for vector in ([.5, .5, .5], [0, -.1, 1.1], [np.nan, .1, .9]):
            data = inputs()
            data["probs"]["EMA"][-1] = vector
            with self.assertRaises(ValueError):
                select_forecasts(**data)
