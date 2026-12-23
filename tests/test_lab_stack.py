import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from lab_audit import net_labels
from lab_models import _cached_fold, fit_candidates, SENTIMENT
from lab_stack import fit_weights, stack_forecasts
from evaluation import _costs


class StackTests(unittest.TestCase):
    def test_exact_cap_and_loss(self):
        hit = np.tile([.8, .7, .3, .1], (60,1))
        w = fit_weights(hit)
        np.testing.assert_allclose(w, [.5,.5,0.,0.], atol=1e-6)
        rng = np.random.default_rng(8)
        examples = rng.uniform(.01, 1., (60,6))
        chosen = fit_weights(examples)
        self.assertAlmostEqual(chosen.sum(), 1.)
        self.assertTrue((chosen >= 0).all() and chosen.max() <= .5000001)
        self.assertLessEqual(-np.log(examples@chosen).mean(), -np.log(examples.mean(1)).mean())

    def test_end_today_and_future_excluded(self):
        dates = pd.date_range("2024-01-01", periods=96)
        outcomes = dates[:-1]+pd.Timedelta(days=7)
        truth = np.ones(len(dates), dtype=int)
        p = {"up":np.tile([.1,.1,.8], (96,1)), "down":np.tile([.8,.1,.1], (96,1)),
             "neutral":np.tile([.45,.1,.45], (96,1))}
        before, weights = stack_forecasts(p, truth, dates, outcomes)
        # First 60 resolved labels end on indices 7..66, so fit at 67.
        np.testing.assert_allclose(weights.iloc[66],1/3)
        np.testing.assert_allclose(weights.iloc[67],[.5,0,.5],atol=1e-6)
        truth[67-7:] = -1
        after, _ = stack_forecasts(p, truth, dates, outcomes)
        np.testing.assert_allclose(before[:68],after[:68])
        with self.assertRaises(ValueError):
            stack_forecasts(p, truth, dates, outcomes[::-1])
        p["up"][7,0] = np.nan
        with self.assertRaises(ValueError):
            stack_forecasts(p, truth, dates, outcomes)

    def test_cost_targets_align_with_actual_fills_and_missing_exit(self):
        bars = pd.DataFrame({"close":[100.,100.2,101.,99.,100.,100.1],"open":[100.]*6},
                            index=pd.date_range("2025-01-01",periods=6))
        dates = bars.index[1:-1]
        for reference in [True,False]:
            b = bars.drop(columns="open") if reference else bars
            labels = net_labels(b,dates,1)
            self.assertEqual(np.isnan(labels[-1]),reference)
            for index, value in enumerate(labels):
                for side in [-1,1]:
                    count, hit, _, _ = _costs([side],np.array([index+1]),b.close.to_numpy(),
                                               None if reference else b.open.to_numpy(),1,365)
                    if count:
                        self.assertEqual(bool(hit),value==side)
                    else:
                        self.assertTrue(np.isnan(value))

    def test_monthly_eligibility_fallback_and_cached_revisions(self):
        index = pd.date_range("2022-01-01",periods=500)
        bars = pd.DataFrame({"close":100+np.sin(np.arange(500)/8)},index=index)
        dates = index[-160:]
        sent = pd.Series(np.sin(np.arange(120)/6),index=index[-120:])
        sent.iloc[-1] = np.nan
        _cached_fold.cache_clear()
        self.addCleanup(_cached_fold.cache_clear)
        preds,_ = fit_candidates(bars,3,dates,("EMA",),sent,cache=True)
        np.testing.assert_array_equal(preds[SENTIMENT][:80],preds["EMA"][:80])
        np.testing.assert_array_equal(preds[SENTIMENT][-1],preds["EMA"][-1])
        self.assertGreater(np.abs(preds[SENTIMENT]-preds["EMA"]).max(),1e-7)
        with patch("lab_models._binary",side_effect=AssertionError("Duplicate refit")):
            fit_candidates(bars,3,dates,("EMA",),sent,cache=True)
        before = _cached_fold.cache_info().misses
        bars.iloc[-1,0] *= 1.1
        fit_candidates(bars,3,dates,("EMA",),sent,cache=True)
        self.assertGreater(_cached_fold.cache_info().misses,before)
