"""Purged contextual challengers, publication alignment and incremental caching."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from forecast import WARMUP
import lab_context as lab


def fixture():
    dates = pd.date_range("2023-01-01", "2024-02-29")
    rng = np.random.default_rng(1023)
    changes = rng.normal(0, .01, len(dates))
    changes[::19] = 0.
    bars = pd.DataFrame({"close": 100 * np.exp(changes.cumsum()),
                         "volume": rng.uniform(1000, 3000, len(dates))}, index=dates)
    context = pd.DataFrame({"dollar_return": rng.normal(0, .02, len(dates)),
                            "btc_basis": rng.normal(0, .01, len(dates))}, index=dates)
    return bars, context


class ContextLabTests(unittest.TestCase):
    def test_future_price_and_macro_changes_do_not_change_prior_predictions(self):
        bars, context = fixture()
        dates = bars.index[-60:]
        day = dates[37]
        first = lab.context_candidates(bars, 7, dates, context, cache=False)
        then = lab.context_candidates(bars.loc[:day], 7, dates[:38], context.loc[:day], cache=False)
        context.loc[context.index > day, "dollar_return"] = 99.
        context.loc[context.index > day, "yield_10y"] = 47.
        shock = lab.context_candidates(bars, 7, dates, context, cache=False)
        bars.loc[bars.index > day, "close"] *= 10.
        later = lab.context_candidates(bars, 7, dates, context, cache=False)
        for name, p in first.items():
            np.testing.assert_allclose(p[:38], then[name], atol=1e-10)
            np.testing.assert_allclose(p[:38], shock[name][:38], atol=1e-10)
            np.testing.assert_allclose(p[:38], later[name][:38], atol=1e-10)
            np.testing.assert_allclose(p.sum(axis=1), 1., rtol=0., atol=1e-12)
        self.assertGreater(np.max(abs(first[lab.CONTEXT_EMA]-shock[lab.CONTEXT_EMA])), 1e-6)

    def test_purge_and_train_only_scaling(self):
        bars, context = fixture()
        h = 3
        days = pd.to_datetime(["2024-02-18", "2024-02-26"])
        month_start = bars.index.get_loc("2024-02-01")
        outcomes = bars.close.diff(h).iloc[WARMUP+h:month_start]
        with patch("lab_context._binary", side_effect=lambda name, train, labels, test:
                   np.full(len(test), .55)) as model:
            lab.context_candidates(bars, h, days, context, cache=False)
        self.assertEqual(model.call_count, 2)
        _, train, labels, test = model.call_args.args
        np.testing.assert_array_equal(labels, outcomes.gt(0).astype(int))
        self.assertEqual(len(test), 2)
        np.testing.assert_allclose(train[:, 0].mean(), 0., atol=1e-12)
        np.testing.assert_allclose(train[:, 0].std(), 1., atol=1e-12)
        self.assertTrue(np.isfinite(train).all())

    def test_volume_is_delayed_and_context_never_backfilled(self):
        bars, context = fixture()
        raw = lab._matrix(lab._inputs(bars, context))
        bars.iloc[-2, 1] *= 50.
        changed = lab._matrix(lab._inputs(bars, context))
        np.testing.assert_allclose(raw[:-1], changed[:-1])
        self.assertFalse(np.allclose(raw[-1], changed[-1], equal_nan=True))
        context = context.tail(1)
        empty = lab._matrix(lab._inputs(bars, None))
        sparse = lab._matrix(lab._inputs(bars, context))
        np.testing.assert_allclose(sparse[:-1], empty[:-1])
        self.assertFalse(np.allclose(sparse[-1], empty[-1], equal_nan=True))

    def test_cache_shares_only_unchanged_inputs(self):
        bars, context = fixture()
        dates = bars.loc["2024-01":].index
        with (patch.dict(lab._MATRICES, clear=True), patch.dict(lab._FOLDS, clear=True),
              patch.dict("os.environ", {"ASTRA_LOCAL_PAPER": "0"}),
              patch("lab_context._matrix", wraps=lab._matrix) as matrix,
              patch("lab_context._fit_fold", wraps=lab._fit_fold) as fit):
            first = lab.context_candidates(bars.iloc[:-1], 1, dates[:-1], context)
            first[lab.CONTEXT_EMA][:] = np.nan
            again = lab.context_candidates(bars.iloc[:-1], 1, dates[:-1], context)
            self.assertTrue(np.isfinite(again[lab.CONTEXT_EMA]).all())
            self.assertEqual((matrix.call_count, fit.call_count), (1, 2))
            lab.context_candidates(bars, 1, dates, context)
            self.assertEqual((matrix.call_count, fit.call_count), (2, 3))
            context.iloc[-1, 0] = 8.
            lab.context_candidates(bars, 1, dates, context)
            self.assertEqual((matrix.call_count, fit.call_count), (3, 4))
            lab.context_candidates(bars, 1, dates, context, cache=False)
            self.assertEqual((matrix.call_count, fit.call_count), (4, 6))
            with patch.dict("os.environ", {"ASTRA_LOCAL_PAPER":"1", "ASTRA_VIX_CSV":"local"}):
                lab.context_candidates(bars, 1, dates, context)
            self.assertEqual((matrix.call_count, fit.call_count), (5, 8))

    def test_prices_only_and_invalid_data(self):
        bars, context = fixture()
        flat = bars[["close"]].assign(close=100.)
        dates = bars.index[-7:]
        preds = lab.context_candidates(flat, 1, dates.to_numpy(), cache=False)
        self.assertEqual(tuple(preds), lab.CONTEXT_MODELS)
        for p in preds.values():
            self.assertTrue((p[:, 1] > .95).all())
        for h, d in [(True, dates), (7., dates), (2, dates), (3, dates[::-1]),
                     (1, dates[[0, 0]]), (1, bars.index[33:35])]:
            with self.assertRaises(ValueError):
                lab.context_candidates(bars, h, d, cache=False)
        with self.assertRaises(ValueError):
            lab.context_candidates(bars, 1, dates, pd.concat([context, context]), cache=False)
