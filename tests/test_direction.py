"""Causality, benchmark definitions and research-only page."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from direction import MODELS, comparison, delayed_replay, score
from direction_study import paired_interval
from forecast import run_forecast


ROOT = Path(__file__).resolve().parents[1]


def prices(n=325):
    days = pd.date_range(end=pd.Timestamp.now("UTC").normalize().tz_localize(None)
                         - pd.Timedelta(days=1), periods=n)
    return pd.DataFrame({"close": 100*np.exp(np.random.default_rng(7).normal(0, .01, n).cumsum())},
                        index=days)


def run(bars, h):
    f = run_forecast(bars, h)
    return comparison(bars, h, pd.concat([f.predictions, f.latest.to_frame().T]))


class TestDirection(unittest.TestCase):
    def test_prefix_and_embargo(self):
        bars = prices()
        for h in (1, 3, 7):
            full = run(bars, h)
            subset = run(bars.iloc[:-16], h)
            day = subset.index[-1]
            for name in MODELS:
                self.assertEqual(subset.loc[day, name], full.loc[day, name])
                cols = [name+"_"+key for key in ("lower","flat","higher")]
                np.testing.assert_allclose(subset.loc[day, cols].astype(float),
                                           full.loc[day, cols].astype(float), atol=1e-10)
                np.testing.assert_allclose(full[cols].sum(axis=1), 1.)
            self.assertTrue(pd.isna(subset.loc[day, "actual"]))
            self.assertEqual(full.loc[day, "Repeat"], np.sign(bars.close.diff()[day]))
            self.assertEqual(full.loc[day, "delayed"], np.sign(bars.close.iloc[-16+h]-bars.close.iloc[-16]))
            m = np.sign(bars.close.diff(h).loc[:day].iloc[:-1].dropna().iloc[-180:])
            self.assertAlmostEqual(subset.loc[day, "Majority_higher"], ((m>0).sum()+.5)/181.5)

    def test_flat_and_bad_input(self):
        bars = prices(250)
        bars["close"] = 3.
        full = run(bars, 7)
        scored = score(full)
        self.assertEqual(scored.loc["Challenger", "accuracy"], 1)
        self.assertTrue(scored.up_recall.isna().all())
        self.assertTrue(scored.delayed_n.eq(len(full)-2).all())
        self.assertTrue(scored.n.eq(len(full)-1).all())
        self.assertEqual(paired_interval(full.iloc[:-1], "Repeat"), (0., 0., 0.))
        inputs = run_forecast(bars, 7).predictions
        inputs.loc[inputs.index[-1],"probability"] = -1.
        with self.assertRaises(ValueError):
            comparison(bars, 7, inputs)
        with self.assertRaises(ValueError):
            comparison(bars, 7, inputs.iloc[::-1])

    def test_replay_costs_and_delay(self):
        b = prices()
        b["close"] = 1.
        f = pd.DataFrame(1, index=b.index[-10:-3], columns=MODELS)
        f["Astra"] = -1
        result = delayed_replay(f, b, 3)
        self.assertEqual(result.loc["Astra","net_return"], 0)
        self.assertEqual(result.loc["Challenger","entries"], 6)
        self.assertAlmostEqual(result.loc["Challenger","net_return"],
                               (.999*.9995/(1.001*1.0005))**2-1)
        with self.assertRaises(ValueError):
            delayed_replay(f.iloc[::2], b, 3)

    def test_snapshot(self):
        table = pd.read_csv(ROOT/"direction_snapshot.csv")
        self.assertEqual(len(table.drop_duplicates(["market","sessions"])), 63)
        self.assertEqual(table.query("research == 'Retest'").market.tolist(), ["BTC-USD"])
        for name, hits in (("Astra",25647),("Challenger",26263),("Repeat",25883)):
            self.assertAlmostEqual((table["early_"+name]+table["recent_"+name]).sum()*365, hits)

    @patch("shadow_audit.check_shadow")
    @patch("paper_view.private_mode", return_value=False)
    @patch("pipeline.context_for", return_value=(pd.DataFrame(), ()))
    @patch("market_data.fetch_daily")
    def test_public_research_without_writes(self, fetch, context, private, journal):
        fetch.return_value = prices(), "Synthetic test feed"
        app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=90).run()
        app.button_group(key="page").set_value("Direction test").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="direction_horizon").value, 3)
        next(b for b in app.button if b.label=="Run comparison").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any(d.label=="Download dated predictions" for d in app.download_button))
        self.assertFalse(any(b.label=="Save and check forecasts" for b in app.button))
        journal.assert_not_called()
        app.selectbox(key="direction_horizon").set_value(1).run()
        self.assertFalse(any(d.label=="Download dated predictions" for d in app.download_button))

    @patch("shadow_audit.check_shadow", return_value=pd.DataFrame())
    @patch("paper_view.private_mode", return_value=True)
    @patch("paper_view.account_view")
    @patch("pipeline.context_for", return_value=(pd.DataFrame(), ()))
    @patch("market_data.fetch_daily")
    def test_journal_requires_click(self, fetch, context, account, private, journal):
        fetch.return_value = prices(), "Test exchange"
        app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=90).run()
        app.button_group(key="page").set_value("Direction test").run()
        next(b for b in app.button if b.label=="Run comparison").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(journal.call_args.kwargs["save"])
        app.button(key="direction_save").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(journal.call_args.kwargs["save"])
