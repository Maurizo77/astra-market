"""Rebuild the research screen from a dated folder of public daily prices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from direction import MODELS, comparison, score
from forecast import HORIZONS, run_forecast
from market_data import SYMBOLS
from markets import REFERENCES, FOREX
from pipeline import market_kind


def _read(path):
    return pd.read_csv(path, index_col=0, parse_dates=True, float_precision="round_trip")


def _run(bars, context, symbol, horizon):
    kind = market_kind(symbol)
    if kind != "crypto":
        context = context.drop(columns="btc_basis", errors="ignore")
    base = run_forecast(bars, horizon, context.loc[:bars.index[-1]], kind)
    block = comparison(bars, horizon, base.predictions)
    if len(block) != 365 or not block.actual.eq(base.predictions.actual).all():
        raise ValueError(f"Check the 365 outcome dates for {symbol}.")
    return block.assign(market=symbol, h=horizon,
                        asset={"metal":"Metals", "crypto":"Crypto", "forex":"Forex"}[kind])


def replay(folder):
    context = _read(folder / "context.csv")
    for symbol in (*SYMBOLS, *REFERENCES):
        bars = _read(folder / f"{symbol}.csv").tail(1500)
        if len(bars) != 1500:
            raise ValueError(f"Expected 1,500 completed prices for {symbol}.")
        for h in HORIZONS:
            for period, subset in (("early", bars.iloc[:-380]), ("recent", bars)):
                yield _run(subset, context, symbol, h).assign(period=period)


def source_check(folder, alternative):
    context = _read(folder / "context.csv")
    for item in FOREX:
        symbol = item.symbol
        if symbol == "USD-NGN":
            continue
        a = _read(folder / f"{symbol}.csv").tail(1500)
        b = _read(alternative / f"{symbol}.csv").tail(1500)
        common = a.index.intersection(b.index)
        for h in (1, 3):
            for source, bars in (("blend", a), ("ecb", b)):
                yield _run(bars.loc[common], context, symbol, h).assign(source=source)


def paired_interval(block, against, lag=14):
    """Approximate paired 95% interval for the mean accuracy difference.

    Sum correlated comparisons on each calendar date, including zeros on
    missing days. Bartlett HAC on the date-level ratio residual allows for
    serial dependence and overlapping horizons.
    """
    diff = ((block.Challenger == block.actual).astype(float)
            - (block[against] == block.actual).astype(float))
    delta = diff.mean()
    totals = (diff-delta).groupby(level=0).sum().asfreq("D", fill_value=0).to_numpy()
    variance = totals @ totals
    for k in range(1, min(len(totals), lag+1)):
        variance += 2*(1-k/(lag+1))*(totals[k:] @ totals[:-k])
    width = 1.96*np.sqrt(max(0., variance))/len(diff)
    return delta, delta-width, delta+width


def breakdown(frame, keys):
    summaries = []
    for group, block in frame.groupby(keys):
        result = score(block.reset_index(drop=True)).reset_index()
        result = result.assign(first=block.index.min().date(),
                               last=pd.Timestamp(block.outcome.max()).date())
        for col, value in zip(keys, group, strict=True):
            result[col] = value
        summaries.append(result)
    return pd.concat(summaries, ignore_index=True)


def screen(details):
    """Exploratory ranking only. No screening result reaches a signal or order."""
    rows = []
    for (asset, market, h), blocks in details.groupby(["asset", "market", "h"]):
        row = dict(asset=asset, market=market, sessions=h)
        gaps, recalls, loss_gain = [], [], []
        for period in ("early", "recent"):
            b = blocks[blocks.period == period].set_index("model")
            c = b.loc["Challenger"]
            row[period+"_end"] = str(c["last"])
            for model in MODELS:
                row[period+"_"+model] = float(b.loc[model].accuracy)
            row[period+"_delayed"] = float(c.delayed_accuracy)
            gaps.append(c.accuracy-b.drop("Challenger").accuracy.max())
            recalls.extend([c.up_recall, c.down_recall])
            loss_gain.append(b.loc["Astra"].log_loss - c.log_loss)
        row["min_recall"] = float(np.min(recalls))
        row["min_edge"] = float(min(gaps))
        row["min_loss_gain"] = float(min(loss_gain))
        if min(gaps) > 0 and row["min_recall"] >= .35 and min(loss_gain) > 0:
            row["research"] = "Retest"
        elif max(gaps) <= 0 or row["min_recall"] < .35:
            row["research"] = "Pause"
        else:
            row["research"] = "Watch"
        rows.append(row)
    return pd.DataFrame(rows)


def export(frame, output, alternative=None):
    output.mkdir(exist_ok=True, parents=True)
    details = breakdown(frame, ["market", "asset", "h", "period"])
    details.to_csv(output/"Astra-direction-details.csv", index=False)
    small = screen(details)
    if alternative is not None:
        check = breakdown(alternative, ["market", "h", "source"])
        check.to_csv(output/"Astra-source-test.csv", index=False)
        ecb = check[check.source == "ecb"].pivot(index=["market", "h"], columns="model", values="accuracy")
        stress = pd.DataFrame({"ecb_challenger": ecb.Challenger, "ecb_astra": ecb.Astra,
                               "ecb_best_rule": ecb[["Repeat", "Drift", "Majority"]].max(axis=1)})
        small = small.merge(stress.rename_axis(["market", "sessions"]).reset_index(),
                            how="left", on=["market", "sessions"])
        fails = (small.ecb_challenger <= small[["ecb_astra", "ecb_best_rule"]].max(axis=1))
        small.loc[fails & small.research.eq("Retest"), "research"] = "Watch"
    small.sort_values(["sessions","market"]).to_csv(output/"Astra-market-priorities.csv", index=False)
    summary = []
    recent = frame[frame.period == "recent"]
    for period, block in (("earlier 365", frame[frame.period == "early"]), ("recent 365", recent),
                          ("recent 180", recent.groupby(["market", "h"]).tail(180)), ("both", frame)):
        s = score(block.reset_index(drop=True)).reset_index().assign(period=period)
        for model in MODELS:
            s.loc[s.model == model, ["gain", "lower_95", "upper_95"]] = paired_interval(block, model)
        summary.append(s)
    pd.concat(summary).to_csv(output/"Astra-direction-summary.csv", index=False)
    return small


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ecb", type=Path)
    args = parser.parse_args()
    matched = pd.concat(source_check(args.prices, args.ecb)) if args.ecb else None
    export(pd.concat(replay(args.prices)), args.output, matched)
