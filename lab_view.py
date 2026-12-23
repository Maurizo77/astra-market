"""On-demand model comparisons for public market data only."""
from datetime import datetime, timezone
import logging
from threading import Lock

import pandas as pd
import requests
import streamlit as st

from lab_models import BOOSTERS, LIGHT, SENTIMENT, L2_LSTM, fit_candidates, trend_features
from lab_context import CONTEXT_EMA, CONTEXT_FOREST, context_candidates
from lab_stack import STACKED
from pipeline import context_for
from model_lab import EVALUATION, compare, minimum_rows
from paper_engine import Rules
from sentiment import SENTIMENT_SOURCE, fetch_crypto_sentiment


_fit_lock = Lock()


@st.cache_data(ttl=3600, max_entries=2, show_spinner=False)
def _sentiment(utc_day):
    return fetch_crypto_sentiment()


@st.cache_data(ttl=1800, max_entries=32, show_spinner=False)
def _fit(bars, dates, horizon, sentiment, models):
    # Bound concurrent fits on the shared server. Store only probability arrays.
    with _fit_lock:
        return fit_candidates(bars, horizon, dates, (*models, L2_LSTM), sentiment, cache=True)[0]


def _formatted(frame, fields):
    table, config = pd.DataFrame(), {}
    for key, title, spec in fields:
        if not spec:
            table[title] = frame[key]
            continue
        percent = spec.endswith("%")
        table[title] = pd.to_numeric(frame[key]) * (100 if percent else 1)
        fmt = "%" + (spec[:-1] + "f%%" if percent else spec)
        config[title] = st.column_config.NumberColumn(format=fmt)
    st.dataframe(table, column_config=config, hide_index=True, width="stretch", height="content")


def _diagnostics(test, metrics):
    audit = test.audit
    passes = audit.passes_55.sum()
    blocked = audit.call.eq("Abstain")
    st.markdown("**Why Astra passed or issued a call**")
    st.write(f"{audit.valid_probabilities.sum()} valid forecasts · {passes} reached 55% in one "
             f"direction · {audit.before_uncertainty.sum()} passed the initial checks · "
             f"{(~blocked).sum()} issued calls")
    removed = audit.loc[audit.before_uncertainty & blocked, "uncertainty_reason"].value_counts()
    if not removed.empty:
        st.write("Withheld at the final check · " +
                 " · ".join(f"{reason} ({count})" for reason, count in removed.items()))
    st.caption(f"Missing feature values before training-time handling on these dates · "
               f"{audit.missing_price_inputs.sum()} price and calendar · "
               f"{audit.missing_context_inputs.sum()} cross-market. An unavailable series can "
               "be absent entirely. Inactive inputs are handled inside each training window.")
    if blocked.any():
        counts = audit.loc[blocked, "reason"].value_counts().rename_axis("Recorded reason")
        st.dataframe(counts.rename("Passes").reset_index(), hide_index=True, width="stretch")
    st.markdown("**What changed between the two halves?**")
    summary = []
    for name, block in (("First 90", audit.iloc[:90]), ("Last 90", audit.iloc[90:])):
        net = block.cost_label.dropna()
        summary.append({"Period":name, "Lower":int(block.actual.eq(-1).sum()),
                        "Flat":int(block.actual.eq(0).sum()), "Higher":int(block.actual.eq(1).sum()),
                        "Short clears costs":int(net.eq(-1).sum()), "Neither":int(net.eq(0).sum()),
                        "Long clears costs":int(net.eq(1).sum()), "Pending":int(90-len(net)),
                        "Astra loss":block.loss_Astra.mean(),
                        "Stack loss":block["loss_"+STACKED].mean()})
    st.dataframe(pd.DataFrame(summary).round(4), hide_index=True, width="stretch")
    st.caption("The first three counts use raw price changes. The next columns ask which side "
               "would have cleared both fills, including costs, if entered on each date. "
               "These labels are diagnostics only. Pending outcomes are excluded.")
    st.markdown("**One change at a time**")
    pairs = []
    for baseline, variant in (("EMA", SENTIMENT), ("EMA", CONTEXT_EMA),
                              ("Random Forest", CONTEXT_FOREST), ("LSTM", L2_LSTM),
                              ("Equal blend", STACKED), ("Regime blend", STACKED)):
        if not {baseline, variant}.issubset(set(metrics.model)):
            continue
        matched = audit[["loss_"+baseline, "loss_"+variant]].dropna()
        if matched.empty:
            continue
        left, right = matched.mean()
        pairs.append({"Control":baseline,"Test":variant,"Paired dates":len(matched),
                      "Control loss":left, "Test loss":right,"Change":right-left})
    if pairs:
        st.dataframe(pd.DataFrame(pairs).round(6), hide_index=True, width="stretch")
    st.caption("Negative change means lower log loss. The sentiment comparison uses only dates "
               "with a delayed reading and at least 60 earlier readings in that training window. "
               "The full table falls back to EMA on other dates. Sentiment never enters the blend.")


def _results(test, symbol, horizon, crypto, day):
    metrics = pd.DataFrame(test.metrics).sort_values("log_loss", kind="stable")
    latest = test.latest.copy()
    latest["weight"] = latest.model.map(test.weights)
    st.markdown(f"**{EVALUATION} resolved forecasts per model** · "
                f"{test.first:%d %b %Y} to {test.last:%d %b %Y}")
    focus = metrics.set_index("model")
    delta = focus.loc[STACKED, "log_loss"] - focus.loc["Equal blend", "log_loss"]
    st.write(f"**{STACKED}** · log loss {focus.loc[STACKED, 'log_loss']:.4f} "
             f"({delta:+.4f} vs equal weights) · {int(focus.loc[STACKED, 'calls'])} calls. "
             "A negative difference improves probability estimates.")
    accuracy, trading, weights, paired, audit = st.tabs(
        ["Accuracy", "After costs", "Latest estimates", "Against Repeat", "Model audit"])
    with accuracy:
        st.caption("Lower log loss and Brier scores mean better probability estimates. "
                   "Accuracy uses every date, including passes. ECE measures the average calibration "
                   "error for Higher in ten probability bands. Lower is better.")
        _formatted(metrics, [
            ("model", "Model", ""), ("accuracy", "Accuracy", ".1%"),
            ("log_loss", "Log loss", ".4f"), ("brier", "Brier", ".4f"),
            ("ece", "ECE", ".1%"),
            ("calls", "Calls", "d"), ("call_accuracy", "On calls", ".1%"),
            ("repeat_on_calls", "Repeat on calls", ".1%")])
    with trading:
        rules = Rules()
        timing = ("Next open to target close." if crypto else
                  "Delayed entry at the next reference rate. Broker prices may differ.")
        st.caption(f"One simulated long or short at a time with {rules.fee:.2%} fees and "
                   f"{rules.slippage:.2%} slippage per side. {timing} Net P&L assumes a fixed USD 1,000 "
                   "per trade without compounding. Overlapping calls and unresolved exits are skipped. "
                   "This simulation excludes financing and borrow charges.")
        _formatted(metrics, [
            ("model", "Model", ""), ("coverage", "Call rate", ".1%"), ("trades", "Trades", "d"),
            ("net_pnl_usd", "Net P&L (USD)", "+.2f"), ("excluded_calls", "Skipped", "d"),
            ("wins", "Wins", "d"), ("net_hit_rate", "Net win rate", ".1%"),
            ("mean_net_return", "Mean per trade", "+.2%"), ("sharpe", "Annualized Sharpe", ".2f")])
    with weights:
        st.caption(f"Research probabilities as of {day:%d %b %Y}. The last column shows each "
                   "model’s share of the constrained stack. No single member can exceed 50%.")
        _formatted(latest, [
            ("model", "Model", ""), ("lower", "Lower", ".1%"), ("flat", "Flat", ".1%"),
            ("higher", "Higher", ".1%"), ("weight", "Stack weight", ".1%")])
    with paired:
        st.caption("The gap is the model’s accuracy minus Repeat on exactly the dates it issued calls. "
                   "Positive favors the model. Bounds are paired 95% intervals. A blank means there "
                   "is too little independent information for a useful comparison.")
        _formatted(metrics, [("model","Model",""),("calls","Calls","d"),("call_delta","Gap","+.1%"),
                             ("call_ci_low","Low","+.1%"),("call_ci_high","High","+.1%"),
                             ("p_call_repeat","Two-sided p",".4f"),("call_test_note","Limit","")])
        st.caption(f"1,999 paired bootstrap samples use circular blocks of {max(7,2*horizon)} sessions, "
                   "including passes. These exploratory tests do not correct for testing several models.")
    with audit:
        _diagnostics(test, metrics)
    if SENTIMENT in metrics.model.values:
        st.caption(SENTIMENT_SOURCE)
    with st.expander("How the comparison works"):
        st.write("The price control uses recent returns, persistence, volatility and calendar inputs. "
                 "EMA adds distance from an 8-session average and the gap to a 21-session average. "
                 "The trees and the eight-step LSTM use those same inputs. The sentiment test adds "
                 "the delayed Bitcoin index to EMA for crypto only. Context models add realized "
                 "volatility, drawdown, trend interactions and available lagged volume, dollar, "
                 "yields, implied volatility and Bitcoin basis. The second LSTM shrinks non-bias weights.")
        st.write("Each challenger trains at the start of a month on up to 720 sessions with outcomes "
                 "known before that month. Astra retains its daily schedule. The constrained stack "
                 "minimizes log loss on the last 60 out-of-sample forecasts whose outcomes ended "
                 "strictly before each decision. Weights are nonnegative and sum to one. Equal blend gives each "
                 "member the same weight. Adaptive blend uses the last 60 eligible results with a "
                 "30-session half-life. Regime blend gives double importance to matches on both trend "
                 "and volatility. All blends share a pool. The price control, sentiment and original "
                 "LSTM are separate comparisons when the regularized LSTM is available.")
        st.write("Astra and the challengers need at least 55% directional probability and a prior advantage over "
                 "both benchmarks in similar volatility. Astra also applies the uncertainty filter. "
                 "Individual challenger rows are research estimates without that filter. "
                 "Repeat and Drift take every directional signal. "
                 "The download includes two-sided tests of log loss with overlap-adjusted errors. "
                 "These exploratory tests have no correction for multiple comparisons.")
    export = metrics.merge(latest, on="model").assign(
        market=symbol, horizon=horizon, first_forecast=test.first.date(), last_outcome=test.last.date())
    export["sentiment_source"] = export.model.map({SENTIMENT: SENTIMENT_SOURCE})
    st.download_button("Download comparison", export.to_csv(index=False),
                       f"{symbol}_{horizon}_model_lab.csv", "text/csv", on_click="ignore")
    dated = test.audit.join(test.weight_history.add_prefix("weight_"))
    if SENTIMENT in metrics.model.values:
        dated["sentiment_source"] = SENTIMENT_SOURCE
    st.download_button("Download dated audit", dated.to_csv(index_label="origin"),
                       f"{symbol}_{horizon}_audit.csv", "text/csv", on_click="ignore")


def lab_panel(bars, forecast, symbol, horizon, kind, provider, stale):
    day = bars.index[-1]
    trend = trend_features(bars.close)
    state = trend.iloc[-1]
    with st.container(border=True, key="lab"):
        st.markdown(f"### {symbol.replace('-', '/')} · Model lab")
        st.caption(f"{provider} · {day:%d %b %Y} · Research only. "
                   "These experiments leave the main forecast and paper account unchanged.")
        a, b, c = st.columns(3)
        a.metric("Trend", state.trend_state)
        b.metric("Volatility", forecast.latest.regime)
        c.metric("8 vs 21 session EMA", f"{state.ema8/state.ema21-1:+.2%}")
        chart = pd.DataFrame({"Close": bars.close, "EMA 8": trend.ema8, "EMA 21": trend.ema21})
        st.line_chart(chart.tail(90), color=["#9aabb9", "#09766b", "#be6816"], height=220)
        st.caption("The faster average responds more quickly to new prices. A rising or falling trend "
                   "requires a gap larger than one typical daily move. Smaller gaps count as a range.")
        if stale:
            st.warning("The latest price is delayed. Wait for fresh data before comparing forecasts.")
            return
        if len(forecast.predictions) < minimum_rows(horizon):
            st.info("This market needs more price history for a 180-session comparison.")
            return
        st.write("Compare Astra with Random Forest, XGBoost, LightGBM, CatBoost, LSTM, "
                 "exponential moving averages (EMA), a constrained stack and three control blends.")
        token = (symbol, horizon, day)
        if st.button("Compare models", type="primary", key="run_lab"):
            st.session_state.lab_selection = token
        if st.session_state.get("lab_selection") != token:
            return
        sentiment = None
        if kind == "crypto":
            try:
                sentiment = _sentiment(datetime.now(timezone.utc).date())
            except (ValueError, OSError, requests.RequestException):
                st.info("Bitcoin sentiment is unavailable. The other comparisons can still run.")
        dates = forecast.predictions.index.append(bars.index[-1:]).to_numpy()
        with st.spinner("Testing each model on the same dates…"):
            try:
                predictions = _fit(bars, dates, horizon, sentiment, LIGHT + BOOSTERS)
            except (ImportError, OSError, RuntimeError, ValueError):
                logging.exception("Full model comparison unavailable")
                st.warning("The full comparison is unavailable. Showing the smaller set without boosting.")
                predictions = _fit(bars, dates, horizon, sentiment, LIGHT)
            context, _ = context_for(symbol)
            with _fit_lock:
                predictions.update(context_candidates(bars, horizon, dates, context))
            test = compare(bars, horizon, kind, forecast, predictions, context=context, sentiment=sentiment)
        if sentiment is not None and SENTIMENT not in predictions:
            st.caption("Insufficient eligible sentiment history for this comparison.")
        _results(test, symbol, horizon, kind == "crypto", day)
