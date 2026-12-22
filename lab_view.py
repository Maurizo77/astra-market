"""On-demand model comparisons for public market data only."""
from datetime import datetime, timezone
import logging
from threading import Lock

import pandas as pd
import requests
import streamlit as st

from lab_models import BOOSTERS, LIGHT, SENTIMENT, fit_candidates, trend_features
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
        return fit_candidates(bars, horizon, dates, models, sentiment)[0]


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


def _results(test, symbol, horizon, crypto, day):
    metrics = pd.DataFrame(test.metrics).sort_values("log_loss", kind="stable")
    latest = test.latest.copy()
    latest["weight"] = latest.model.map(test.weights)
    st.markdown(f"**{EVALUATION} resolved forecasts per model** · "
                f"{test.first:%d %b %Y} to {test.last:%d %b %Y}")
    accuracy, trading, weights = st.tabs(["Accuracy", "After costs", "Latest estimates"])
    with accuracy:
        st.caption("Lower log loss and Brier scores mean better probability estimates. "
                   "Accuracy uses every date, including passes. Compare calls with Repeat on the same dates.")
        _formatted(metrics, [
            ("model", "Model", ""), ("accuracy", "Accuracy", ".1%"),
            ("log_loss", "Log loss", ".4f"), ("brier", "Brier", ".4f"),
            ("calls", "Calls", "d"), ("call_accuracy", "On calls", ".1%"),
            ("repeat_on_calls", "Repeat on calls", ".1%")])
    with trading:
        rules = Rules()
        timing = ("Next open to target close." if crypto else
                  "Delayed entry at the next reference rate. Broker prices may differ.")
        st.caption(f"One simulated long or short at a time with {rules.fee:.2%} fees and "
                   f"{rules.slippage:.2%} slippage per side. {timing} Small trade counts are unreliable.")
        _formatted(metrics, [
            ("model", "Model", ""), ("coverage", "Call rate", ".1%"), ("trades", "Trades", "d"),
            ("wins", "Wins", "d"), ("net_hit_rate", "Net win rate", ".1%"),
            ("mean_net_return", "Mean per trade", "+.2%"), ("sharpe", "Annualized Sharpe", ".2f")])
    with weights:
        st.caption(f"Research probabilities as of {day:%d %b %Y}. The last column shows each "
                   "model’s share of the regime blend. Only the members of this blend have weights.")
        _formatted(latest, [
            ("model", "Model", ""), ("lower", "Lower", ".1%"), ("flat", "Flat", ".1%"),
            ("higher", "Higher", ".1%"), ("weight", "Regime weight", ".1%")])
    if SENTIMENT in metrics.model.values:
        st.caption(SENTIMENT_SOURCE)
    with st.expander("How the comparison works"):
        st.write("The price control uses recent returns, persistence, volatility and calendar inputs. "
                 "EMA adds distance from an 8-session average and the gap to a 21-session average. "
                 "The trees and the eight-step LSTM use those same inputs. The sentiment test adds "
                 "the delayed Bitcoin index to EMA for crypto only.")
        st.write("Each challenger trains at the start of a month on up to 720 sessions with outcomes "
                 "known before that month. Astra retains its daily schedule. Equal blend gives each "
                 "member the same weight. Adaptive blend uses the last 60 eligible results with a "
                 "30-session half-life. Regime blend gives double importance to matches on both trend "
                 "and volatility. The price control and sentiment variant are separate comparisons.")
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
                 "exponential moving averages (EMA) and three blends.")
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
            test = compare(bars, horizon, kind, forecast, predictions)
        if sentiment is not None and SENTIMENT not in predictions:
            st.caption("Insufficient eligible sentiment history for this comparison.")
        _results(test, symbol, horizon, kind == "crypto", day)
