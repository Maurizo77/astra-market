"""Astra Market. Run with python -m streamlit run app.py."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from forecast import HORIZONS, Forecast, run_forecast
from market_data import SYMBOLS, MarketDataError, fetch_daily, parse_csv
from markets import FOREX, METALS, REFERENCES, load_reference
from paper_view import account_view, private_mode, replay_view
from visuals import forecast_panel, masthead, price_chart, price_heading


COINS = dict(zip(SYMBOLS, ("Bitcoin", "Ethereum", "Solana", "XRP", "Cardano", "Litecoin"), strict=True))
MARKETS = {
    "Crypto markets": {symbol: f"{name} · {symbol}" for symbol, name in COINS.items()},
    "Forex pairs": {m.symbol: m.pair for m in FOREX},
    "Metals": {m.symbol: f"{m.title} · {m.pair}" for m in METALS},
}


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def load_market(symbol: str, utc_day: str):
    # The day is part of the cache key to prevent serving yesterday's history
    # across a UTC date change, even on a shared Streamlit server.
    return load_reference(symbol) if symbol in REFERENCES else fetch_daily(symbol)


def demo_bars():
    rng = np.random.default_rng(345)
    daily = rng.normal(0.0006, 0.014, 720)
    return pd.DataFrame(
        {"close": 100 * np.exp(np.cumsum(daily))},
        index=pd.date_range("2023-01-01", periods=len(daily), name="date"),
    )


def get_data(source, symbol, refresh):
    if source == "Upload CSV":
        st.caption(
            "Use 250–5,000 completed sessions. Include date (YYYY-MM-DD) and close. "
            "Optional columns are open, high, low and volume. On a hosted app the file "
            "is sent to the server for processing. Only use public price data."
        )
        data = st.file_uploader("Choose a UTF-8 CSV up to 2 MiB", type=["csv"])
        if data is None:
            st.download_button("Get a sample CSV", demo_bars().to_csv(index=True),
                               "synthetic_prices.csv", "text/csv", on_click="ignore")
            st.stop()
        return parse_csv(data.getvalue()), "CSV", "Uploaded market", ""
    if source == "Offline demo":
        st.warning("Simulated prices for practice. These results do not describe a real market.")
        return demo_bars(), "Simulated", "Demo index", "SYNTHETIC"
    day = datetime.now(timezone.utc).date().isoformat()
    if refresh:
        load_market.clear(symbol, day)
    with st.spinner(f"Checking completed {symbol} prices…"):
        bars, provider = load_market(symbol, day)
    if symbol in REFERENCES:
        market = REFERENCES[symbol]
        return bars, provider, market.title, market.pair
    return bars, provider, COINS[symbol], symbol.replace("-", " / ")


def record_frame(result, bars, horizon):
    scores = result.predictions.copy()
    scores.insert(0, "outcome_date", bars.index.to_series().shift(-horizon).reindex(scores.index))
    scores["correct"] = (scores.probability >= .5) == scores.actual
    return scores.rename_axis("forecast_date").reset_index()


def stat(label, value, note):
    st.html(f"""<div class="ast-kicker">{label}</div>
        <div class="ast-stat">{value}</div><div class="ast-caption">{note}</div>""")


def show_results(result: Forecast, bars, horizon, dataset, provider):
    scores = record_frame(result, bars, horizon)
    observation = "reference rate" if dataset in REFERENCES else "close"
    with st.container(border=True, key="record"):
        performance, detail, history = st.tabs(["Track record", "How it works", "Past forecasts"])
        with performance:
            left, middle, right = st.columns(3)
            with left:
                stat("Direction accuracy", f"{result.accuracy:.1%}",
                     f"Always predicting higher scored {result.baseline_accuracy:.1%}")
            with middle:
                stat("Probability error · Brier score", f"{result.brier:.4f}",
                     f"Benchmark scored {result.baseline_brier:.4f} · Lower is better")
            with right:
                stat("Forecasts tested", f"{len(scores):,}",
                     f"{scores.forecast_date.min():%d %b %Y} to {scores.forecast_date.max():%d %b %Y}")
            delta = result.brier - result.baseline_brier
            outcome = ("had lower error than" if delta < -0.00005 else
                       "had higher error than" if delta > 0.00005 else "roughly matched")
            st.markdown(
                f"On this test, the model **{outcome}** the benchmark, which predicts the chance "
                f"of a higher {observation} using the historical frequency of increases."
            )
            if dataset in REFERENCES:
                st.caption("This test uses the history available today. The provider may revise past reference rates.")
            if horizon > 1:
                st.caption("Multi-session forecasts overlap. Their outcomes are not independent.")
            st.caption("A correct direction does not imply a profit. This test ignores position size, fees and slippage.")
        with detail:
            st.markdown(
                f"The estimate asks whether the {observation} **{horizon} session{'s' if horizon > 1 else ''} ahead** "
                f"will be higher than the latest {observation}. An unchanged value counts as flat or lower. "
                "Each available weekday rate counts as one session for forex and metals. "
                "Crypto uses UTC days. Each CSV row counts as one session.\n\n"
                "Regularized logistic regression uses recent log returns, volatility and the fraction "
                "of sessions with a gain. Each test fit uses only outcomes dated on or before that forecast, "
                "then predicts up to 30 consecutive sessions before refitting. The test covers the "
                "last half of eligible rows, capped at 365. The latest forecast uses a fresh fit.\n\n"
                "**Accuracy** treats probabilities of at least 50% as higher. "
                "**Brier score** averages the squared gap between each probability and the actual "
                "outcome (1 for higher, 0 otherwise). Its benchmark uses the fraction of increases "
                "available at each training cutoff."
            )
            st.markdown("**What influenced this estimate?**")
            terms = result.feature_importance.sort_values(key=abs, ascending=False)
            st.dataframe(terms.to_frame().round(4), width="stretch")
            st.caption(
                "Positive numbers push the estimate up from the model’s starting value. Negative numbers "
                "push it down. They are log-odds, not percentage changes or evidence of causation. "
                "With only one outcome class the model uses a smoothed historical rate."
            )
        with history:
            st.caption("These forecasts were reconstructed from earlier prices. The most recent resolved forecast is first.")
            table = pd.DataFrame({
                "Forecast date": scores.forecast_date.dt.date,
                "Outcome date": scores.outcome_date.dt.date,
                "Higher chance": scores.probability.map("{:.1%}".format),
                "Actual move": scores.forward_return.map("{:+.2%}".format),
                "Direction": np.where(scores.correct, "Correct", "Miss"),
            })
            st.dataframe(table.iloc[::-1], hide_index=True, width="stretch", height=263)
            export = scores.assign(market=dataset, provider=provider, horizon=horizon)
            st.download_button("Download test results", export.to_csv(index=False),
                               f"{dataset}_{horizon}_sessions.csv", "text/csv", on_click="ignore")


def main():
    st.set_page_config(page_title="Astra Market · Forecasts & paper trading", page_icon="📈", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    masthead()
    pages = ["Forecasts", "Paper replay"]
    if private_mode():
        pages.insert(0, "Paper account")
    page = st.segmented_control("Workspace", pages, default=pages[0], required=True,
                                key="page", label_visibility="collapsed")
    if page == "Paper account":
        account_view()
    elif page == "Paper replay":
        replay_view(load_market)
    else:
        forecast_view()
    st.caption("For research only. All trades and balances are simulated. "
               "Astra Market cannot place real orders or access a wallet.")


def forecast_view():
    with st.container(border=True, key="controls"):
        a, b, c, d = st.columns([1.2, 1.45, 1.12, .8], vertical_alignment="bottom")
        source = a.selectbox("Price source", [*MARKETS, "Upload CSV", "Offline demo"])
        crypto = source == "Crypto markets"
        online = source in MARKETS
        demo = source == "Offline demo"
        choices = MARKETS.get(source, {source: source})
        symbol = b.selectbox("Market", list(choices), format_func=choices.get, disabled=not online)
        reference = REFERENCES.get(symbol)
        horizon = c.selectbox("Forecast horizon", HORIZONS, format_func=lambda n:
                              f"{n} {'day' if crypto else 'session'}{'s' if n > 1 else ''}")
        refresh = d.button("Refresh", icon=":material/refresh:", type="primary", width="stretch",
                           disabled=not online)
        if reference:
            st.caption(f"Quoted in {reference.unit}. Forecasts use daily reference rates, which can differ "
                       "from live broker prices. Each published weekday before today (UTC) counts as one session.")
    try:
        bars, provider, title, pair = get_data(source, symbol, refresh)
        result = run_forecast(bars, horizon)
    except MarketDataError as exc:
        st.warning(f"Cannot verify the latest {symbol} price. {exc}")
        st.info("Choose Offline demo under Price source to explore the app with simulated prices.")
        st.stop()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    if reference and bars.index[-1] < pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.offsets.BDay(1):
        st.warning(f"The latest published rate is from {bars.index[-1]:%d %b %Y}. "
                   "The forecast starts from that date. The feed may be delayed or the market may be closed.")
    left, right = st.columns([1.65, 1], gap="medium")
    with left, st.container(border=True, key="prices", gap="small"):
        price_heading(bars, title, pair, provider, crypto, reference)
        windows, style = st.columns([1.5, 1], vertical_alignment="center")
        options = [30, 90, 180, "All"]
        period = windows.segmented_control("History in sessions", options, default=90, required=True,
                                           label_visibility="collapsed", key="window")
        has_ohlc = {"open", "high", "low"}.issubset(bars.columns)
        if has_ohlc:
            view = style.segmented_control("Chart style", ["Line", "Candles"], default="Line",
                                           required=True, label_visibility="collapsed", key="view")
        else:
            view = "Line"
        price_chart(bars, len(bars) if period == "All" else int(period), view == "Candles", crypto, reference)
    with right:
        forecast_panel(result, horizon, bars, crypto, demo, reference)
    show_results(result, bars, horizon, symbol if online else ("demo" if demo else "upload"), provider)


if __name__ == "__main__":
    main()
