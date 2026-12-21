"""Astra Market. Run with python -m streamlit run app.py."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import streamlit as st

import pipeline
from evaluation import evaluate
from history_audit import audit_history, record_forecast
from forecast import HORIZONS, EXPERTS, run_forecast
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


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def cached_forecast(bars, horizon, context, kind):
    return run_forecast(bars, horizon, context, kind)


def forecast_market(bars, dataset, horizon):
    kind = pipeline.market_kind(dataset)
    if kind == "custom":
        # Never put a visitor's uploads in the shared cache or ledger.
        return run_forecast(bars, horizon), None, ()
    quality = audit_history(bars, kind == "crypto")
    context, notes = pipeline.context_for(dataset)
    result = cached_forecast(bars, horizon, context, kind)
    if quality.stale:
        result = replace(result, call="Abstain", reason="Feed delay · wait for an updated price")
    return result, quality, notes


def fmt(value, spec=".1%"):
    return "—" if value is None else format(value, spec)


def stat(label, value, note):
    st.html(f"""<div class="ast-kicker">{label}</div>
        <div class="ast-stat">{value}</div><div class="ast-caption">{note}</div>""")


def performance_panel(report, scores):
    left, middle, right = st.columns(3)
    with left:
        stat("All forecasts · accuracy", fmt(report.astra.accuracy),
             f"Repeat {report.repeat.accuracy:.1%} · Drift {report.drift.accuracy:.1%}")
    with middle:
        stat("Accuracy when calling a direction", fmt(report.conditional_accuracy),
             f"{report.calls} calls out of {len(scores)} · {report.coverage:.1%} coverage")
    with right:
        stat("Probability error · Brier score", fmt(report.astra.brier, ".4f"),
             f"Repeat {report.repeat.brier:.4f} · Drift {report.drift.brier:.4f}")
    st.caption(f"Outcomes from {scores.outcome_date.min():%d %b %Y} to {scores.outcome_date.max():%d %b %Y}. "
               f"Astra abstained {len(scores)-report.calls} times. A dash means the measure is unavailable.")
    if report.calls < 30:
        st.info("Fewer than 30 directional calls. Treat their accuracy and simulated returns with caution.")
    alternatives = {"Astra": report.astra, "Repeat": report.repeat, "Drift": report.drift}
    with st.expander("Probability quality and benchmark tests", expanded=True):
        table = []
        for name, score in alternatives.items():
            table.append({"Model": name, "Accuracy": fmt(score.accuracy),
                          "Brier": fmt(score.brier, ".4f"), "Log loss": fmt(score.log_loss, ".4f"),
                          "Slope": fmt(score.slope, ".2f"), "ECE": fmt(score.ece),
                          "p vs Astra": fmt({"Repeat": report.p_repeat, "Drift": report.p_drift}.get(name), ".3g")})
        table.append({"Model": "Astra calls only", "Accuracy": fmt(report.conditional_accuracy),
                      "Brier": fmt(report.conditional_brier, ".4f"),
                      "Log loss": fmt(report.conditional_log_loss, ".4f"),
                      "Slope": "—", "ECE": "—", "p vs Astra": "—"})
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        st.caption("Lower Brier, log loss and expected calibration error (ECE) are better. "
                   "Brier sums the three squared probability errors. Slope near 1 and ECE near 0 "
                   "indicate better calibration for the chance of a rise. ECE uses ten probability bins.")
        if report.strong_count:
            st.markdown(f"**At or above 55% higher** · {report.strong_count} forecasts averaged "
                        f"**{report.strong_mean:.1%}**. The price rose on **{report.strong_hit_rate:.1%}** "
                        "of those occasions, including abstentions.")
        st.caption(report.uncertainty_note)
    with st.expander("Simulated returns after fees and slippage"):
        st.dataframe(pd.DataFrame([{
            "Model": name, "Trades": s.trades, "Net hit rate": fmt(s.net_hit_rate),
            "Mean net move": fmt(s.mean_net_return, ".2%"), "Annualized Sharpe": fmt(s.sharpe, ".2f")
        } for name, s in alternatives.items()]), hide_index=True, width="stretch")
        st.caption(report.cost_basis)
        st.caption("This diagnostic can simulate short positions. The separate BTC paper account holds "
                   "long positions only. Reference rates may differ from executable prices.")


def show_results(result, bars, horizon, dataset, provider, quality, notes):
    scores = result.predictions.rename_axis("forecast_date").reset_index()
    scores["correct"] = scores.forecast_class == scores.actual
    report = evaluate(result.predictions, bars, horizon, dataset in SYMBOLS)
    with st.container(border=True, key="record"):
        performance, detail, history = st.tabs(["Track record", "How it works", "Past forecasts"])
        with performance:
            performance_panel(report, scores)
            if horizon > 1:
                st.caption("Multi-session forecasts overlap. The confidence tests allow for shared outcomes.")
            if dataset in REFERENCES:
                st.caption("Daily reference rates may be revised. Results use the price history available today.")
        with detail:
            st.markdown(
                "**What counts as correct?** The highest probability selects higher, unchanged or lower. "
                "A separate decision requires at least 55% on higher or lower. Astra abstains after three "
                "flat moves or with fewer than 18 resolved forecasts in the same volatility regime. "
                "Its recent log loss must beat both benchmarks in that regime"
                + (" by more than 0.005." if dataset in REFERENCES else ".")
            )
            st.caption(f"{result.latest.regime} volatility · {result.latest.regime_n} comparable observations "
                       f"· raw chance of rising {result.latest.raw_up:.1%} · calibrated {result.probability:.1%}. "
                       "High volatility means 14-session volatility exceeds its trailing 60-session measure.")
            st.caption(f"Recent log-loss advantage over the stronger benchmark · "
                       f"{result.latest.log_loss_edge:+.4f}. Positive values favor Astra. "
                       "The current decision uses only earlier resolved outcomes.")
            st.markdown(
                "**Every session** the same forecasting code refits each logit on past observations. "
                "The model skips targets that finish on or after the forecast date. It compares lagged "
                "returns, streaks, calendar effects, trend, volatility and available delayed context. "
                "The last 90 resolved forecasts determine weights by log loss. A Bayesian update "
                "uses earlier outcomes in similar confidence bands and shrinks toward the historical mix."
            )
            weights = pd.DataFrame({
                "Component": EXPERTS,
                "Current weight": result.weights.map("{:.1%}".format).to_list(),
                "Walk-forward log loss": [round(scores["loss_"+n].mean(), 4) for n in EXPERTS],
            })
            st.dataframe(weights, hide_index=True, width="stretch")
            st.caption(f"Windows use up to {result.train_count} labeled sessions. The price logit uses the "
                       "original six features. Repeat predicts the last move and scores probabilities from "
                       "smoothed earlier frequencies after that move. Drift scales the recent mean return "
                       "by volatility. Each forecast uses up to 720 training rows.")
        with history:
            st.caption("Historical reconstructions use currently available inputs. "
                       "The laptop ledger separately preserves first-issued forecasts.")
            table = pd.DataFrame({
                "Forecast date": scores.forecast_date.dt.date,
                "Outcome date": scores.outcome_date.dt.date,
                "Call": scores.call, "Higher": scores.probability.map("{:.1%}".format),
                "Flat": scores.flat_probability.map("{:.1%}".format),
                "Lower": scores.down_probability.map("{:.1%}".format),
                "Actual move": scores.forward_return.map("{:+.3%}".format),
                "Most likely": scores.forecast_class.map({-1: "Lower", 0: "Flat", 1: "Higher"}),
                "Class result": np.where(scores.correct, "Correct", "Miss"),
                "Decision reason": scores.reason,
            })
            st.dataframe(table.iloc[::-1], hide_index=True, width="stretch", height=263)
            export = scores.assign(market=dataset, provider=provider, horizon=horizon)
            st.download_button("Download test results", export.to_csv(index=False),
                               f"{dataset}_{horizon}_sessions.csv", "text/csv", on_click="ignore")
    if quality:
        with st.expander("Data checks, revisions and cross-market inputs"):
            st.write(quality.summary)
            st.caption("Inputs available at the latest observation · " +
                       (", ".join(result.context_used) or "price history only"))
            for note in notes:
                st.caption(note)
            if len(bars) < 1500:
                st.caption("Shorter history. Early fits may use fewer observations and less calibration history.")
            if private_mode():
                try:
                    ledger = record_forecast(dataset, provider, bars, horizon, result)
                except (OSError, sqlite3.Error, ValueError):
                    st.warning("Unable to update the private forecast ledger. Check the laptop storage.")
                else:
                    st.caption(ledger.summary)
                    if not ledger.forecasts.empty:
                        st.dataframe(ledger.forecasts.head(100), hide_index=True, width="stretch")
                        st.download_button("Download issued forecasts", ledger.forecasts.to_csv(index=False),
                                           f"{dataset}_issued.csv", "text/csv", on_click="ignore")
                    if not ledger.changes.empty:
                        st.dataframe(ledger.changes.head(100), hide_index=True, width="stretch")
            else:
                st.caption("The public dashboard stores no private ledger. Use the laptop launcher to "
                           "track revisions and compare saved forecasts with later prices.")


def main():
    st.set_page_config(page_title="Astra Market · Forecasts & paper trading", page_icon="📈", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    masthead()
    pages = ["Forecasts", "Model lab", "Paper replay"]
    if private_mode():
        pages.insert(0, "Paper account")
    page = st.segmented_control("Workspace", pages, default=pages[0], required=True,
                                key="page", label_visibility="collapsed")
    if page == "Paper account":
        account_view()
    elif page == "Paper replay":
        replay_view(load_market, forecast_market)
    elif page == "Model lab":
        forecast_view(lab=True)
    else:
        forecast_view()
    st.caption("For research only. All trades and balances are simulated. "
               "Astra Market cannot place real orders or access a wallet.")


def forecast_view(lab=False):
    with st.container(border=True, key="controls"):
        a, b, c, d = st.columns([1.2, 1.45, 1.12, .8], vertical_alignment="bottom")
        sources = list(MARKETS) if lab else [*MARKETS, "Upload CSV", "Offline demo"]
        source = a.selectbox("Price source", sources)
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
        dataset = symbol if online else ("demo" if demo else "upload")
        with st.spinner("Checking earlier forecasts and fitting each session…"):
            result, quality, notes = forecast_market(bars, dataset, horizon)
    except MarketDataError as exc:
        st.warning(f"Cannot verify the latest {symbol} price. {exc}")
        st.info("Choose Offline demo under Price source to explore the app with simulated prices.")
        st.stop()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    if quality and not result.context_used:
        st.caption("Cross-market inputs are unavailable for this date. Forecasts use price and calendar features.")
    if reference and quality.stale:
        st.warning(f"The latest published rate is from {bars.index[-1]:%d %b %Y}. "
                   "The forecast starts from that date. The feed may be delayed or the market may be closed.")
    if lab:
        from lab_view import lab_panel
        lab_panel(bars, result, dataset, horizon, pipeline.market_kind(dataset), provider, quality.stale)
        return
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
    show_results(result, bars, horizon, dataset, provider, quality, notes)


if __name__ == "__main__":
    main()
