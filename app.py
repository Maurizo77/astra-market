"""Astra Market. Run with python -m streamlit run app.py."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import streamlit as st

import pipeline
from automatic import AUTO, CLASSIC, automatic_forecast
from model_lab import minimum_rows
from evaluation import evaluate
from history_audit import audit_history, record_forecast
from forecast import HORIZONS, EXPERTS, reliability_text, run_forecast
from market_data import SYMBOLS, MarketDataError, fetch_daily, parse_csv
from markets import FOREX, METALS, REFERENCES, load_reference
from paper_view import account_view, private_mode, replay_view
from visuals import forecast_panel, masthead, outlook_panel, price_chart, price_heading
from reports import movement_review, reports_view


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


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def cached_auto(bars, horizon, context, kind, stale):
    base = cached_forecast(bars, horizon, context, kind)
    return automatic_forecast(bars, horizon, kind, base, stale=stale)


def select_market(bars, dataset, horizon):
    kind = pipeline.market_kind(dataset)
    if kind == "custom":
        raise ValueError("Choose a supported public market to compare models.")
    quality = audit_history(bars, kind == "crypto")
    context, notes = pipeline.context_for(dataset)
    try:
        result = cached_auto(bars, horizon, context, kind, bool(quality.stale))
    except (ImportError, RuntimeError, OSError) as exc:
        raise MarketDataError("Auto select is unavailable. No automatic signal was issued.") from exc
    return result, quality, notes


def forecast_market(bars, dataset, horizon):
    kind = pipeline.market_kind(dataset)
    if kind == "custom":
        # Never put a visitor's uploads in the shared cache or ledger.
        result, quality, notes = run_forecast(bars, horizon), None, ()
    else:
        quality = audit_history(bars, kind == "crypto")
        context, notes = pipeline.context_for(dataset)
        result = cached_forecast(bars, horizon, context, kind)
    if quality and quality.stale:
        reason = "Feed delay · wait for an updated price"
        latest = result.latest.copy()
        latest["call"], latest["reason"] = "Abstain", reason
        result = replace(result, call="Abstain", reason=reason, latest=latest)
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
               f"The strategy abstained {len(scores)-report.calls} times. A dash means the measure is unavailable.")
    if report.calls < 30:
        st.info("Fewer than 30 directional calls. Treat their accuracy and simulated returns with caution.")
    movement_review(scores)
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


def selection_panel(result):
    row = result.latest
    st.markdown(f"**{row.selected_model} selected** · {row.selection_scope} · "
                f"{int(row.selection_n)} earlier forecasts used to rank models")
    st.caption("The lowest average log loss wins. A model can sit out after two separate periods "
               "of poor results. Astra continues scoring every model so it can return.")
    excluded = row.excluded_models.split(", ")
    table = pd.DataFrame([{"Model": name, "Mean log loss": round(row["score_"+name], 4),
                           "Status": "Selected" if name == row.selected_model else
                           "Dropped" if name in excluded else "Available",
                           "Selected in last 180": int(result.predictions.selected_model.eq(name).sum())}
                          for name in result.weights.index]).sort_values("Mean log loss")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"Model agreement {row.agreement:.1%} · {row.regime_n} earlier selections in similar "
               f"volatility · probability score advantage {row.log_loss_edge:+.4f}.")
    st.markdown("**No trade** applies if either the directional probability or historical reliability "
                "is below 55%, too few comparisons exist, the active models lack a majority, or the "
                "selection rule has insufficient advantage over Repeat and Drift. A delayed feed or "
                "three unchanged prices also blocks calls.")
    st.caption("Repeat supplies its smoothed probabilities to the selector. The separate Repeat benchmark "
               "predicts the last price direction. Daily selections do not use intraday observations.")
    st.caption("Astra refits daily with available market context. The six challengers use price, "
               "calendar and EMA features and refit each month. Sentiment stays in Model lab.")


def show_results(result, bars, horizon, dataset, provider, quality, notes):
    automatic = "selected_model" in result.latest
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
            st.markdown("**How Astra estimates price moves**")
            st.write("The model estimates the average gain on rising sessions and the average loss "
                     "on falling sessions over the selected horizon. It weights those moves by today's "
                     "probabilities. Flat means zero change. Move size ignores the sign, while expected "
                     "change includes it. The price range covers the middle 80% of the estimated distribution.")
            row = result.latest
            st.caption(f"Current sample · {row.move_scope} · {int(row.move_n)} matching moves. "
                       "Astra looks back up to 365 resolved moves. It prefers matching trend and volatility, "
                       "then volatility alone, then all conditions. Broader history helps when examples are scarce.")
            if row.up_sample and row.down_sample:
                st.caption(f"Average if higher {row.mean_gain:+.2%} · Average if lower {row.mean_loss:+.2%}. "
                           "The implied price is a probability-weighted average before costs.")
            else:
                st.warning("One direction has no historical examples. Its size is treated as zero. "
                           "The estimate is incomplete and no signal can be issued.")
            st.markdown("**When Astra withholds a signal**")
            st.write("High uncertainty always blocks forecast-driven trades. Astra checks for a volatility "
                     "surge, a lead below 10 percentage points, a top probability or reliability below 55%, "
                     "too few examples, or a conflict between the likely direction and expected change. "
                     "An otherwise clear direction can still fail the benchmark or data checks.")
            st.caption("Trend compares 8- and 21-session exponential averages. High volatility means the "
                       "14-session measure exceeds the 60-session measure. A surge starts at 1.6 times that "
                       "measure. Reliability uses similar prior forecasts and is pulled toward 50% for small samples.")
            if automatic:
                selection_panel(result)
            else:
                classic_panel(result, scores, dataset)
        with history:
            history_panel(scores, automatic, dataset, provider, horizon)
    if quality:
        audit_panel(result, bars, horizon, dataset, provider, quality, notes, automatic)


def classic_panel(result, scores, dataset):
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


def history_panel(scores, automatic, dataset, provider, horizon):
    st.caption("Historical reconstructions use currently available inputs. "
               "The laptop ledger separately preserves first-issued forecasts.")
    table = pd.DataFrame({
        "Forecast date": scores.forecast_date.dt.date,
        "Outcome date": scores.outcome_date.dt.date,
        "Call": scores.call, "Higher": scores.probability.map("{:.1%}".format),
        "Flat": scores.flat_probability.map("{:.1%}".format),
        "Lower": scores.down_probability.map("{:.1%}".format),
        "Actual move": scores.forward_return.map("{:+.3%}".format),
        "Expected size": scores.expected_move.map("{:.2%}".format),
        "Expected change": scores.expected_return.map("{:+.2%}".format),
        "Estimated range": [f"{low:+.2%} to {high:+.2%}" for low, high in
                            zip(scores.return_p10, scores.return_p90, strict=True)],
        "Regime": scores.trend_state + " · " + scores.regime,
        "Uncertainty": scores.uncertainty,
        "Most likely": scores.forecast_class.map({-1: "Lower", 0: "Flat", 1: "Higher"}),
        "Class result": np.where(scores.correct, "Correct", "Miss"),
        "Decision reason": scores.reason,
    })
    table.insert(2, "Reliability", [reliability_text(p, n)
                                    for p, n in zip(scores.confidence, scores.confidence_n, strict=True)])
    table.insert(3, "Similar forecasts", scores.confidence_n)
    if automatic:
        table.insert(2, "Selected", scores.selected_model)
    st.dataframe(table.iloc[::-1], hide_index=True, width="stretch", height=263)
    export = scores.assign(market=dataset, provider=provider, horizon=horizon)
    st.download_button("Download test results", export.to_csv(index=False),
                       f"{dataset}_{horizon}_sessions.csv", "text/csv", on_click="ignore")


def audit_panel(result, bars, horizon, dataset, provider, quality, notes, automatic):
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
                ledger = record_forecast(dataset, provider, bars, horizon, result,
                                         channel="auto" if automatic else "dashboard")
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
    pages = ["Forecasts", "Direction test", "Timeframes", "Model lab", "Paper replay", "Reports", "Customers"]
    if private_mode():
        pages.insert(0, "Paper account")
    page = st.segmented_control("Workspace", pages, default=pages[0], required=True,
                                key="page", label_visibility="collapsed")
    if page == "Paper account":
        account_view()
    elif page == "Direction test":
        from direction_view import direction_panel
        direction_panel(load_market, forecast_market, private_mode())
    elif page == "Paper replay":
        replay_view(load_market, forecast_market, select_market)
    elif page in ("Customers", "Reports"):
        if page == "Customers":
            from customer_view import customer_panel
            customer_panel(private_mode(), lambda pro: reports_view(
                load_market, forecast_market, select_market, membership=pro))
        else:
            reports_view(load_market, forecast_market, select_market, owner=private_mode())
    else:
        forecast_view(page)
    st.caption("For research only. All trades and balances are simulated. "
               "Astra Market cannot place real orders or access a wallet.")


def forecast_view(page="Forecasts"):
    lab = page == "Model lab"
    with st.container(border=True, key="controls"):
        a, b, c, d = st.columns([1.2, 1.45, 1.12, .8], vertical_alignment="bottom")
        sources = list(MARKETS) if page != "Forecasts" else [*MARKETS, "Upload CSV", "Offline demo"]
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
        strategy = CLASSIC
        if online and page == "Forecasts":
            if len(bars) >= 21 + horizon + 2*minimum_rows(horizon):
                strategy = st.radio("Forecast strategy", [CLASSIC, AUTO], horizontal=True,
                                    help="Auto select chooses a model for current conditions. "
                                         "Astra uses the original daily blend.")
            else:
                st.caption("Showing Astra. Auto select needs more price history.")
        with st.spinner("Checking earlier forecasts and fitting each session…"):
            model = select_market if strategy == AUTO else forecast_market
            result, quality, notes = model(bars, dataset, horizon)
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
    if page == "Timeframes":
        from intraday_view import timeframe_panel
        timeframe_panel(bars, dataset, pipeline.market_kind(dataset), result, provider, refresh=refresh)
        return
    latest = result.latest
    if strategy == AUTO:
        dropped = latest.excluded_models or "None"
        st.markdown(f"**Selected model · {latest.selected_model}**　 {latest.state.replace('-', ' · ')} "
                    f"　 **Dropped** · {dropped}")
        st.caption("Experimental strategy. Selection uses earlier outcomes and can underperform Astra. "
                   "Compare both over the same dates in Reports.")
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
    outlook_panel(result, bars, crypto, reference)
    if latest.uncertainty_reason and latest.uncertainty_reason != result.reason:
        st.caption(f"Why uncertainty is high · {latest.uncertainty_reason}.")
    show_results(result, bars, horizon, dataset, provider, quality, notes)


if __name__ == "__main__":
    main()
