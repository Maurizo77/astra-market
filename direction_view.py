"""Research screen for a probability model with no connection to trading."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from direction import comparison, delayed_replay, score
from market_data import MarketDataError, SYMBOLS


def _percent(frame):
    return frame.map(lambda value: "—" if pd.isna(value) else f"{value:.1%}")


def _history(frame):
    results = score(frame)
    display = _percent(results[["accuracy", "up_recall", "down_recall", "delayed_accuracy"]])
    display.columns = ["All dates", "Rises caught", "Falls caught", "One session later"]
    display["Changes vs Repeat"] = results.disagreements
    display["Correct changes"] = results.wins
    display["Log loss"] = results.log_loss.round(4)
    display["Brier"] = results.brier.round(4)
    display.index.name = "Model"
    st.dataframe(display, width="stretch")
    st.caption("Rises and falls caught measure the share of each actual outcome predicted correctly. "
               "The delay column moves both ends of the price change one session forward where available. "
               "Lower log loss and Brier score mean better probabilities.")


def _forward(symbol, provider, bars, h, frame, stale):
    from shadow_audit import check_shadow
    st.subheader("Laptop forecast journal")
    st.caption("Save today’s estimates, then use this button again after new prices arrive. "
               "The first forecast and first observed outcome are kept on this laptop. "
               "Delayed feeds cannot add forecasts. Revisions, gaps and uncertain publication times "
               "are excluded from the verified score.")
    save = st.button("Save and check forecasts", key="direction_save")
    try:
        log = check_shadow(symbol, provider, bars, h, frame, save=save)
    except (ValueError, sqlite3.Error, OSError):
        st.warning("Could not check the local journal. Check the price dates and local storage.")
        return
    if save and stale:
        st.warning("The price feed is delayed. No new forecast was saved.")
    if not log.empty:
        good = log[log.status.eq("Verified")]
        st.write(f"{len(log)} saved · {len(good)} verified for {symbol} over {h} sessions")
        if not good.empty:
            _history(good)
        st.dataframe(log[["issued_utc", "provider", "status", "outcome", "outcome_close"]], width="stretch")
        st.download_button("Export local journal", log.to_csv(index_label="origin"),
                           f"{symbol}-{h}-journal.csv", "text/csv", on_click="ignore")


def _snapshot():
    book = pd.read_csv(Path(__file__).with_name("direction_snapshot.csv"))
    st.subheader("Which forecasts deserve a closer look?")
    st.caption("Frozen study through 18 Dec 2026 for references and 19 Dec for crypto. "
               "Two separate blocks of 365 forecasts per market and horizon. "
               "The older and upgraded versions of Astra chose the same directions.")
    a, b, c = st.columns(3)
    a.metric("Astra", "55.77%", "25,647 correct", delta_color="off")
    b.metric("Challenger", "57.11%", "616 more than Astra", delta_color="off")
    c.metric("Repeat", "56.28%", "25,883 correct", delta_color="off")
    st.write("Only **BTC/USD over three days** passed the initial screen. It failed the earlier "
             "test on Bitfinex. No market qualified for trading. All remain available for research.")
    st.caption("The challenger’s lead over Repeat was 0.83 percentage points. The approximate 95% interval "
               "runs from −0.05 to +1.71 points, so the advantage is uncertain.")
    with st.expander("Review all 63 market and horizon tests"):
        st.markdown("**Retest** requires higher accuracy than Astra, Repeat, Drift and Majority, "
                    "lower log loss than Astra and at least 35% of both rises and falls caught in "
                    "each block. Where ECB data was checked, the challenger must also beat all four "
                    "on that source. **Pause** means it led in neither block or missed "
                    "the 35% minimum. **Watch** covers mixed results. These are research priorities.")
        st.write("On the same 3,650 one-session forex dates, refitting the challenger on ECB rates "
                 "changed accuracy from 64.82% to 52.19%. Daily reference rates may be revised and "
                 "can differ from the price available to trade.")
        view = book.sort_values(["min_edge", "recent_Challenger"], ascending=False)
        view = view.sort_values("research", key=lambda x: x.map({"Retest":0,"Watch":1,"Pause":2}),
                                kind="stable")
        display = view[["market", "sessions", "research"]].copy()
        display.columns = ["Market", "Sessions", "Priority"]
        for key, label in (("early_Challenger", "Earlier"), ("recent_Challenger", "Recent"),
                           ("recent_Astra", "Astra"), ("recent_Repeat", "Repeat"),
                           ("recent_Drift", "Drift"), ("recent_Majority", "Majority"),
                           ("recent_delayed", "Delayed"), ("ecb_challenger", "ECB test")):
            display[label] = view[key].map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption("Earlier and recent show the challenger. Comparisons use the recent period. "
                   "ECB reruns use common dates for 10 forex pairs at 1 and 3 sessions. "
                   "A dash means no matching test was run.")
        st.download_button("Download all market comparisons", book.to_csv(index=False),
                           "Astra-market-priorities.csv", "text/csv", on_click="ignore")
    with st.expander("Why three-day Bitcoin still needs testing"):
        st.dataframe(pd.DataFrame({
            "Exchange": ["Bitstamp", "Bitstamp", "Bitfinex", "Bitfinex"],
            "365 forecasts": ["Earlier", "Recent", "Earlier", "Recent"],
            "Astra accuracy": ["52.1%", "51.0%", "52.1%", "50.7%"],
            "Challenger accuracy": ["53.4%", "52.9%", "51.8%", "52.1%"],
            "Challenger net return": ["−20.5%", "−37.4%", "−25.0%", "−40.1%"],
        }), hide_index=True, width="stretch")
        st.caption("On the earlier Bitfinex dates, Majority scored 54.2% and the challenger "
                   "caught only 34.3% of falls. Simulated returns use three equal starts, "
                   "entry at the next close after each Higher forecast, exit three days later "
                   "and 0.10% fees plus 0.05% slippage each way. Cash earns zero. "
                   "The paper account runs separately.")
    return book


def direction_panel(load_market, forecast_market, private):
    book = _snapshot()
    st.divider()
    st.subheader("Run a fresh comparison")
    st.caption("The challenger learns when recent moves persist or reverse. It estimates probabilities "
               "for every date, including dates when Astra withholds a signal. It cannot place orders.")
    a, b, c = st.columns([1.5, 1, 1], vertical_alignment="bottom")
    symbol = a.selectbox("Market", sorted(book.market.unique()), index=sorted(book.market.unique()).index("BTC-USD"),
                         key="direction_symbol")
    h = b.selectbox("Sessions ahead", [1, 3, 7], index=1, key="direction_horizon")
    if c.button("Run comparison", type="primary", width="stretch"):
        st.session_state.direction_run = (symbol, h)
    if st.session_state.get("direction_run") != (symbol, h):
        return
    try:
        with st.spinner("Checking completed prices and earlier forecasts…"):
            bars, provider = load_market(symbol, datetime.now(timezone.utc).date().isoformat())
            base, quality, _ = forecast_market(bars, symbol, h)
            all_dates = pd.concat([base.predictions, base.latest.to_frame().T])
            frame = comparison(bars, h, all_dates)
    except (MarketDataError, ValueError) as exc:
        st.warning(f"Could not run this comparison. {exc}")
        return
    history = frame.iloc[:-1]
    st.markdown(f"**{symbol} · {h} sessions · {provider}**")
    st.caption(f"{len(history)} resolved forecasts from {history.index[0]:%d %b %Y} "
               f"through the outcome on {bars.index[-1]:%d %b %Y}. These prices can differ from the frozen study.")
    if quality.stale:
        st.warning("The feed is delayed. Current probabilities are hidden.")
    else:
        latest = frame.iloc[-1]
        distribution = pd.DataFrame({name: [latest[f"{name}_{col}"] for col in ("lower","flat","higher")]
                                     for name in ("Astra","Challenger")}, index=["Lower","Flat","Higher"]).T
        st.dataframe(_percent(distribution), width="stretch")
    _history(history)
    with st.expander("Understand the test"):
        st.write("The challenger gives 70% weight to a model of recent moves relative to volatility, "
                 "20% to historical probabilities after the last direction and 10% to Astra. "
                 "Every fit uses outcomes that ended before the forecast date.")
        st.write("Repeat copies the last move. Its probability scores use historical frequencies. "
                 "Drift follows the recent average return adjusted for volatility. Majority predicts "
                 "the most frequent outcome among the last 180 eligible forecasts. "
                 "Multi-session outcomes overlap, so the rows are related.")
    if symbol in SYMBOLS and not quality.missing:
        with st.expander("Stress test with trading costs"):
            st.write("Split the starting balance equally across possible start days. Buy only after a "
                     "Higher forecast at the following close, hold for the forecast horizon, then exit. "
                     "Charge 0.10% fees and 0.05% slippage each way. Idle cash earns zero. "
                     "This test uses every predicted direction and separate simulated balances.")
            costs = delayed_replay(history, bars, h)
            display = _percent(costs[["net_return","worst_phase","best_phase"]])
            display.columns = ["Net return", "Worst start", "Best start"]
            display.insert(0, "Entries", costs.entries)
            st.dataframe(display, width="stretch")
    else:
        st.caption("The cost test requires uninterrupted crypto closes. Reference prices cannot verify fills.")
    st.download_button("Download dated predictions", frame.to_csv(index_label="origin"),
                       f"{symbol}-{h}-comparison.csv", "text/csv", on_click="ignore")
    if private:
        _forward(symbol, provider, bars, h, frame, bool(quality.stale))
