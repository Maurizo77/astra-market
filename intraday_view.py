"""Read-only timeframe comparison. Daily models never consume intraday quotes."""
import pandas as pd
import streamlit as st

from history_audit import audit_history
from intraday import HISTORY, INTERVALS, alignment, fetch_intraday, indicators
from markets import REFERENCES


@st.cache_data(ttl=60, max_entries=24, show_spinner=False)
def _snapshot(symbol, minute):
    # Include the UTC minute in the key to avoid stale data across a boundary.
    return fetch_intraday(symbol, minute)


def _comparison(bars, provider, windows, crypto, stale):
    """Use dates for published references and actual closing instants for candles."""
    charts, rows = {}, []

    def add(interval, data, source, as_of):
        chart = indicators(data)
        charts[interval] = chart
        last = chart.iloc[-1]
        rows.append({"Interval": interval, "Trend": last.trend_state,
                     "1 bar": last.change_1, "5 bars": last.change_5,
                     "20 bars": last.change_20, "Close": last.close,
                     "Through": as_of, "Source": source})

    for minutes, window in windows.items():
        label = INTERVALS[minutes]
        if window.bars is None:
            rows.append({"Interval": label, "Trend": "Unavailable", "Source": window.issue})
        else:
            add(label, window.bars, window.source, window.bars.index[-1].strftime("%d %b %H:%M"))
    day = bars.index[-1]
    through = ((day + pd.Timedelta(days=1)).strftime("%d %b %H:%M") if crypto
               else day.strftime("%d %b %Y"))
    add("Daily", bars, provider, through)
    trends = [row["Trend"] for row in rows if row["Interval"] in charts]
    if stale:
        trends.pop()  # Delayed daily data cannot contribute to alignment.
    return pd.DataFrame(rows), charts, alignment(trends)


def _detail(charts, crypto):
    options = list(charts)
    label = "Daily"
    if len(options) > 1:
        label = st.segmented_control("Chart interval", options, default=options[0],
                                     required=True, key="detail_interval")
    chart = charts[label]
    last = chart.iloc[-1]
    move = f"{last.change_1:+.3%}"
    gap = f"{last.ema8 / last.ema21 - 1:+.3%}"
    st.markdown(f"**{label} · {last.trend_state}**　 Last move {move}　 EMA gap {gap}")
    prices = chart[["close", "ema8", "ema21"]].copy()
    prices.columns = ["Close", "EMA 8", "EMA 21"]
    if label != "Daily":
        prices.index = prices.index.tz_convert("UTC").tz_localize(None)
        prices.index.name = "End of interval (UTC)"
    else:
        prices.index.name = "UTC trading day" if crypto else "Publication date"
    st.line_chart(prices, color=["#9aabb9", "#09766b", "#be6816"], height=270)
    st.caption(f"The chart shows {HISTORY} completed observations. A rising or falling trend "
               "requires the gap between the 8 and 21 bar exponential moving averages to "
               "exceed one standard deviation of the last 14 log returns. Smaller gaps count "
               "as a range. Each percentage compares closing prices a stated number of bars apart.")


def timeframe_panel(bars, symbol, kind, result, provider, *, refresh=False):
    crypto = kind == "crypto"
    minute = pd.Timestamp.now(tz="UTC").floor("min")
    quality = audit_history(bars, crypto, today=minute)
    with st.container(border=True, key="timeframes"):
        st.markdown(f"### {symbol.replace('-', '/')} · Timeframes")
        windows = {}
        if crypto:
            st.caption(f"Snapshot at {minute:%d %b %Y %H:%M} UTC. Refresh for newer candles. "
                       "Each row uses one exchange. Prices can differ across exchanges.")
            if refresh:
                _snapshot.clear(symbol, minute)
            with st.spinner("Checking completed exchange candles…"):
                windows = _snapshot(symbol, minute)
        else:
            st.info("Forex and metals use published daily rates. This feed has no minute or "
                    "hourly history. Each bar below is one published weekday rate.")
        frame, charts, (status, note) = _comparison(
            bars, provider, windows, crypto, quality.stale)
        a, b, c = st.columns(3)
        if crypto:
            a.metric("Trend agreement", status)
            st.caption(note)
        else:
            a.metric("Daily trend", frame.iloc[-1]["Trend"])
        b.metric("Daily volatility", result.latest.regime)
        c.metric("Astra · selected horizon", f"{result.probability:.1%} higher")
        st.caption("Intraday trends describe past moves. They do not change the daily forecast "
                   "or trigger paper trades.")
        if crypto and len(charts) < len(INTERVALS) + 1:
            st.info(f"Astra requires {HISTORY} consecutive, active candles through the latest "
                    "completed interval. A gap or delay hides that interval. Try Refresh later.")
        decimals = (REFERENCES[symbol].digits if not crypto else
                    6 if bars.close.iloc[-1] < 10 else 2)
        config = {label: st.column_config.NumberColumn(format="%+.3f%%")
                  for label in ("1 bar", "5 bars", "20 bars")}
        frame[list(config)] *= 100
        config["Close"] = st.column_config.NumberColumn(format=f"%.{decimals}f")
        config["Through"] = "Ended (UTC)" if crypto else "Published"
        st.dataframe(frame, hide_index=True, column_config=config, height="content", width="stretch")
        _detail(charts, crypto)
