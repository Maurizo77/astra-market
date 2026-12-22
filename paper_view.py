"""Streamlit views for isolated laptop paper trading and stateless public replays."""

from datetime import datetime, timezone
from html import escape
import os
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

from market_data import MarketDataError, SYMBOLS
from paper_engine import Rules
from paper_replay import replay
from visuals import quote
from automatic import AUTO, CLASSIC


def private_mode():
    # Never infer permissions from a viewer's URL, headers, or request parameters.
    return (os.environ.get("ASTRA_LOCAL_PAPER") == "1"
            and st.get_option("server.address") == "127.0.0.1")


def _cash(value):
    return f"{'-' if value < -0.005 else ''}${abs(value):,.2f}"


def _metrics(account, trades):
    delta = account.equity - 1000
    closed = trades[trades.side == "SELL"]
    wins = int((closed.pnl > 0).sum())
    columns = st.columns(4)
    items = [
        ("Virtual equity", _cash(account.equity), f"{_cash(account.cash)} available cash"),
        ("Net profit / loss", _cash(delta), f"{delta / 1000:+.2%} since start"),
        ("Open position", _cash(account.qty * account.last_price),
         f"{account.qty:,.8f} units" if account.qty else "Holding cash"),
        ("Closed trades", str(len(closed)), f"{wins} profitable · {_cash(account.fees)} fees"),
    ]
    for idx, (column, (label, value, sub)) in enumerate(zip(columns, items)):
        tone = "negative" if idx == 1 and delta < 0 else "positive" if idx == 1 and delta > 0 else ""
        column.html(f"""<div class="paper-metric"><div class="ast-kicker">{label}</div>
          <div class="ast-stat {tone}">{value}</div><div class="ast-caption">{sub}</div></div>""")


def _equity_curve(history):
    compare = "benchmark" in history
    fields = ["equity", "benchmark"] if compare else ["equity"]
    frame = history[["time", *fields]].copy()
    frame["time"] = pd.to_datetime(frame.time, utc=True, format="ISO8601")
    # Keep month-long account histories within the chart's row limit.
    if len(frame) > 4000:
        frame = frame.set_index("time").resample("30min").last().dropna().reset_index()
        st.caption("Showing the last mark of each 30-minute block.")
    data = frame.melt(id_vars="time", var_name="series", value_name="amount")
    data["series"] = data.series.map({"equity": "Strategy", "benchmark": "Buy and hold"})
    duration = (frame.time.max() - frame.time.min()).total_seconds()
    time_format = "%d %b" if compare else "%H:%M:%S" if duration < 600 else "%d %b %H:%M"
    x = alt.X("time:T", title="UTC", scale=alt.Scale(type="utc"),
              axis=alt.Axis(format=time_format, tickCount=5, grid=False, labelOverlap=True))
    y = alt.Y("amount:Q", title=None, scale=alt.Scale(zero=False),
              axis=alt.Axis(format="$,.2f", tickCount=5))
    color = alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom") if compare else None,
                      scale=alt.Scale(domain=["Strategy", "Buy and hold"], range=["#08796f", "#8973bd"]))
    chart = alt.Chart(data).encode(x=x, y=y, color=color)
    lines = chart.mark_line(strokeWidth=2.4)
    nearest = alt.selection_point(nearest=True, on="pointerover", clear="pointerout",
                                  fields=["time", "series"], empty=False)
    points = chart.mark_circle(size=80).encode(
        tooltip=[alt.Tooltip("time:T", title="UTC", format="%d %b %Y %H:%M"),
                 alt.Tooltip("series:N", title="Portfolio"),
                 alt.Tooltip("amount:Q", title="Value", format="$,.2f")],
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
    ).add_params(nearest)
    base = alt.Chart(pd.DataFrame({"start": [1000.0]})).mark_rule(
        color="#9aafbd", strokeDash=[3, 5]).encode(y="start:Q")
    st.altair_chart((base + lines + points).properties(height=214, background="white")
                    .configure_view(stroke=None).configure_axis(
                        labelColor="#597284", gridColor="#e9eef2", domain=False, ticks=False),
                    width="stretch", theme=None)


def _report(account, marks, trades, symbol):
    _metrics(account, trades)
    compare = "benchmark" in marks
    left, right = st.columns([1.7, 1], gap="medium")
    with left, st.container(border=True, key="paperChart"):
        st.markdown("**Portfolio value · USD**")
        if len(marks) >= 2:
            _equity_curve(marks)
        else:
            st.info("The equity chart starts after two price checks. Your account begins with $1,000 in virtual cash.")
        if compare:
            st.caption(f"Buy and hold ended at {_cash(marks.benchmark.iloc[-1])} after investing the full "
                       "$1,000 at the first open. Both portfolios include entry costs.")
        else:
            st.caption("Up to 8,640 recent price checks. The complete trade log is stored on this laptop.")
    with right, st.container(border=True, key="paperTotals"):
        st.markdown("**Profit and risk**")
        drawdown = 0
        if not marks.empty:
            peaks = marks.equity.cummax()
            if compare or len(marks) < 8640:
                peaks = peaks.clip(lower=1000)
            drawdown = (marks.equity / peaks - 1).min()
        entries = [
            ("Realized P/L", _cash(account.realized)),
            ("Unrealized P/L", _cash(account.unrealized)),
            ("Fees paid", _cash(account.fees)),
            ("Largest decline in view", f"{drawdown:.2%}"),
            ("Entry price", quote(account.entry, True) if account.qty else "—"),
            ("Last price", quote(account.last_price, True) if account.last_price else "Waiting"),
        ]
        st.html("".join(f'<div class="paper-row"><span>{k}</span><b>{v}</b></div>' for k, v in entries))
        st.caption("Open positions are valued at the last price. Selling costs apply only when a sale occurs.")
    with st.container(border=True, key="paperLog"):
        fills, decisions = st.tabs(["Trade log", "Price checks"])
        for section, frame, name in ((fills, trades, "trades"), (decisions, marks, "checks")):
            with section:
                if frame.empty:
                    st.caption("No simulated trades yet." if name == "trades" else "Waiting for a verified quote.")
                    continue
                table = frame.iloc[::-1].copy()
                table["time"] = pd.to_datetime(table.time, utc=True, format="ISO8601").dt.strftime("%d %b %Y %H:%M:%S")
                for column in ("price", "cash", "equity", "benchmark", "fee", "pnl"):
                    if column in table:
                        formatter = (lambda price: quote(price, True)) if column == "price" else _cash
                        table[column] = table[column].map(formatter)
                if "pnl" in table:
                    table.loc[table.side == "BUY", "pnl"] = "—"
                if "probability" in table:
                    table["probability"] = table.probability.map(lambda p: f"{p:.1%}" if pd.notna(p) else "—")
                table["qty"] = table.qty.map("{:.8f}".format)
                labels = {"time": "Time (UTC)", "side": "Action", "qty": "Units", "fee": "Fee",
                          "pnl": "Net P/L", "price": "Fill" if name == "trades" else "Market",
                          "probability": "Higher", "reason": "Decision", "cash": "Cash",
                          "equity": "Value", "benchmark": "Buy and hold", "provider": "Source"}
                st.dataframe(table.rename(columns=labels), hide_index=True, width="stretch",
                             height="auto" if len(table) <= 8 else 345)
                label = "replay" if compare else "paper"
                st.download_button(f"Download {name}", frame.assign(symbol=symbol, mode=label).to_csv(index=False),
                                   f"{symbol}_{label}_{name}.csv", "text/csv", on_click="ignore")


def _explain(rules: Rules):
    st.markdown(
        f"**Entry** · Invest {rules.allocation:.0%} of available cash if the chance of a higher daily close "
        f"is at least {rules.buy:.0%} and the model calls Higher. Hold one long position at a time, without leverage.\n\n"
        f"**Exit** · Sell on a Lower call with upside probability at {rules.sell:.0%} or less, a {rules.stop_loss:.0%} drop from "
        f"the entry price, or a {rules.take_profit:.0%} gain. No re-entry on the same UTC day.\n\n"
        f"**Daily limit** · A {rules.daily_loss:.0%} decline in account value from the previous day's last "
        "mark closes the position and blocks entries until the next UTC day. Prices can jump past a limit "
        "between checks.\n\n"
        "**Abstain** · No forecast-driven trades. Manual and price exits remain active. "
        "A call requires at least 55% directional probability and historical reliability, "
        "a recent advantage over both benchmarks and a passing uncertainty check.\n\n"
        f"**Costs** · Each fill assumes a {rules.fee:.2%} fee and {rules.slippage:.2%} adverse price movement. "
        "These are example settings. No exchange orders are sent."
    )


def _banner(title, status, line):
    st.html(f"""<div class="paper-header"><div class="ast-split">
      <div class="paper-title">{escape(title)}</div><div class="paper-tag">{escape(status)}</div>
      </div><div class="paper-line">{escape(line)}</div></div>""")


@st.fragment(run_every=10)
def account_view():
    if not private_mode():
        return
    import paper_bot as bot
    try:
        state, account, marks, trades = bot.snapshot()
    except (sqlite3.Error, ValueError, TypeError):
        st.error("Unable to read the local paper account. Check local/virtual.sqlite3 before restarting.")
        return
    current = datetime.now(timezone.utc)
    mode = state["mode"]
    signal = state["probability"] if state["signal_day"] == current.date().isoformat() else None
    status = {"auto": "Automatic", "pause": "Buys paused", "exit": "Exit pending"}[mode]
    if account.locked and mode == "auto":
        status = "Daily loss limit"
    if state["checked"] and (current - datetime.fromisoformat(state["checked"])).total_seconds() > 390:
        status = "Check overdue"
        st.warning("The last check is overdue. Verify that the local worker and internet connection are running.")
    if state["error"]:
        st.warning(state["error"])
    if state["due"] == 0:
        status = "Check queued"
    info = "Waiting for today's daily estimate."
    if signal is not None:
        info = f"{signal:.1%} chance of a higher close · {bot.RULES.buy:.0%} entry threshold · {state['feed']} daily data"
    _banner("Bitcoin · Virtual account", status, info)
    if signal is not None:
        st.caption(f"Daily signal · {state['signal_call']} · {state['signal_reason']}")
    if not marks.empty:
        last = marks.iloc[-1]
        when = datetime.fromisoformat(account.last_time)
        st.caption(f"Last decision · {last.reason} · BTC/USD at {quote(last.price, True)} "
                   f"from {last.provider} · {when:%d %b %Y %H:%M:%S} UTC")
    controls = st.columns([1, 1.15, 1.4], vertical_alignment="center")
    pending = mode == "exit"
    action = None
    if controls[0].button("Check now", icon=":material/refresh:", width="stretch", disabled=state["due"] == 0):
        action = "check"
    paused = mode == "pause"
    if controls[1].button("Resume buys" if paused else "Pause buys", disabled=pending,
                          type="primary", width="stretch"):
        action = "auto" if paused else "pause"
    if controls[2].button("Close position & pause", disabled=pending or not account.qty, width="stretch"):
        action = "exit"
    if action:
        try:
            bot.request(action)
            st.rerun(scope="app")
        except (sqlite3.Error, ValueError):
            st.error("The request could not be applied. Check the latest status and try again.")
    if pending:
        st.info("A simulated sale is queued for the next verified price. New buys will stay paused.")
    st.caption("Checks every 5 minutes while this laptop is awake, online and running Astra. "
               "Pausing buys keeps exits active. This view refreshes every 10 seconds.")
    with st.expander("Paper strategy · " + state["strategy"]):
        strategy = st.radio("Daily model", [CLASSIC, AUTO], index=int(state["strategy"] == AUTO),
                            horizontal=True, key="account_strategy")
        st.caption("Switching refreshes the next virtual decision. It keeps the balance, position, "
                   "safety exits and pause setting. Auto select uses daily candles only.")
        if st.button("Apply to virtual account", disabled=pending or strategy == state["strategy"]):
            try:
                bot.choose_strategy(strategy)
            except (sqlite3.Error, ValueError):
                st.error("Could not switch strategy. Check the pending order and try again.")
            else:
                st.rerun(scope="app")
    with st.expander("Trading rules and costs"):
        _explain(bot.RULES)
        st.caption("Today's forecast compares the next UTC close to the prior close. A purchase partway "
                   "through the day may fill at a different price. Checks missed offline are not reconstructed.")
    _report(account, marks, trades, bot.SYMBOL)


def replay_view(load_market, forecast_market, select_market=None):
    with st.container(border=True, key="paperOptions"):
        a, b, c = st.columns([1.3, 1, .7], vertical_alignment="bottom")
        symbol = a.selectbox("Replay market", SYMBOLS)
        days = b.selectbox("Period", [30, 90, 180], index=1, format_func=lambda n: f"{n} days")
        refresh = c.button("Refresh", icon=":material/refresh:", width="stretch")
        strategy = st.radio("Replay strategy", [CLASSIC, AUTO], horizontal=True, key="replay_strategy")
        with st.expander("Adjust replay rules"):
            left, mid, right = st.columns(3)
            buy = left.slider("Buy at or above (%)", 51, 80, 55)
            sell = left.slider("Sell at or below (%)", 20, 50, 45)
            allocation = mid.slider("Cash per entry (%)", 5, 100, 20, 5)
            daily = mid.slider("Daily loss limit (%)", 1, 10, 2)
            stop = right.slider("Stop loss (%)", 1, 15, 3)
            take = right.slider("Take profit (%)", 1, 30, 6)
            rules = Rules(buy=buy/100, sell=sell/100, allocation=allocation/100,
                          stop_loss=stop/100, take_profit=take/100, daily_loss=daily/100)
            _explain(rules)
    day = datetime.now(timezone.utc).date().isoformat()
    if refresh:
        load_market.clear(symbol, day)
    try:
        with st.spinner("Replaying past daily forecasts…"):
            bars, source = load_market(symbol, day)
            model = select_market if strategy == AUTO else forecast_market
            result, _, _ = model(bars, symbol, 1)
            scores = result.predictions
            account, marks, trades = replay(bars, scores.probability, days, rules, scores.call)
    except (MarketDataError, ValueError) as exc:
        st.warning(f"Replay unavailable. {exc}")
        return
    _banner(f"{symbol} · {strategy} · {days}-day replay", "Historical simulation",
            f"{source} · {bars.index[-days]:%d %b %Y} to {bars.index[-1]:%d %b %Y} UTC · $1,000 starting cash")
    st.caption(f"The model abstained on {scores.call.tail(days).eq('Abstain').sum()} of {days} days. "
               "Sliders can tighten the model’s thresholds. Price exits still apply on abstentions.")
    st.caption("Each replay starts over. Signals use the previous close and fill at the next open. "
               "Risk checks use only daily opens and closes, so intraday moves can be missed. "
               "Replay settings never affect the private laptop account.")
    _report(account, marks, trades, symbol)
