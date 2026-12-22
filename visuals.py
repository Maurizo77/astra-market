"""Presentation helpers. HTML fragments only receive controlled labels and numbers."""

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from forecast import Forecast, MIN_RELIABILITY, reliability_text


def masthead() -> None:
    st.html("""
    <div class="ast-brand">
      <div class="ast-lockup">
        <div>Astra <span>Market</span></div>
      </div>
      <div class="ast-meta"><i></i> Simulation only &nbsp; · &nbsp; No real money</div>
    </div>
    """)


def quote(value: float, usd: bool) -> str:
    digits = 2 if value >= 100 else 3 if value >= 10 else 5
    if value < 0.001 or value >= 1e10:
        return ("$" if usd else "") + f"{value:.5g}"
    return ("$" if usd else "") + f"{value:,.{digits}f}"


def price_heading(bars, title, pair, source, crypto, reference=None):
    price = bars.close.iloc[-1]
    value = reference.display(price) if reference else quote(price, crypto)
    change = price / bars.close.iloc[-2] - 1
    tone = "ast-up" if change >= 0 else "ast-down"
    date = bars.index[-1].strftime("%d %b %Y")
    if not reference:
        date += " close UTC" if crypto else " close"
    st.html(f"""
    <div class="ast-pair">{title} <span>{pair}</span></div>
    <div class="ast-price">{value}
      <span class="{tone}">{change:+.2%} &nbsp; 1 session</span>
    </div>
    <div class="ast-caption">{source} &nbsp; · &nbsp; {date}</div>
    """)


def _direction(label, probability, tone):
    if 0 < probability < .001:
        percent = "&lt;0.1%"
    elif .999 < probability < 1:
        percent = "&gt;99.9%"
    else:
        percent = f"{probability:.1%}"
    return f"""
      <div class="ast-direction ast-{tone}">
        <span>{label} </span>
        <div class="ast-track" aria-hidden="true"><i style="width:{probability:.4%}"></i></div>
        <b>{percent}</b>
      </div>"""


def forecast_panel(result: Forecast, horizon: int, bars, crypto, demo, reference=None):
    price = bars.close.iloc[-1]
    value = reference.display(price) if reference else quote(price, crypto)
    target = "a reference rate above" if reference else "closing above"
    date = bars.index[-1] + pd.Timedelta(days=horizon) if crypto else None
    unit = "day" if crypto else "session"
    label = f"{horizon}-{unit} forecast" if not demo else f"{horizon}-session demo"
    target_time = date.strftime("%d %b %Y UTC") if crypto else f"After {horizon} {unit}{'s' if horizon > 1 else ''}"
    assessment = "No trade" if result.call == "Abstain" else f"{result.call} call"
    st.html(f"""
    <section class="ast-panel" aria-label="Forecast probability">
      <div class="ast-split">
        <div class="ast-label">{label.upper()}</div>
        <div class="ast-date">{target_time}</div>
      </div>
      <div>
        {_direction("Higher", result.probability, "rise")}
        {_direction("Flat", result.flat_probability, "flat")}
        {_direction("Lower", result.down_probability, "fall")}
        <div class="ast-target">Higher means {target} <b>{value}</b>.
          Flat means no change.</div>
      </div>
      <div class="ast-note"><b>{assessment}</b><br>
        {escape(str(result.reason).rstrip("."))}.
      </div>
    </section>
    """)


def outlook_panel(result: Forecast, bars, crypto, reference=None):
    """Explain the forecast horizon in the same units as the price chart."""
    row = result.latest
    price = float(bars.close.iloc[-1])

    def level(move):
        value = price * (1 + move)
        return reference.display(value) if reference else quote(value, crypto)

    def metric(label, value, note):
        return f"""<div class="ast-fact">
            <div class="ast-kicker">{escape(label)}</div>
            <div class="ast-value">{escape(value)}</div>
            <div class="ast-caption">{escape(note)}</div>
        </div>"""

    count = int(row.confidence_n)
    confidence = reliability_text(row.confidence, count)
    support = f"{count} similar forecasts"
    if count < MIN_RELIABILITY:
        support = f"{count} similar forecasts · Minimum {MIN_RELIABILITY}"
    trend = {"Rising": "Rising", "Falling": "Falling", "Range": "Sideways"}[row.trend_state]
    gap = f"Top two outcomes differ by {100 * row.probability_gap:.1f} percentage points"
    size = f"{row.expected_move:.2%}"
    net = f"{row.expected_return:+.2%}" if abs(row.expected_return) >= .00005 else "≈ 0.00%"
    implied = f"Implied price {level(row.expected_return)}"
    interval = f"{level(row.return_p10)} – {level(row.return_p90)}"
    st.html(f"""
    <section class="ast-outlook" aria-label="Forecast details">
      <div class="ast-facts">
        {metric("Expected move size", size, "Average size in either direction")}
        {metric("Expected change", net, implied)}
        {metric("Estimated price range", interval, f"10th to 90th percentile · {int(row.move_n)} past moves")}
      </div>
      <div class="ast-facts">
        {metric("Market regime", trend, f"{row.regime} volatility")}
        {metric("Direction reliability", confidence, support)}
        {metric("Direction uncertainty", row.uncertainty, gap)}
      </div>
      <div class="ast-foot">Prices can move outside this range. Reliability estimates how often the
        most likely direction was correct in similar cases. A correct forecast can still lose money.</div>
    </section>
    """)


def price_chart(bars, period: int, candles: bool, crypto: bool, reference=None):
    frame = bars.copy()
    frame["mean"] = frame.close.rolling(20).mean()
    frame = frame.tail(period).rename_axis("date").reset_index()
    # Encode dates without a local-time offset in clients outside UTC.
    frame["session"] = frame.date.dt.strftime("%d %b %Y")
    frame["date"] = frame.date.dt.strftime("%Y-%m-%d")
    fmt = ("," + (".2f" if frame.close.iloc[-1] >= 100 else ".5~f"))
    if frame.close.iloc[-1] < 0.001 or frame.close.iloc[-1] >= 1e10:
        fmt = ".4g"
    fmt = f",.{reference.digits}f" if reference else ("$" if crypto else "") + fmt
    date_format = "%b %Y" if period > 330 else "%d %b"
    x = alt.X("date:T", title=None, scale=alt.Scale(type="utc"),
              axis=alt.Axis(format=date_format, tickCount=5, labelOverlap=True, grid=False))
    scale = alt.Scale(zero=False)
    axis = alt.Axis(format=fmt, tickCount=5)
    base = alt.Chart(frame).encode(x=x)
    fields = ["open", "high", "low", "close"] if candles else ["close"]
    tooltip = [alt.Tooltip("session:N", title="Session")]
    tooltip += [alt.Tooltip(f"{field}:Q", title=reference.unit if reference else field.title(),
                            format=fmt) for field in fields]
    tooltip += [alt.Tooltip("mean:Q", title="20-session average", format=fmt)]
    if candles:
        colors = alt.condition("datum.close >= datum.open", alt.value("#108478"), alt.value("#c85066"))
        wick = base.mark_rule().encode(
            y=alt.Y("low:Q", title=None, scale=scale, axis=axis),
            y2="high:Q", color=colors, tooltip=tooltip,
        )
        body = base.mark_bar(size=max(1, int(360 / period))).encode(
            y=alt.Y("open:Q", title=None, scale=scale, axis=axis),
            y2="close:Q", color=colors, tooltip=tooltip,
        )
        price = wick + body
    else:
        line = base.mark_line(color="#08796f", strokeWidth=2.3, clip=True).encode(
            y=alt.Y("close:Q", title=None, scale=scale, axis=axis)
        )
        nearest = alt.selection_point(nearest=True, on="pointerover", fields=["date"],
                                      clear="pointerout", empty=False)
        hover = base.mark_point(size=65, filled=True, color="#08796f").encode(
            y=alt.Y("close:Q", title=None, scale=scale, axis=axis),
            opacity=alt.condition(nearest, alt.value(1), alt.value(0)), tooltip=tooltip,
        ).add_params(nearest)
        rule = base.mark_rule(color="#a2b5bf").transform_filter(nearest)
        price = line + rule + hover
    average = base.mark_line(color="#8c7cc8", strokeDash=[5, 4], strokeWidth=1.7).encode(
        y=alt.Y("mean:Q", title=None, scale=scale, axis=axis)
    )
    chart = (price + average).properties(height=183, background="white").configure_view(stroke=None).configure_axis(
        labelColor="#597284", labelPadding=7, domain=False, ticks=False, gridColor="#e9eef2",
    )
    st.altair_chart(chart, width="stretch", theme=None)
    name = "Reference rate" if reference else ("Daily candles" if candles else "Closing price")
    st.html(f'<div class="ast-meta"><i></i>{name} &nbsp; <span style="color:#8c7cc8">┄┄</span> 20-session average</div>')
