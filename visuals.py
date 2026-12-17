"""Presentation helpers. HTML fragments only receive controlled labels and numbers."""

import altair as alt
import pandas as pd
import streamlit as st

from forecast import Forecast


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


def forecast_panel(result: Forecast, horizon: int, bars, crypto, demo, reference=None):
    p = result.probability
    price = bars.close.iloc[-1]
    value = reference.display(price) if reference else quote(price, crypto)
    target = "a reference rate above" if reference else "closing above"
    date = bars.index[-1] + pd.Timedelta(days=horizon) if crypto else None
    unit = "day" if crypto else "session"
    label = f"{horizon}-{unit} forecast" if not demo else f"{horizon}-session demo"
    target_time = date.strftime("%d %b %Y UTC") if crypto else f"After {horizon} {unit}{'s' if horizon > 1 else ''}"
    diff = 100 * (p - result.baseline_probability)
    comparison = (f"{abs(diff):.1f} percentage points {'above' if diff > 0 else 'below'}"
                  if abs(diff) >= 0.05 else "in line with")
    assessment = ("Near an even split" if abs(p - 0.5) < 0.05 else
                  "Leans higher" if p >= 0.5 else "Leans flat or lower")
    st.html(f"""
    <section class="ast-panel" aria-label="Forecast probability">
      <div class="ast-split">
        <div class="ast-label">{label.upper()}</div>
        <div class="ast-date">{target_time}</div>
      </div>
      <div>
        <div class="ast-big">{p:.1%}</div>
        <div class="ast-target">Estimated chance of {target}
          <b>{value}</b></div>
        <div class="ast-track"><b style="width:{100*p:.3f}%"></b></div>
        <div class="ast-split"><strong>Higher {p:.1%}</strong><span>Flat or lower {1-p:.1%}</span></div>
      </div>
      <div class="ast-note"><b>{assessment}</b><br>
        The estimate is {comparison} the historical benchmark
        of {result.baseline_probability:.1%} over {result.train_count:,} training examples.
      </div>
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
