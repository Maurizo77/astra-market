"""Two distinct records: reconstructed walk-forward outcomes and the private issued ledger."""
from datetime import datetime, timezone
import sqlite3

import pandas as pd
import streamlit as st

from audit_worker import issued_report
from automatic import AUTO, CLASSIC
from evaluation import evaluate
from forecast import HORIZONS
from market_data import MarketDataError, SYMBOLS
from markets import REFERENCES


def percent(number):
    return "—" if pd.isna(number) else f"{number:.1%}"


def _movement_scores(scores):
    """Pair each estimate with its outcome. Never count missing intervals as misses."""
    target = "forward_return" if "forward_return" in scores else "realized_return"
    values = scores.reindex(columns=[target, "expected_move", "return_p10", "return_p90"])
    values = values.apply(pd.to_numeric).astype(float)
    realized = values[target]
    predicted = values.expected_move.where(realized.notna() & values.expected_move.ge(0))
    actual = realized.abs().where(predicted.notna())
    lower, upper = values.return_p10, values.return_p90
    inside = realized.between(lower - 1e-12, upper + 1e-12)
    return pd.DataFrame({
        "expected_move": predicted, "actual_move": actual,
        "absolute_move_error": (actual - predicted).abs(),
        "in_range": inside.astype("boolean").where(realized.notna() & lower.le(upper)),
    })


def movement_review(scores, label=None):
    """Summarize resolved estimates, including forecasts that issued no signal."""
    label = label or (AUTO if "selected_model" in scores else CLASSIC)
    scored = _movement_scores(scores)
    n = scored.absolute_move_error.count()
    if not n:
        st.caption(f"{label} · No resolved move estimates yet. Earlier entries may lack estimates.")
        return
    ranges = scored.in_range.dropna()
    coverage = (f"{percent(ranges.mean())} inside the estimated 80% range "
                f"({int(ranges.sum())} of {len(ranges)})" if len(ranges) else "No ranges to score")
    st.markdown(f"**{label} · {n} resolved move estimates**  \n"
                f"Average size forecast **{scored.expected_move.mean():.2%}** · "
                f"Actual **{scored.actual_move.mean():.2%}** · "
                f"Mean absolute error **{100 * scored.absolute_move_error.mean():.2f} percentage points**")
    decisions = scores.loc[scored.expected_move.notna()].reindex(columns=["uncertainty", "call"]).dropna()
    high = decisions.loc[decisions.uncertainty.eq("High")]
    if decisions.empty:
        withheld = "No uncertainty labels to review"
    elif high.empty:
        withheld = "No forecasts marked high uncertainty"
    else:
        withheld = (f"Signal withheld on {high.call.eq('Abstain').sum()} of {len(high)} "
                    "forecasts marked high uncertainty")
    st.caption(f"{coverage} · {withheld}. Move size ignores direction. Range checks use the signed return.")


def records(scores, strategy):
    """Score abstentions as class estimates only. Retain the true decision separately."""
    frame = scores.copy()
    frame["strategy"] = strategy
    frame["month"] = frame.outcome_date.dt.strftime("%Y-%m")
    frame["correct"] = frame.forecast_class.eq(frame.actual)
    frame["called"] = frame.call.isin(["Higher", "Lower"])
    direction = frame.call.map({"Higher": 1, "Lower": -1})
    frame["call_correct"] = direction.eq(frame.actual).astype("boolean").where(frame.called)
    if "expected_move" in frame:
        moves = _movement_scores(frame)
        for field in ("actual_move", "absolute_move_error", "in_range"):
            frame[field] = moves[field]
    return frame.rename_axis("forecast_date").reset_index()


def breakdown(rows, groups):
    table = rows.groupby(groups, sort=True).agg(
        Forecasts=("correct", "size"), Accuracy=("correct", "mean"),
        Calls=("called", "sum"), Coverage=("called", "mean"),
        **{"Call accuracy": ("call_correct", "mean")},
    ).reset_index()
    for name in ("Accuracy", "Coverage", "Call accuracy"):
        table[name] = table[name].map(percent)
    return table


def _issued_view():
    st.caption("The laptop checks outstanding forecasts at startup and every hour while Astra is running. "
               "Only a later observation from the same source can resolve an entry. Each channel keeps its "
               "first forecast for the date. Dashboard and paper forecasts can share a date.")
    try:
        rows = issued_report()
    except (OSError, sqlite3.Error, ValueError):
        st.warning("Could not read the laptop forecast log. Retry after the next update.")
        return
    if rows.empty:
        st.info("No issued forecasts yet. Open Forecasts on this laptop and select an online market.")
        return
    for column, field, label in zip(st.columns(3), ("symbol", "channel", "horizon"),
                                    ("Market", "Source", "Horizon in sessions"), strict=True):
        values = sorted(rows[field].unique().tolist())
        selected = column.selectbox(label, ["All", *values], key="issued_" + field)
        if selected != "All":
            rows = rows[rows[field] == selected]
    outcome = rows.correct.dropna()
    calls = rows.call_correct.dropna()
    a, b, c, d = st.columns(4)
    a.metric("Resolved", len(outcome))
    b.metric("Waiting for prices", len(rows) - len(outcome))
    c.metric("Class accuracy", percent(outcome.mean()))
    d.metric(f"Accuracy on {len(calls)} calls", percent(calls.mean()))
    st.caption("Class accuracy includes abstentions. A dash means no resolved examples. "
               "Early forecasts may lack model selection and reliability fields.")
    movement_review(rows, "Saved forecasts")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button("Download saved forecasts", rows.to_csv(index=False),
                       "Astra-issued-forecasts.csv", "text/csv", on_click="ignore")


def reports_view(load_market, forecast_market, select_market, *, owner=False, membership=False):
    st.subheader("Performance reports")
    if owner:
        section = st.radio("Report type", ["Issued forecasts", "Walk-forward test"], horizontal=True)
        if section == "Issued forecasts":
            _issued_view()
            return
    extended = bool(owner or membership)
    st.caption("Walk-forward test · Each forecast uses information available before its outcome. "
               "These are simulations reconstructed from today's data. Price revisions can change the results.")
    with st.container(border=True):
        left, mid, right = st.columns([1.5, 1, 1])
        symbol = left.selectbox("Report market", [*SYMBOLS, *REFERENCES])
        horizon = mid.selectbox("Sessions ahead", HORIZONS)
        n = right.selectbox("Resolved forecasts", [30, 90, 180] if extended else [30],
                            index=2 if extended else 0, disabled=not extended)
        compare = st.checkbox("Compare Auto select with Astra on the same dates", value=False)
        if not extended:
            st.caption("Free summary · Customers with Pro access can compare up to 180 forecasts, "
                       "review monthly and model breakdowns, and export the combined report.")
    try:
        with st.spinner("Checking completed sessions and matching forecast dates…"):
            bars, provider = load_market(symbol, datetime.now(timezone.utc).date().isoformat())
            base, quality, _ = forecast_market(bars, symbol, horizon)
            scores = {CLASSIC: base.predictions.tail(n)}
            if compare:
                auto, _, _ = select_market(bars, symbol, horizon)
                scores[AUTO] = auto.predictions.tail(n)
                if not scores[AUTO].index.equals(scores[CLASSIC].index):
                    raise ValueError("The two strategies need matching dates. Try a longer price history.")
            results = {name: evaluate(frame, bars, horizon, symbol in SYMBOLS)
                       for name, frame in scores.items()}
    except (MarketDataError, ValueError) as exc:
        st.warning(f"Report unavailable. {exc}")
        return
    if quality and quality.stale:
        st.warning("The market feed is delayed. Results stop at the last verified session.")
    base_scores = scores[CLASSIC]
    st.markdown(f"**{symbol} · {len(base_scores)} outcomes**　 "
                f"{base_scores.outcome_date.min():%d %b %Y} – {base_scores.outcome_date.max():%d %b %Y}")
    st.caption(f"{provider} · {horizon} session horizon. Accuracy includes abstentions. "
               "Call accuracy counts only Higher and Lower decisions. Lower probability errors are better.")
    report = results[CLASSIC]
    metrics = {name: item.astra for name, item in results.items()}
    metrics.update(Repeat=report.repeat, Drift=report.drift)
    st.dataframe(pd.DataFrame([{
        "Strategy": name, "Accuracy": percent(metric.accuracy),
        "Calls": str(results[name].calls) if name in results else "—",
        "Call accuracy": percent(results[name].conditional_accuracy) if name in results else "—",
        "Brier": round(metric.brier, 4), "Log loss": round(metric.log_loss, 4),
        "Simulated trades": metric.trades, "Net hit rate": percent(metric.net_hit_rate),
        "Mean net move": percent(metric.mean_net_return),
    } for name, metric in metrics.items()]), hide_index=True, width="stretch")
    st.caption(report.cost_basis)
    for name, frame in scores.items():
        movement_review(frame, name)
    if horizon > 1:
        st.caption("These forecasts overlap. See Track record under Forecasts for tests adjusted for overlap.")
    if any(item.calls < 30 for item in results.values()):
        st.info("At least one strategy made fewer than 30 calls. A handful of calls can give misleading results.")
    if not extended:
        return
    rows = pd.concat([records(frame, name) for name, frame in scores.items()], ignore_index=True)
    st.markdown("**By outcome month**")
    st.dataframe(breakdown(rows, ["month", "strategy"]), hide_index=True, width="stretch")
    if compare:
        st.markdown("**Auto select by market condition and chosen model**")
        st.caption("Each row includes only the days that model was selected in that market condition.")
        st.dataframe(breakdown(rows[rows.strategy == AUTO], ["state", "selected_model"]),
                     hide_index=True, width="stretch")
    export = rows.assign(market=symbol, provider=provider, horizon=horizon, record_type="walk-forward")
    st.download_button("Download performance report", export.to_csv(index=False),
                       f"Astra-{symbol}-{horizon}-report.csv", "text/csv", on_click="ignore")
