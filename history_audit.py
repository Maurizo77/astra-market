"""Daily price diagnostics and an opt-in, laptop-only history of issued forecasts."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from market_data import SYMBOLS


HISTORY_DB = Path(__file__).resolve().parent / "local" / "history.sqlite3"

# Nullable additions to the original ledger. Older issues keep their actual
# recorded fields, even when they are revisited after a model upgrade.
_DETAILS = {
    "selected_model": "TEXT", "confidence": "REAL", "confidence_n": "INTEGER",
    "excluded_models": "TEXT", "expected_move": "REAL", "expected_return": "REAL",
    "return_p10": "REAL", "return_p90": "REAL", "probability_gap": "REAL",
    "move_n": "INTEGER", "uncertainty": "TEXT", "trend_state": "TEXT", "regime": "TEXT",
}


@dataclass(frozen=True)
class Quality:
    summary: str
    missing: int
    stale: int
    flat: int
    flat_run: int


@dataclass(frozen=True)
class LedgerReview:
    summary: str
    forecasts: pd.DataFrame
    changes: pd.DataFrame


def _utc(value):
    stamp = pd.Timestamp.now(tz="UTC") if value is None else pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("A valid observation time is required.")
    return stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC")


def audit_history(bars: pd.DataFrame, crypto: bool, *, today=None) -> Quality:
    """Check completed session labels. A reference date is not a publication time."""
    dates = bars.index
    if not isinstance(dates, pd.DatetimeIndex) or dates.empty or dates.hasnans:
        raise ValueError("Each price needs a valid daily date.")
    if dates.tz is not None or not dates.equals(dates.normalize()):
        raise ValueError("Expected timezone-naive UTC midnight session labels.")
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Expected unique dates in increasing order.")
    day = _utc(today).tz_localize(None).normalize()
    if dates[-1] >= day:
        raise ValueError("Exclude today's incomplete session and future prices.")
    if not crypto and (dates.dayofweek >= 5).any():
        raise ValueError("Only published weekdays are used for forex and metals.")
    prices = bars["close"].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Every observed price must be positive and finite.")
    freq = "D" if crypto else "B"
    expected = len(pd.date_range(dates[0], dates[-1], freq=freq))
    missing = expected - len(dates)
    stale = len(pd.date_range(dates[-1], day, freq=freq, inclusive="neither"))
    unchanged = prices[1:] == prices[:-1]
    flat = int(unchanged.sum())
    flat_run = int(np.cumprod(unchanged[::-1]).sum())
    basis = "UTC daily candles" if crypto else "Weekday references (gaps can include holidays)"
    summary = (
        f"{basis} through {dates[-1]:%a %d %b %Y} · {len(dates):,} unique dates · "
        f"{missing} gaps ({missing / expected:.1%}) · {stale} sessions behind · "
        f"{flat} unchanged ({flat / max(1, len(unchanged)):.1%}) · "
        f"{flat_run} consecutive flat moves at the end."
    )
    return Quality(summary, missing, stale, flat, flat_run)


def _tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS quotes (
        symbol TEXT, provider TEXT, session TEXT, observed_utc TEXT, price REAL,
        PRIMARY KEY (symbol, provider, session, observed_utc))""")
    db.execute("""CREATE TABLE IF NOT EXISTS forecasts (
        symbol TEXT, channel TEXT, horizon INTEGER, origin TEXT, issued_utc TEXT,
        provider TEXT, reference REAL, probability REAL, flat_probability REAL,
        down_probability REAL, call TEXT, reason TEXT, context_used TEXT,
        outcome_date TEXT, outcome_close REAL,
        resolved_utc TEXT, PRIMARY KEY (symbol, channel, horizon, origin))""")
    columns = {row[1] for row in db.execute("PRAGMA table_info(forecasts)")}
    for name, data_type in _DETAILS.items():
        if name not in columns:
            db.execute(f"ALTER TABLE forecasts ADD COLUMN {name} {data_type}")


def _forecast_details(row):
    """Store native SQLite scalars. NumPy integer scalars can otherwise become blobs."""
    defaults = {"selected_model": "Astra", "excluded_models": ""}
    details = {}
    for name, kind in _DETAILS.items():
        value = row.get(name, defaults.get(name))
        if pd.isna(value):
            details[name] = None
        elif kind == "TEXT":
            details[name] = str(value)
        else:
            value = float(value)
            if not np.isfinite(value) or (kind == "INTEGER" and (not value.is_integer() or value < 0)):
                raise ValueError(f"Invalid forecast field {name}.")
            details[name] = int(value) if kind == "INTEGER" else value
    low, high = details["return_p10"], details["return_p90"]
    if low is not None and high is not None and low > high:
        raise ValueError("The forecast range is reversed.")
    if details["expected_move"] is not None and details["expected_move"] < 0:
        raise ValueError("Expected absolute movement cannot be negative.")
    return details


def _quotes(db, symbol, provider, now, prices):
    """Append only new or changed quotes. Separate provider switches from revisions."""
    latest, previous, changes = {}, {}, []

    def observe(source, session, seen, price):
        same = latest.get((source, session))
        old_source, old_price = (source, same) if same is not None else previous.get(session, (None, None))
        if old_price is not None and price != old_price:
            kind = "Revision" if source == old_source else "Different provider"
            changes.append((seen, session, kind, old_source, old_price, source, price,
                            100 * (price / old_price - 1)))
        latest[source, session] = price
        previous[session] = (source, price)

    for record in db.execute("""SELECT provider, session, observed_utc, price
                                FROM quotes WHERE symbol=? ORDER BY rowid""", (symbol,)):
        observe(*record)
    additions = []
    for session, price in prices.items():
        if latest.get((provider, session)) != price:
            additions.append((symbol, provider, session, now, price))
            observe(provider, session, now, price)
    db.executemany("INSERT INTO quotes VALUES (?,?,?,?,?)", additions)
    return pd.DataFrame(changes[::-1], columns=[
        "observed_utc", "session", "kind", "previous_provider", "previous_price",
        "provider", "price", "change_pct",
    ])


def _settle(db, symbol, provider, now, prices):
    """Freeze the first subsequently observed outcome from the original provider."""
    sessions = pd.Index(prices)
    pending = db.execute("""SELECT rowid, origin, issued_utc, horizon FROM forecasts
        WHERE symbol=? AND provider=? AND outcome_date IS NULL""", (symbol, provider)).fetchall()
    for rowid, origin, issued, horizon in pending:
        if origin not in sessions or issued >= now:
            continue
        target = sessions.get_loc(origin) + horizon
        if target >= len(sessions) or sessions[target] < issued[:10]:
            continue
        session = sessions[target]
        db.execute("""UPDATE forecasts SET outcome_date=?, outcome_close=?, resolved_utc=?
                      WHERE rowid=?""", (session, prices[session], now, rowid))


def _score_outcomes(frame):
    """Score the frozen reference and first outcome, even for an abstention."""
    # SQLite returns object columns of None for entirely absent fields.
    for name in ("reference", "outcome_close", *_DETAILS):
        kind = _DETAILS.get(name, "REAL")
        if kind != "TEXT":
            frame[name] = pd.to_numeric(frame[name]).astype("Int64" if kind == "INTEGER" else float)
    delta = frame.outcome_close - frame.reference
    labels = np.select([delta > 0, delta < 0], ["Higher", "Lower"], default="Flat")
    frame["actual"] = pd.Series(labels, index=frame.index).where(delta.notna())
    realized = delta / frame.reference
    frame["realized_return"] = realized
    frame["absolute_move_error"] = (realized.abs() - frame.expected_move).abs()
    lower, upper = frame.return_p10, frame.return_p90
    # Inclusive boundaries tolerate roundoff from equivalent return formulas.
    inside = realized.between(lower - 1e-12, upper + 1e-12)
    frame["in_range"] = inside.astype("boolean").where(
        realized.notna() & lower.notna() & upper.notna())


def _issued(db, symbol, horizon):
    frame = pd.read_sql_query("""SELECT * FROM forecasts WHERE symbol=? AND horizon=?
        ORDER BY issued_utc DESC""", db, params=(symbol, horizon))
    _score_outcomes(frame)
    frame["forward_return"] = frame.realized_return  # Keep the original export column.
    frame["correct"] = (frame.call == frame.actual).astype("boolean").where(
        frame.actual.notna() & frame.call.isin(["Higher", "Lower"]))
    return frame


def record_forecast(symbol, provider, bars, horizon, result, *, path=HISTORY_DB,
                    now=None, channel="dashboard") -> LedgerReview:
    """Explicit local operation. Never call for uploads, demos or public sessions.

    Keep the first forecast per origin, horizon and channel. Save no historical
    model reconstructions. Only later checks can resolve a forecast. Prices are
    first observed locally, not guaranteed to be the provider's first publication.
    """
    from markets import REFERENCES
    crypto = symbol in SYMBOLS
    if not crypto and symbol not in REFERENCES:
        raise ValueError("Only supported online markets can enter the laptop ledger.")
    if (channel not in ("dashboard", "paper", "auto", "paper_auto") or isinstance(horizon, bool)
            or horizon not in (1, 3, 7) or not provider):
        raise ValueError("Check forecast channel, horizon and provider.")
    stamp = _utc(now)
    quality = audit_history(bars, crypto, today=stamp)
    if crypto and quality.missing:
        raise ValueError("Cannot resolve crypto outcomes with missing UTC dates.")
    p = np.array([result.probability, result.flat_probability, result.down_probability], dtype=float)
    if not (0 <= p).all() or not np.isclose(p.sum(), 1, rtol=0, atol=1e-8):
        raise ValueError("Invalid three-class probabilities.")
    if result.call not in ("Higher", "Lower", "Abstain"):
        raise ValueError("Unexpected forecast call.")
    context = ", ".join(getattr(result, "context_used", ()))
    reason = str(getattr(result, "reason", ""))
    details = _forecast_details(getattr(result, "latest", {}))
    prices = dict(zip(bars.index.strftime("%Y-%m-%d"), bars.close.astype(float), strict=True))
    origin = next(reversed(prices))
    seen = stamp.isoformat(timespec="microseconds")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _tables(db)
        changes = _quotes(db, symbol, provider, seen, prices)
        _settle(db, symbol, provider, seen, prices)
        if not quality.stale:
            fields = dict(symbol=symbol, channel=channel, horizon=int(horizon), origin=origin,
                          issued_utc=seen, provider=provider, reference=prices[origin],
                          probability=float(p[0]), flat_probability=float(p[1]),
                          down_probability=float(p[2]), call=str(result.call), reason=reason,
                          context_used=context, **details)
            # Only fixed column names from the schema are interpolated.
            db.execute(f"INSERT OR IGNORE INTO forecasts ({','.join(fields)}) "
                       f"VALUES ({','.join(':'+name for name in fields)})", fields)
        forecasts = _issued(db, symbol, int(horizon))
    current = forecasts[(forecasts.channel == channel) & (forecasts.origin == origin)]
    note = ""
    if quality.stale:
        note = " Delayed prices. No forecast was added."
    elif not current.empty:
        first = current.iloc[0]
        old = [first.probability, first.flat_probability, first.down_probability]
        different_details = any(
            (None if pd.isna(first[name]) else first[name]) != value
            for name, value in details.items())
        if (different_details or first.provider != provider or first.reference != prices[origin]
                or first.context_used != context or first.reason != reason
                or first.call != result.call or not np.allclose(old, p, rtol=0, atol=1e-9)):
            note = " This rerun differs. The first forecast is preserved."
    revisions = int((changes.kind == "Revision").sum())
    summary = (f"{symbol} · Since local tracking began, {revisions} prices revised and "
               f"{len(changes) - revisions} differing across providers. "
               f"Of {len(forecasts)} saved for this horizon, {forecasts.actual.notna().sum()} resolved."
               " Dashboard and paper entries can share a date."
               + note)
    return LedgerReview(summary, forecasts, changes)
