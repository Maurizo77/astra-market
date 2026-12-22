"""Resolve outstanding laptop forecasts without opening positions or inventing missing calls."""
from contextlib import closing
import logging
import sqlite3

import pandas as pd

from history_audit import (HISTORY_DB, _DETAILS, _quotes, _score_outcomes, _settle, _tables,
                           _utc, audit_history)
from market_data import SYMBOLS, fetch_daily, MarketDataError
from markets import REFERENCES, load_reference


def pending_symbols(path=HISTORY_DB, today=None):
    if not path.exists():
        return []
    day = _utc(today).tz_localize(None).normalize()
    with closing(sqlite3.connect(path, timeout=5)) as db:
        _tables(db)
        rows = db.execute("""SELECT symbol,origin,horizon FROM forecasts
                             WHERE outcome_date IS NULL GROUP BY symbol,origin,horizon""")
        return sorted({symbol for symbol, origin, h in rows
                       if (symbol in SYMBOLS or symbol in REFERENCES)
                       and pd.Timestamp(origin) + pd.Timedelta(days=h) < day})


def settle_prices(path, symbol, provider, bars, now=None):
    stamp = _utc(now)
    quality = audit_history(bars, symbol in SYMBOLS, today=stamp)
    if symbol in SYMBOLS and quality.missing:
        raise ValueError("Missing crypto close.")
    seen = stamp.isoformat(timespec="microseconds")
    prices = dict(zip(bars.index.strftime("%Y-%m-%d"), bars.close.astype(float), strict=True))
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _tables(db)
        _quotes(db, symbol, provider, seen, prices)
        _settle(db, symbol, provider, seen, prices)


def check_outcomes(stop, path=HISTORY_DB):
    for symbol in pending_symbols(path):
        if stop.is_set():
            break
        try:
            bars, provider = (fetch_daily if symbol in SYMBOLS else load_reference)(symbol)
            settle_prices(path, symbol, provider, bars)
        except (OSError, sqlite3.Error, MarketDataError, ValueError):
            logging.warning("Could not check earlier %s forecasts. Will retry.", symbol)


def serve_audits(stop):
    while not stop.is_set():
        try:
            check_outcomes(stop)
        except Exception:
            logging.exception("Could not check forecast history")
        # Work separately from the five-minute virtual account loop.
        stop.wait(3600)


def issued_report(path=HISTORY_DB):
    if not path.exists():
        return pd.DataFrame()
    with closing(sqlite3.connect(path, timeout=5)) as db:
        _tables(db)
        rows = pd.read_sql_query(f"""SELECT symbol,channel,horizon,origin,issued_utc,provider,reference,
            call,reason,{','.join(_DETAILS)},
            down_probability,flat_probability,probability,outcome_date,outcome_close,resolved_utc
            FROM forecasts ORDER BY issued_utc DESC""", db)
    _score_outcomes(rows)
    if rows.empty:
        return rows
    outcomes = rows.outcome_close.notna()
    rows["predicted"] = rows[["down_probability", "flat_probability", "probability"]].idxmax(axis=1).map(
        {"down_probability":"Lower", "flat_probability":"Flat", "probability":"Higher"})
    rows["correct"] = rows.predicted.eq(rows.actual).astype("boolean").where(outcomes)
    rows["call_correct"] = rows.call.eq(rows.actual).astype("boolean").where(
        outcomes & rows.call.ne("Abstain"))
    return rows
