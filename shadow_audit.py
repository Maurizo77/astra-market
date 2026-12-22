"""Opt-in local comparison of forecasts recorded before their outcomes."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from direction import MODELS
from forecast import HORIZONS
from history_audit import _utc, audit_history
from market_data import SYMBOLS
from markets import REFERENCES


SHADOW_DB = Path(__file__).resolve().parent / "local" / "direction.sqlite3"
_FIELDS = [name + suffix for name in MODELS for suffix in ("", "_lower", "_flat", "_higher")]


def _snapshot(frame, origin):
    if (frame.empty or frame.index[-1] != origin or not frame.index.is_unique
            or not frame.index.is_monotonic_increasing or not set(_FIELDS) <= set(frame)
            or pd.notna(frame.iloc[-1].get("actual")) or pd.notna(frame.iloc[-1].get("outcome"))):
        raise ValueError("Supply an unresolved comparison for the most recent session.")
    values = frame.iloc[-1][_FIELDS].to_numpy(dtype=float)
    matrix = values.reshape(len(MODELS), 4)
    p = matrix[:, 1:]
    if (not np.isin(matrix[:, 0], [-1, 0, 1]).all() or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1.)):
        raise ValueError("Invalid forecast directions or probabilities.")
    return json.dumps(dict(zip(_FIELDS, values.tolist(), strict=True)), allow_nan=False)


def _settle(db, key, provider, prices, stamp, crypto):
    rows = db.execute("""SELECT rowid, origin, issued_utc, reference, status FROM shadow
        WHERE symbol=? AND horizon=? AND provider=? AND outcome IS NULL""",
                      (*key, provider)).fetchall()
    offset = pd.offsets.Day() if crypto else pd.offsets.BusinessDay()
    for rowid, date, issued, reference, status in rows:
        origin, issued = pd.Timestamp(date), pd.Timestamp(issued)
        if stamp <= issued or prices.index[-1] < origin:
            continue
        if origin not in prices.index:
            db.execute("UPDATE shadow SET status='Gap' WHERE rowid=?", (rowid,))
            continue
        pos = prices.index.get_loc(origin)
        target = pos + key[1]
        if prices.iloc[pos] != reference:
            status = "Revised"
        elif status == "Pending":
            last = min(target, len(prices) - 1)
            if prices.index[last] != origin + (last - pos) * offset:
                status = "Gap"
        if target >= len(prices):
            db.execute("UPDATE shadow SET status=? WHERE rowid=?", (status, rowid))
            continue
        session = prices.index[target]
        if status == "Pending":
            # A crypto session labelled D closes at D+1 midnight. A weekday
            # reference has no trustworthy time of publication on D.
            risky = session.date() < issued.date() or (not crypto and session.date() == issued.date())
            status = "Check timing" if risky else "Verified"
        db.execute("""UPDATE shadow SET outcome=?, outcome_close=?, resolved_utc=?, status=?
                      WHERE rowid=? AND outcome IS NULL""",
                   (session.date().isoformat(), float(prices.iloc[target]), stamp.isoformat(), status, rowid))


def _read(db, key):
    columns = ["origin", "provider", "issued_utc", "reference", "outcome",
               "outcome_close", "resolved_utc", "status", "snapshot"]
    rows = [] if db is None else db.execute(
        f"SELECT {', '.join(columns)} FROM shadow WHERE symbol=? AND horizon=? ORDER BY origin DESC",
        key).fetchall()
    frame = pd.DataFrame(rows, columns=columns)
    frame["origin"] = pd.to_datetime(frame.origin)
    frame["outcome"] = pd.to_datetime(frame.outcome)
    for col in ("issued_utc", "resolved_utc"):
        frame[col] = pd.to_datetime(frame[col], utc=True, format="ISO8601")
    forecasts = pd.DataFrame([json.loads(s) for s in frame.pop("snapshot")], columns=_FIELDS)
    frame = pd.concat([frame, forecasts], axis=1).set_index("origin")
    # Keep flagged observations for inspection but never score them by default.
    frame["actual"] = np.sign(frame.outcome_close.astype(float) - frame.reference.astype(float)).where(
        frame.status.eq("Verified"))
    frame["delayed"] = np.nan
    return frame


def check_shadow(symbol, provider, bars, horizon, comparison_frame, *, save=False, now=None,
                 path=SHADOW_DB):
    """Read stored forecasts, or explicitly settle and save the latest origin.

    One first issue per market, horizon and origin, even across provider changes.
    Only same-provider outcomes can resolve it. Read-only checks never simulate
    settlement. Historical comparisons are never imported into this ledger.
    """
    crypto = symbol in SYMBOLS
    if (not crypto and symbol not in REFERENCES) or not provider:
        raise ValueError("Choose a supported online market and provider.")
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
            or horizon not in HORIZONS or type(save) is not bool):
        raise ValueError("Choose 1, 3 or 7 sessions and an explicit save setting.")
    path, key = Path(path), (symbol, int(horizon))
    if not save:
        if not path.is_file():
            return _read(None, key)
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return _read(db, key)

    stamp = _utc(now)
    quality = audit_history(bars, crypto, today=stamp)
    origin = bars.index[-1]
    snapshot = None if quality.stale else _snapshot(comparison_frame, origin)
    if snapshot is None and not path.exists():
        return _read(None, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS shadow (
            symbol TEXT, horizon INTEGER, origin TEXT, provider TEXT, issued_utc TEXT,
            reference REAL, snapshot TEXT, status TEXT DEFAULT 'Pending',
            outcome TEXT, outcome_close REAL, resolved_utc TEXT,
            PRIMARY KEY (symbol, horizon, origin))""")
        db.execute("BEGIN IMMEDIATE")
        _settle(db, key, provider, bars.close, stamp, crypto)
        if snapshot is not None:
            date = origin.date().isoformat()
            db.execute("""INSERT INTO shadow
                (symbol, horizon, origin, provider, issued_utc, reference, snapshot)
                SELECT ?, ?, ?, ?, ?, ?, ? WHERE NOT EXISTS
                (SELECT 1 FROM shadow WHERE symbol=? AND horizon=? AND origin>=?)""",
                       (*key, date, provider, stamp.isoformat(), float(bars.close.iloc[-1]),
                        snapshot, *key, date))
        return _read(db, key)
