"""Laptop-only virtual account. All transactions here are local SQLite writes."""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sqlite3
from threading import Event

import pandas as pd

from forecast import reliability_text, run_forecast
from automatic import AUTO, CLASSIC, automatic_forecast
from history_audit import audit_history, record_forecast
from pipeline import context_for
from market_data import MarketDataError, fetch_daily
from paper_engine import Account, Rules, step
from spot import QuoteError, fetch_quote


DB = Path(__file__).resolve().parent / "local" / "virtual.sqlite3"
SYMBOL = "BTC-USD"
INTERVAL = 300
RULES = Rules()


def now():
    return datetime.now(timezone.utc)


@contextmanager
def transaction(path, *, write=False):
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db
        db.commit()
    finally:
        db.close()


def initialize(path=DB):
    path.parent.mkdir(exist_ok=True, parents=True)
    with transaction(path, write=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS wallet (
            id INTEGER PRIMARY KEY CHECK(id=1), account TEXT NOT NULL,
            mode TEXT NOT NULL DEFAULT 'auto', due REAL NOT NULL DEFAULT 0,
            checked TEXT DEFAULT '', error TEXT DEFAULT '', signal_day TEXT DEFAULT '',
            probability REAL, feed TEXT DEFAULT '', generation INTEGER DEFAULT 0)""")
        db.execute("INSERT OR IGNORE INTO wallet(id,account) VALUES(1,?)",
                   (json.dumps(asdict(Account())),))
        columns = {row["name"] for row in db.execute("PRAGMA table_info(wallet)")}
        if "signal_call" not in columns:
            db.execute("ALTER TABLE wallet ADD COLUMN signal_call TEXT DEFAULT ''")
            db.execute("ALTER TABLE wallet ADD COLUMN signal_reason TEXT DEFAULT ''")
        if "strategy" not in columns:
            db.execute("ALTER TABLE wallet ADD COLUMN strategy TEXT DEFAULT 'Astra'")
        if "outlook_version" not in columns:
            # A cached direction from a previous release did not pass the new
            # uncertainty checks. Keep the virtual position and pause settings.
            db.execute("ALTER TABLE wallet ADD COLUMN outlook_version INTEGER DEFAULT 1")
            db.execute("""UPDATE wallet SET signal_day='',signal_call='',signal_reason='',
                          probability=NULL,due=0,generation=generation+1""")
        db.execute("""CREATE TABLE IF NOT EXISTS observations (
            time TEXT PRIMARY KEY, price REAL, provider TEXT, probability REAL,
            equity REAL, cash REAL, qty REAL, reason TEXT, trade TEXT)""")


def snapshot(path=DB):
    """Read the latest month of 5-minute observations and the complete fill log."""
    with transaction(path) as db:
        state = dict(db.execute("SELECT * FROM wallet").fetchone())
        history = pd.read_sql_query(
            """SELECT time,price,provider,probability,equity,cash,qty,reason
               FROM observations ORDER BY rowid DESC LIMIT 8640""", db
        ).iloc[::-1].reset_index(drop=True)
        trades = [json.loads(row[0]) for row in db.execute(
            "SELECT trade FROM observations WHERE trade IS NOT NULL ORDER BY rowid")]
    account = Account(**json.loads(state.pop("account")))
    return state, account, history, pd.DataFrame(
        trades, columns=["time", "side", "price", "qty", "fee", "pnl", "reason"])


def request(action, path=DB):
    """Queue a local control change. Only the worker can commit a fill."""
    if action not in {"auto", "pause", "exit", "check"}:
        raise ValueError("Unknown virtual account control.")
    with transaction(path, write=True) as db:
        row = db.execute("SELECT mode,account FROM wallet").fetchone()
        if row["mode"] == "exit" and action != "check":
            raise ValueError("Wait for the pending exit to complete.")
        mode = row["mode"] if action == "check" else action
        if mode == "exit" and not json.loads(row["account"])["qty"]:
            mode = "pause"
        db.execute("UPDATE wallet SET mode=?,due=0,generation=generation+1", (mode,))


def choose_strategy(strategy, path=DB):
    """A strategy switch invalidates the cached signal and any in-flight virtual fill."""
    if strategy not in (AUTO, CLASSIC):
        raise ValueError("Unknown strategy.")
    with transaction(path, write=True) as db:
        mode, current = db.execute("SELECT mode,strategy FROM wallet").fetchone()
        if mode == "exit":
            raise ValueError("Wait for the pending exit to complete.")
        if strategy != current:
            db.execute("""UPDATE wallet SET strategy=?,signal_day='',signal_call='',signal_reason='',
                          probability=NULL,due=0,generation=generation+1""", (strategy,))


def _signal(state, today, path):
    if state["signal_day"] == today.isoformat() and state["signal_call"]:
        return state["probability"], state["feed"], state["signal_call"], state["signal_reason"]
    bars, provider = fetch_daily(SYMBOL)
    if (bars.index[-1].date() != today - timedelta(days=1)
            or audit_history(bars, True, today=today).missing):
        raise MarketDataError("Missing completed UTC close.")
    context, _ = context_for(SYMBOL)
    result = run_forecast(bars, 1, context, "crypto")
    selection = state["strategy"] == AUTO
    if selection:
        try:
            result = automatic_forecast(bars, 1, "crypto", result)
        except Exception as exc:
            logging.exception("Auto selection unavailable")
            raise MarketDataError("Automatic model unavailable.") from exc
    reason = result.reason
    if selection:
        confidence = reliability_text(result.latest.confidence, result.latest.confidence_n)
        reason = f"{result.latest.selected_model} · Reliability {confidence} · {reason}"
    if "expected_move" in getattr(result, "latest", {}):
        row = result.latest
        reason += (f" · {row.trend_state} · {row.regime} volatility · Expected size {row.expected_move:.2%}"
                   f" · {row.uncertainty} uncertainty")
    if not result.context_used:
        reason += " · Price features only"
    try:
        record_forecast(SYMBOL, provider, bars, 1, result, channel="paper_auto" if selection else "paper",
                        path=Path(path).with_name("history.sqlite3"), now=now())
    except (OSError, sqlite3.Error, ValueError):
        reason += " · History could not be saved"
    return result.probability, provider, result.call, reason


def cycle(path=DB):
    """Claim a due check, fetch outside SQLite, then commit the mark and fill atomically."""
    started = now()
    with transaction(path, write=True) as db:
        state = db.execute("SELECT * FROM wallet").fetchone()
        if state["due"] > started.timestamp():
            return
        # Expire a crashed check after 90 seconds. A control change invalidates
        # an in-flight decision before it can write to the virtual account.
        token = state["generation"] + 1
        db.execute("UPDATE wallet SET due=?,generation=?", (started.timestamp() + 90, token))
    problem = ""
    signal_call, signal_reason = "", ""
    probability, feed = None, ""
    if state["mode"] != "exit":
        try:
            probability, feed, signal_call, signal_reason = _signal(state, started.date(), path)
        except (MarketDataError, ValueError):
            problem = "Daily signal unavailable. New entries are disabled. Price exits still run."
    try:
        quote = fetch_quote(SYMBOL)
    except QuoteError as exc:
        quote = None
        problem = str(exc)
    checked = now()
    day = checked.date().isoformat()
    if started.date() != checked.date():
        probability, feed = None, ""
        problem = "UTC day changed during the check. Waiting for a new forecast."
    account = Account(**json.loads(state["account"]))
    if quote and (quote.timestamp.date() != checked.date() or
                  (account.last_time and quote.timestamp <= datetime.fromisoformat(account.last_time))):
        quote = None
        problem = "Waiting for a newer quote from this UTC day. No fill recorded."
    mode = state["mode"]
    with transaction(path, write=True) as db:
        if db.execute("SELECT generation FROM wallet").fetchone()[0] != token:
            return
        if quote:
            account, trade, reason = step(
                account, quote.timestamp, quote.price, probability, RULES,
                allow_entry=mode == "auto", force_exit=mode == "exit",
                abstain=signal_call == "Abstain",
            )
            db.execute("""INSERT INTO observations
                (time,price,provider,probability,equity,cash,qty,reason,trade)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (account.last_time, quote.price, quote.provider, probability,
                 account.equity, account.cash, account.qty, reason,
                 json.dumps(asdict(trade)) if trade else None))
            if mode == "exit":
                mode = "pause"
        if probability is not None:
            db.execute("""UPDATE wallet SET signal_day=?,probability=?,feed=?,
                          signal_call=?,signal_reason=?""",
                       (day, probability, feed, signal_call, signal_reason))
        db.execute("""UPDATE wallet SET account=?,mode=?,due=?,checked=?,error=?""",
                   (json.dumps(asdict(account)), mode, checked.timestamp() + (60 if problem else INTERVAL),
                    checked.isoformat(), problem))


def serve(stop: Event, path=DB):
    """The worker lives with the laptop server even when the browser tab is closed."""
    while not stop.is_set():
        try:
            cycle(path)
        except Exception:
            logging.exception("Virtual account check failed")
            try:
                with transaction(path, write=True) as db:
                    db.execute("""UPDATE wallet SET error='Check failed. See the local server log.',
                               due=? WHERE due>0""", (now().timestamp() + 60,))
            except sqlite3.Error:
                logging.exception("Local account unavailable")
            stop.wait(10)
        stop.wait(3)
