"""Shared availability rules for online forecasts, replay and the laptop bot."""
from datetime import datetime, timezone
from functools import lru_cache
from threading import Lock

import pandas as pd

from market_data import SYMBOLS
from markets import REFERENCES


def market_kind(symbol):
    if symbol in SYMBOLS:
        return "crypto"
    if symbol in REFERENCES:
        return "metal" if REFERENCES[symbol].metal else "forex"
    return "custom"


_lock = Lock()


@lru_cache(maxsize=4)
def _daily_context(crypto, day):
    from context_data import fetch_context
    return fetch_context(crypto)


def context_for(symbol):
    if market_kind(symbol) == "custom":
        return pd.DataFrame(), ()
    # One consistent macro snapshot per UTC day per process. Public series only.
    with _lock:
        return _daily_context(symbol in SYMBOLS, datetime.now(timezone.utc).date())
