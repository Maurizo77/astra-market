"""Daily blended reference rates from https://frankfurter.dev/."""

import math
import re

import pandas as pd
import requests

from market_data import MarketDataError, _today


def fetch_fx(symbol: str) -> tuple[pd.DataFrame, str]:
    """Return weekday rates in quote units per base unit (one troy ounce for metals)."""
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z]{3}-[A-Z]{3}", symbol):
        raise MarketDataError("Choose a market in BASE-QUOTE format.")
    base, quote = symbol.split("-")
    today = _today()
    start = today - pd.Timedelta(days=2310)
    params = {
        "base": base,
        "quotes": quote,
        "from": start.date().isoformat(),
        "to": (today - pd.Timedelta(days=1)).date().isoformat(),
    }
    try:
        response = requests.get(
            "https://api.frankfurter.dev/v2/rates",
            params=params,
            timeout=(4, 12),
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise MarketDataError(f"Frankfurter could not provide {symbol} history.")
        rows = response.json()
    except (requests.RequestException, ValueError):
        raise MarketDataError(f"Could not download {symbol} rates from Frankfurter.") from None

    try:
        if not isinstance(rows, list) or not rows:
            raise ValueError
        dates, rates = [], []
        for row in rows:
            if row["base"] != base or row["quote"] != quote:
                raise ValueError
            day, rate = row["date"], row["rate"]
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
                raise ValueError
            if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
                raise ValueError
            dates.append(day)
            rates.append(float(rate))
        index = pd.to_datetime(dates, format="%Y-%m-%d")
    except (KeyError, TypeError, ValueError, OverflowError):
        raise MarketDataError(f"Frankfurter returned invalid rates for {symbol}.") from None

    frame = pd.DataFrame({"close": rates}, index=index.rename("date"))
    frame = frame.loc[(index >= start) & (index < today) & (index.dayofweek < 5)]
    if frame.empty:
        raise MarketDataError(f"No completed weekday rates available for {symbol}.")
    return frame.sort_index().tail(1500), "Frankfurter · daily reference rate"
