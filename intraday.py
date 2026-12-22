"""Read-only market context from native, completed exchange candles."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

from lab_models import trend_features
from market_data import SYMBOLS, _KRAKEN_PAIRS, _validate


INTERVALS = {1: "1 minute", 5: "5 minutes", 15: "15 minutes", 60: "1 hour"}
HISTORY = 60


@dataclass(frozen=True)
class Window:
    source: str
    bars: pd.DataFrame | None
    issue: str = ""


def _request(url, **params):
    response = requests.get(url, params=params, timeout=(3, 5), allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected exchange response")
    return response.json()


def _bitstamp(symbol, minutes):
    pair = symbol.replace("-", "").lower()
    payload = _request(f"https://www.bitstamp.net/api/v2/ohlc/{pair}/",
                       step=minutes*60, limit=HISTORY+3, exclude_current_candle="true")["data"]
    if payload["pair"] != symbol.replace("-", "/") or not isinstance(payload["ohlc"], list):
        raise ValueError("Unexpected market or price format")
    return pd.DataFrame(payload["ohlc"]).rename(columns={"timestamp": "time"})


def _coinbase(symbol, minutes):
    rows = _request(f"https://api.exchange.coinbase.com/products/{symbol}/candles",
                    granularity=minutes*60)
    if not isinstance(rows, list):
        raise ValueError("Unexpected candle format")
    return pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])


def _kraken(symbol, minutes):
    expected = _KRAKEN_PAIRS[symbol]
    page = _request("https://api.kraken.com/0/public/OHLC", pair=expected, interval=minutes)
    if page["error"]:
        raise ValueError("Exchange unavailable")
    (pair,) = [name for name in page["result"] if name != "last"]
    if pair not in {expected, f"X{expected[:3]}ZUSD", symbol.replace("-", "")}:
        raise ValueError("Unexpected Kraken market")
    rows = page["result"][pair]
    if not isinstance(rows, list):
        raise ValueError("Unexpected candle format")
    # Kraken always includes a final uncommitted candle.
    return pd.DataFrame(rows[:-1], columns=[
        "time", "open", "high", "low", "close", "vwap", "volume", "count"
    ])


def _completed(frame, minutes, as_of):
    """Validate the exact last hour/minute boundaries. Never fill gaps or stitch venues."""
    span = pd.Timedelta(minutes=minutes)
    end = as_of.floor(span)
    seconds = pd.to_numeric(frame["time"], errors="raise")
    if (seconds.isna().any() or not np.isfinite(seconds).all()
            or (seconds % (minutes * 60) != 0).any()):
        raise ValueError("Unaligned exchange timestamps")
    dates = pd.to_datetime(seconds, unit="s", utc=True)
    frame = frame.set_index(pd.DatetimeIndex(dates))
    fields = ["open", "high", "low", "close", "volume"]
    window = frame.loc[(frame.index >= end-HISTORY*span) & (frame.index < end), fields]
    if any(window[col].dtype.kind == "b" for col in fields):
        raise ValueError("Invalid numeric values")
    bars = _validate(window)
    expected = pd.date_range(end=end-span, freq=span, periods=HISTORY)
    if not bars.index.equals(expected) or (bars.volume <= 0).any():
        raise ValueError("Missing, stale or inactive candle")
    # Intraday rows are labeled by the UTC time the interval ended.
    bars.index = bars.index + span
    return bars


def _one_interval(symbol, minutes, as_of):
    limited = False
    for source, reader in (("Bitstamp", _bitstamp), ("Coinbase Exchange", _coinbase),
                           ("Kraken", _kraken)):
        try:
            return Window(source, _completed(reader(symbol, minutes), minutes, as_of))
        except requests.HTTPError as exc:
            limited |= exc.response is not None and exc.response.status_code == 429
        except (requests.RequestException, TypeError, ValueError, KeyError, OverflowError,
                AttributeError, IndexError):
            continue
    reason = "Rate limited" if limited else "Missing or unverified candles"
    return Window("", None, reason)


def fetch_intraday(symbol, as_of):
    """Use one UTC cutoff for the four independent public exchange requests."""
    if symbol not in SYMBOLS:
        raise ValueError("Choose a supported crypto market.")
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("Supply a timestamp with a time zone.")
    cutoff = cutoff.tz_convert("UTC")
    with ThreadPoolExecutor(max_workers=len(INTERVALS)) as pool:
        jobs = {m: pool.submit(_one_interval, symbol, m, cutoff) for m in INTERVALS}
        return {m: job.result() for m, job in jobs.items()}


def indicators(bars):
    """Compare equal bar counts at different scales. No interpolation or new labels."""
    close = bars.close.astype(float)
    frame = trend_features(close)
    frame["close"] = close
    for n in (1, 5, 20):
        frame[f"change_{n}"] = close / close.shift(n) - 1
    return frame.tail(HISTORY)


def alignment(trends):
    """Describe agreement only when all requested windows can be verified."""
    if len(trends) != len(INTERVALS) + 1:
        return "Incomplete", "At least one interval is unavailable. No combined trend is shown."
    rising, falling = trends.count("Rising"), trends.count("Falling")
    ranging = len(trends) - rising - falling
    if rising == len(trends) or falling == len(trends):
        name = "All rising" if rising else "All falling"
    elif ranging == len(trends):
        name = "All ranging"
    else:
        name = "Mixed"
    return name, f"{rising} rising · {falling} falling · {ranging} in range"
