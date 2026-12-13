"""Fresh public BTC/USD ticker snapshots for paper trading only."""

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite

import requests


@dataclass(frozen=True)
class Quote:
    symbol: str
    price: float
    provider: str
    timestamp: datetime


class QuoteError(RuntimeError):
    """No provider returned a valid, recent spot price."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _ticker(provider: str, url: str) -> Quote:
    response = requests.get(url, timeout=(3, 5), allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected status")
    data = response.json()
    if not isinstance(data, dict) or data.get("market_type", "SPOT") != "SPOT":
        raise ValueError("Invalid spot response")
    for field in ("pair", "market", "product_id", "symbol"):
        if field in data and data[field] not in ("BTC/USD", "BTC-USD", "btcusd", "BTCUSD"):
            raise ValueError("Unexpected market")

    if provider == "Bitstamp":
        raw = data["last"]
        stamp = datetime.fromtimestamp(float(data["timestamp"]), tz=timezone.utc)
    else:
        raw = data["price"]
        stamp = datetime.fromisoformat(data["time"])
        if stamp.tzinfo is None:
            raise ValueError("Missing UTC offset")
        stamp = stamp.astimezone(timezone.utc)
    price = float(raw)
    if isinstance(raw, bool) or not isfinite(price) or price <= 0:
        raise ValueError("Invalid last price")
    if not -15 <= (_now() - stamp).total_seconds() <= 180:
        raise ValueError("Stale or future ticker")
    return Quote("BTC-USD", price, provider, stamp)


def fetch_quote(symbol: str = "BTC-USD") -> Quote:
    """Return a validated public last price and the provider's UTC ticker time."""
    if symbol != "BTC-USD":
        raise ValueError("The paper account supports BTC-USD only.")
    providers = (
        ("Bitstamp", "https://www.bitstamp.net/api/v2/ticker/btcusd/"),
        ("Coinbase Exchange", "https://api.exchange.coinbase.com/products/BTC-USD/ticker"),
    )
    for provider, url in providers:
        try:
            return _ticker(provider, url)
        except (requests.RequestException, KeyError, TypeError, ValueError, OverflowError, OSError):
            continue
    raise QuoteError("A verified, recent BTC-USD spot price is unavailable. No trade was simulated.")
