"""Public daily USD candles and strict, in-memory CSV ingestion."""

import csv
from io import StringIO

import numpy as np
import pandas as pd
import requests


MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_CSV_ROWS = 5_000
_FIELDS = ("open", "high", "low", "close", "volume")
_KRAKEN_PAIRS = {
    "BTC-USD": "XBTUSD",
    "ETH-USD": "ETHUSD",
    "SOL-USD": "SOLUSD",
    "XRP-USD": "XRPUSD",
    "ADA-USD": "ADAUSD",
    "LTC-USD": "LTCUSD",
}
SYMBOLS = tuple(_KRAKEN_PAIRS)


class MarketDataError(RuntimeError):
    """No public provider could supply a complete daily series."""


def _today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()


def _validate(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("No daily prices were found.")
    if frame.index.hasnans or frame.index.has_duplicates:
        raise ValueError("Each row needs a valid, unique date.")
    bars = frame.loc[:, [key for key in _FIELDS if key in frame]].copy()
    for field, values in bars.items():
        numbers = pd.to_numeric(values, errors="coerce").astype(float)
        positive = numbers >= 0 if field == "volume" else numbers > 0
        if not (np.isfinite(numbers) & positive).all():
            rule = "nonnegative" if field == "volume" else "positive"
            raise ValueError(f"Every {field} must be a finite, {rule} number.")
        bars[field] = numbers
    prices = bars.drop(columns="volume", errors="ignore")
    if "high" in bars and (bars.high < prices.max(axis=1)).any():
        raise ValueError("A high price is below another price on the same date.")
    if "low" in bars and (bars.low > prices.min(axis=1)).any():
        raise ValueError("A low price is above another price on the same date.")
    return bars.sort_index().rename_axis("date")


def parse_csv(data: bytes) -> pd.DataFrame:
    """Read one completed session per date. Holidays and other gaps are preserved."""
    if not data or len(data) > MAX_CSV_BYTES:
        raise ValueError("Choose a nonempty CSV up to 2 MiB.")
    try:
        reader = csv.reader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        names = [name.strip().lower() for name in next(reader, [])]
        if len(names) > 64 or len(set(names)) != len(names):
            raise ValueError("Use up to 64 columns with unique headings.")
        if not {"date", "close"}.issubset(names):
            raise ValueError("Include date and close columns in a comma-separated CSV.")
        keep = {key: names.index(key) for key in ("date", *_FIELDS) if key in names}
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(names):
                raise ValueError(f"Check the number of fields on CSV line {reader.line_num}.")
            if len(rows) >= MAX_CSV_ROWS:
                raise ValueError(f"Upload at most {MAX_CSV_ROWS:,} daily rows.")
            rows.append({key: row[i].strip() for key, i in keep.items()})
    except (UnicodeDecodeError, csv.Error):
        raise ValueError("Use a valid UTF-8, comma-separated CSV.") from None
    if not rows:
        raise ValueError("The CSV needs data below its headings.")
    frame = pd.DataFrame(rows)
    dates = frame.pop("date")
    if not dates.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all():
        raise ValueError("Use YYYY-MM-DD dates such as 2025-01-31.")
    frame.index = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    if (frame.index > _today()).any():
        raise ValueError("Remove future dates and include only completed sessions.")
    return _validate(frame)


def _request(url: str, **params):
    response = requests.get(url, params=params, timeout=(6, 12), allow_redirects=False)
    response.raise_for_status()
    return response.json()


def _bitstamp_page(symbol, today, **params):
    pair = symbol.replace("-", "").lower()
    data = _request(
        f"https://www.bitstamp.net/api/v2/ohlc/{pair}/",
        step=86400,
        exclude_current_candle="true",
        **params,
    )["data"]
    if data["pair"] != symbol.replace("-", "/") or not isinstance(data["ohlc"], list):
        raise ValueError("Unexpected Bitstamp market or candle format")
    frame = pd.DataFrame(data["ohlc"])
    seconds = pd.to_numeric(frame.pop("timestamp"), errors="raise")
    frame.index = pd.to_datetime(seconds, unit="s")
    # Keep yesterday even when the exchange already removed today's open candle.
    return frame.loc[frame.index < today, list(_FIELDS)]


def _bitstamp(symbol: str, today: pd.Timestamp) -> pd.DataFrame:
    latest = _bitstamp_page(symbol, today, limit=1000)
    if len(latest) < 999:
        return latest
    # Preserve a full 720-session rolling window, OOS calibration and gate
    # history even at the oldest displayed test date. Verify the page join.
    try:
        boundary = latest.index.min()
        end = int((boundary + pd.Timedelta(days=5)).tz_localize("UTC").timestamp())
        old = _bitstamp_page(symbol, today, limit=520, end=end)
        overlap = latest.index.intersection(old.index)
        if (not len(overlap) or not np.allclose(
                latest.loc[overlap].close.astype(float), old.loc[overlap].close.astype(float),
                rtol=1e-9, atol=0)):
            return latest
        earlier = _validate(old.loc[old.index < boundary])
        dates = pd.date_range(end=boundary-pd.Timedelta(days=1), periods=len(earlier))
        if earlier.index.equals(dates) and (earlier.volume > 0).all():
            return pd.concat([earlier, latest]).sort_index().tail(1500)
    except (requests.RequestException, ValueError, TypeError, KeyError, OverflowError):
        pass
    return latest


def _kraken(symbol: str, today: pd.Timestamp) -> pd.DataFrame:
    payload = _request(
        "https://api.kraken.com/0/public/OHLC", pair=_KRAKEN_PAIRS[symbol], interval=1440
    )
    if payload["error"]:
        raise ValueError("Exchange error")
    (pair,) = [key for key in payload["result"] if key != "last"]
    expected = _KRAKEN_PAIRS[symbol]
    if pair not in {expected, f"X{expected[:3]}ZUSD", symbol.replace("-", "")}:
        raise ValueError("Wrong market")
    rows = payload["result"][pair]
    if not isinstance(rows, list):
        raise ValueError("Invalid candles")
    # Kraken guarantees the last row is still forming, even near midnight.
    fields = ["time", "open", "high", "low", "close", "vwap", "volume", "count"]
    frame = pd.DataFrame(rows[:-1], columns=fields)
    frame.index = pd.to_datetime(frame.pop("time"), unit="s")
    return frame.loc[frame.index < today]


def _coinbase(symbol: str, today: pd.Timestamp) -> pd.DataFrame:
    # Stay below 300 candles per request. The API can return older rows and
    # include the end boundary, so retain exactly each half-open interval.
    pages = []
    end = today
    for _ in range(6):
        start = end - pd.Timedelta(days=250)
        rows = _request(
            f"https://api.exchange.coinbase.com/products/{symbol}/candles",
            granularity=86400,
            start=start.isoformat() + "Z",
            end=end.isoformat() + "Z",
        )
        if not isinstance(rows, list) or not rows:
            raise ValueError("Empty response")
        frame = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
        frame.index = pd.to_datetime(frame.pop("time"), unit="s")
        pages.append(frame.loc[(frame.index >= start) & (frame.index < end)])
        end = start
    return pd.concat(pages)


def fetch_daily(symbol: str) -> tuple[pd.DataFrame, str]:
    """Get a single provider's contiguous UTC history ending yesterday."""
    if symbol not in SYMBOLS:
        raise ValueError("Choose a supported USD pair.")
    today = _today()
    errors = []
    providers = (
        ("Bitstamp", _bitstamp),
        ("Kraken", _kraken),
        ("Coinbase Exchange", _coinbase),
    )
    for name, fetch in providers:
        try:
            bars = _validate(fetch(symbol, today))
            expected = pd.date_range(end=today - pd.Timedelta(days=1), periods=len(bars))
            if (
                len(bars) < 250
                or not (bars.index == expected).all()
                or (bars.volume <= 0).any()
            ):
                errors.append(f"{name} supplied incomplete or stale history.")
                continue
            return bars, name
        except requests.RequestException:
            errors.append(f"{name} is unavailable.")
        except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
            errors.append(f"{name} returned invalid data.")
    raise MarketDataError(" ".join(errors) + " Retry later or upload a CSV.")
