"""Optional sentiment inputs for walk-forward experiments.

Display SENTIMENT_SOURCE alongside any presentation of the index. The index
includes market momentum and volatility, so it can duplicate price signals.
Historical values are today's vintage and can change after first release.
"""
from pathlib import Path

import pandas as pd

from context_data import _get
from market_data import _today


SENTIMENT_SOURCE = (
    "[Alternative.me Crypto Fear & Greed Index]"
    "(https://alternative.me/crypto/fear-and-greed-index/) · Bitcoin proxy, delayed two days"
)


def _eligible_series(stamps, scores):
    days = pd.DatetimeIndex(stamps, name="date").tz_localize(None).normalize()
    if not days.is_unique or days.hasnans or not ((scores >= -1) & (scores <= 1)).all():
        raise ValueError("Expected one sentiment score in [-1, 1] per UTC date")
    eligible = days + pd.Timedelta(days=2)
    series = pd.Series(scores, index=eligible, name="sentiment").sort_index()
    return series[series.index < _today()]


def fetch_crypto_sentiment() -> pd.Series:
    """Return eligible UTC dates with scores from -1 (fear) to +1 (greed).

    Apply the two-calendar-day publication lag here once. Join by exact date,
    leaving gaps missing. A failed request or invalid response raises an
    exception so that the caller can skip the optional experiment explicitly.
    """
    payload = _get("https://api.alternative.me/fng/", limit=0).json()
    if (not isinstance(payload, dict) or not isinstance(payload.get("metadata"), dict)
            or payload["metadata"].get("error") or not isinstance(payload.get("data"), list)
            or not payload["data"]):
        raise ValueError("Missing Alternative.me sentiment history")
    rows = payload["data"]
    if not all(isinstance(row, dict) and {"timestamp", "value"} <= row.keys() for row in rows):
        raise ValueError("Invalid Alternative.me sentiment history")
    frame = pd.DataFrame(rows, columns=["timestamp", "value"], dtype=str)
    if (not frame.timestamp.str.fullmatch("[0-9]{10}", na=False).all()
            or not frame.value.str.fullmatch("[0-9]{1,3}", na=False).all()):
        raise ValueError("Expected Unix seconds and integer sentiment values")
    stamps = pd.to_datetime(frame.timestamp.astype("int64"), unit="s", utc=True)
    scores = frame.value.astype(float).to_numpy()
    return _eligible_series(stamps, (scores - 50) / 50)


def load_sentiment_csv(path, symbol: str) -> pd.Series:
    """Read an offline research CSV with symbol,published_at,sentiment.

    Use a single daily score in [-1, 1] per symbol and the first public
    timestamp in ISO 8601 with Z or an explicit UTC offset. Apply the same
    two-day delay as the Bitcoin index. Input must be an absolute local path.
    """
    path = Path(path)
    if not path.is_absolute() or path.suffix.lower() != ".csv" or not path.is_file():
        raise ValueError("Expected an absolute path to a local sentiment CSV")
    rows = pd.read_csv(path, dtype=str, usecols=["symbol", "published_at", "sentiment"])
    chosen = rows.loc[rows.symbol.eq(symbol)]
    if chosen.empty or not chosen.published_at.str.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T.+(?:Z|[+-][0-9]{2}:[0-9]{2})", na=False
    ).all():
        raise ValueError("Missing symbol or publication timestamp with UTC offset")
    stamps = pd.to_datetime(chosen.published_at, format="ISO8601", utc=True)
    return _eligible_series(stamps, chosen.sentiment.astype(float).to_numpy())
