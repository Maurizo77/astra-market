"""Estimate the probability that a future session closes above today's close."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


MIN_BARS = 250
HORIZONS = (1, 3, 7)
_WARMUP = 21
_REFIT_INTERVAL = 30
_MAX_TEST_ROWS = 365


@dataclass(frozen=True)
class Forecast:
    probability: float
    baseline_probability: float
    predictions: pd.DataFrame
    accuracy: float
    baseline_accuracy: float
    brier: float
    baseline_brier: float
    train_count: int
    feature_importance: pd.Series


def _validated_close(bars: pd.DataFrame) -> pd.Series:
    if not isinstance(bars, pd.DataFrame) or "close" not in bars or not bars.columns.is_unique:
        raise ValueError("Supply daily data with a single close column.")
    dates = bars.index
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or dates.tz is not None
        or dates.hasnans
        or not dates.is_monotonic_increasing
        or not dates.normalize().is_unique
    ):
        raise ValueError("Use an ascending, timezone-naive date index with one row per day.")
    if len(bars) < MIN_BARS:
        raise ValueError(f"At least {MIN_BARS} completed daily bars are required.")
    close = pd.to_numeric(bars["close"], errors="coerce")
    if close.dtype.kind in "bc":
        raise ValueError("Close prices must be real numbers.")
    prices = close.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("All close prices must be finite and positive.")
    return pd.Series(prices, index=dates)


def _features(close: pd.Series) -> pd.DataFrame:
    log_price = np.log(close)
    change = log_price.diff()
    # All windows include the signal close, never a later observation.
    columns = {
        f"{period}-session return": log_price.diff(period)
        for period in (1, 3, 7, _WARMUP)
    }
    columns["14-session volatility"] = change.rolling(14).std(ddof=0)
    columns["14-session up share"] = (change > 0).rolling(14).mean()
    return pd.DataFrame(columns).iloc[_WARMUP:]


def _estimate(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    frequency = float(train_y.mean())
    if frequency in (0.0, 1.0):
        # With one observed class, use a smoothed frequency instead of fitting.
        smoothed = (train_y.sum() + 1) / (len(train_y) + 2)
        return np.full(len(test_x), smoothed), frequency, np.zeros(train_x.shape[1])

    scaler = StandardScaler().fit(train_x)
    model = LogisticRegression(C=0.05, max_iter=300)
    model.fit(scaler.transform(train_x), train_y)
    scaled = scaler.transform(test_x)
    probabilities = model.predict_proba(scaled)[:, 1]
    # Signed log-odds terms relative to the intercept for the most recent row.
    contributions = model.coef_[0] * scaled[-1]
    return probabilities, frequency, contributions


def run_forecast(bars: pd.DataFrame, horizon: int = 1) -> Forecast:
    """Fit at the last completed close and score expanding-window forecasts.

    Each step counts observed sessions, so a missing calendar date is skipped.
    The test period is the last half of labeled rows, capped at 365 predictions.
    Every 30 test rows we refit on labels already known at that block's first
    close. Multi-session outcomes overlap and are not independent observations.

    Accuracy compares a 50% threshold to always predicting a higher close.
    Brier scores compare probability estimates to each fit's training frequency.
    """
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or horizon not in HORIZONS
    ):
        raise ValueError("Choose a horizon of 1, 3 or 7 sessions.")
    horizon = int(horizon)
    close = _validated_close(bars)
    features = _features(close)
    x = features.to_numpy(dtype=float)
    prices = close.to_numpy()[_WARMUP:]
    y = (prices[horizon:] > prices[:-horizon]).astype(int)
    with np.errstate(over="ignore"):
        returns = prices[horizon:] / prices[:-horizon] - 1
    if not np.isfinite(returns).all():
        raise ValueError("The range of closing prices is too large to score.")

    n = len(y)
    test_count = min(_MAX_TEST_ROWS, n // 2)
    first = n - test_count
    probabilities = np.empty(test_count)
    frequencies = np.empty(test_count)
    for start in range(first, n, _REFIT_INTERVAL):
        stop = min(start + _REFIT_INTERVAL, n)
        # A label at row i uses close[i + horizon]. Exclude unknown outcomes,
        # including those for rows just before the current test block.
        train_end = start - horizon + 1
        block = slice(start - first, stop - first)
        probabilities[block], frequencies[block], _ = _estimate(
            x[:train_end], y[:train_end], x[start:stop]
        )

    actual = y[first:]
    predictions = pd.DataFrame(
        {
            "probability": probabilities,
            "baseline_probability": frequencies,
            "actual": actual,
            "forward_return": returns[first:],
        },
        index=features.index[first:n],
    )
    # Use all resolved labels, keeping the latest unlabeled features for inference.
    latest, frequency, terms = _estimate(x[:n], y, x[-1:])
    return Forecast(
        probability=float(latest[0]),
        baseline_probability=frequency,
        predictions=predictions,
        accuracy=float(np.mean((probabilities >= 0.5) == actual)),
        baseline_accuracy=float(actual.mean()),
        brier=float(np.mean((probabilities - actual) ** 2)),
        baseline_brier=float(np.mean((frequencies - actual) ** 2)),
        train_count=n,
        feature_importance=pd.Series(terms, index=features.columns, name="Log-odds contribution"),
    )
