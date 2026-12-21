"""Replay one-day crypto forecasts against subsequent daily opens and closes."""

from dataclasses import asdict
from datetime import timedelta
from numbers import Integral

import numpy as np
import pandas as pd

from paper_engine import Account, Rules, step


def _utc_dates(index: pd.Index) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans or not index.is_unique:
        raise ValueError("Replay requires one observation per UTC date.")
    dates = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    if not dates.is_monotonic_increasing or not dates.equals(dates.normalize()):
        raise ValueError("Use ascending daily dates at UTC midnight for replay.")
    return dates


def _numbers(series: pd.Series) -> np.ndarray:
    if series.dtype.kind not in "iuf":
        raise ValueError("Replay prices and probabilities must be numbers.")
    values = series.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Every replay day needs prices and a prior-day forecast.")
    return values


def replay(
    bars: pd.DataFrame, probabilities: pd.Series, days: int = 90, rules: Rules = Rules(),
    calls: pd.Series | None = None,
) -> tuple[Account, pd.DataFrame, pd.DataFrame]:
    """Use forecasts indexed by signal day, with simulated fills the following day.

    Start in cash for each new replay. Sample risk at the open and close only.
    Both portfolios are marked at the closing price without a forced final sale.
    """
    if not isinstance(bars, pd.DataFrame) or not isinstance(probabilities, pd.Series):
        raise ValueError("Provide daily bars and a series of one-day forecast probabilities.")
    if not bars.columns.is_unique or not {"open", "close"}.issubset(bars.columns):
        raise ValueError("Replay requires daily open and close prices.")
    if isinstance(days, bool) or not isinstance(days, Integral) or not 0 < days < len(bars):
        raise ValueError("Choose a positive replay length with at least one prior day.")

    dates = _utc_dates(bars.index)
    if not ((dates[1:] - dates[:-1]) == pd.Timedelta(days=1)).all():
        raise ValueError("Replay needs consecutive daily crypto bars without gaps.")
    # The last completed day can supply an execution price, never its own signal.
    signals = probabilities.copy(deep=False)
    signals.index = _utc_dates(signals.index)
    p = _numbers(signals.reindex(dates[-days - 1:-1]))
    abstain = np.zeros(days, dtype=bool)
    if calls is not None:
        decisions = calls.copy()
        decisions.index = _utc_dates(decisions.index)
        decisions = decisions.reindex(dates[-days - 1:-1])
        if not decisions.isin(["Higher", "Lower", "Abstain"]).all():
            raise ValueError("Each replay forecast needs a valid decision.")
        abstain = decisions.eq("Abstain").to_numpy()
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Forecast probabilities must be between 0 and 1.")
    opens = _numbers(bars.open.tail(days))
    closes = _numbers(bars.close.tail(days))
    if (opens <= 0).any() or (closes <= 0).any():
        raise ValueError("All replay prices must be positive.")

    account = Account()
    hold_qty = account.cash / (1 + rules.fee) / (float(opens[0]) * (1 + rules.slippage))
    trades, history = [], []
    for day, opening, closing, probability, skip in zip(
            dates[-days:], opens, closes, p, abstain, strict=True):
        start = day.to_pydatetime()
        end = start + timedelta(hours=23, minutes=59, seconds=59)
        account, at_open, reason = step(account, start, float(opening), float(probability), rules,
                                        abstain=bool(skip))
        account, at_close, _ = step(account, end, float(closing), None, rules)
        fills = [trade for trade in (at_open, at_close) if trade is not None]
        trades.extend(asdict(trade) for trade in fills)
        history.append({
            "time": end.isoformat(),
            "price": closing,
            "equity": account.equity,
            "cash": account.cash,
            "qty": account.qty,
            "probability": probability,
            "benchmark": hold_qty * closing,
            "reason": " / ".join(t.reason for t in fills) if fills else reason,
        })
    columns = ["time", "side", "price", "qty", "fee", "pnl", "reason"]
    return account, pd.DataFrame(history), pd.DataFrame(trades, columns=columns)
