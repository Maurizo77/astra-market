"""Compare research forecasts on identical, resolved market sessions."""

import numpy as np
import pandas as pd

from evaluation import _costs, _hac_p


_CONTROLS = ("Astra", "Repeat", "Drift")
_PROBS = ["down_probability", "flat_probability", "probability"]
_CALLS = {"Higher": 1, "Lower": -1, "Abstain": 0}
_FIELDS = {"actual", "outcome_date", "forecast_class", "call", *_PROBS}


def summarize(bars: pd.DataFrame, horizon: int, crypto: bool,
              scored: dict[str, pd.DataFrame]) -> list[dict]:
    """Return JSON-ready rows in input order. Rates are fractions.

    All forecasts contribute to probability scores and paired loss tests.
    Each model's calls determine its simulated fills and the exact dates
    used to measure Repeat alongside its conditional accuracy.
    """
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
            or not 0 < horizon < len(bars) or not set(_CONTROLS).issubset(scored)):
        raise ValueError("Supply a valid horizon and forecasts for Astra, Repeat and Drift.")
    horizon = int(horizon)
    dates = scored["Astra"].index
    if (not len(dates) or not bars.columns.is_unique or "close" not in bars
            or any(not isinstance(i, pd.DatetimeIndex) or i.hasnans or not i.is_unique
                   or not i.is_monotonic_increasing for i in (dates, bars.index))):
        raise ValueError("Supply closing prices and forecasts on unique, ascending dates.")
    origins = bars.index.get_indexer(dates)
    if origins[0] < 1 or np.any(np.diff(origins) != 1) or origins[-1] + horizon >= len(bars):
        raise ValueError("Use consecutive, resolved sessions with a previous close.")
    outcomes = bars.index[origins + horizon]
    close = bars.close.to_numpy(dtype=float)
    opens = bars.open.to_numpy(dtype=float) if "open" in bars else None
    for prices in (close, opens):
        if prices is not None and (not np.isfinite(prices).all() or (prices <= 0).any()):
            raise ValueError("Prices must be finite and positive.")
    actual = np.sign(close[origins + horizon] - close[origins]).astype(int)
    repeat = np.sign(close[origins] - close[origins - 1]).astype(int)
    target = np.eye(3)[actual + 1]
    n = len(actual)
    rows, losses = [], {}
    for name, frame in scored.items():
        if (not isinstance(name, str) or not frame.columns.is_unique
                or not _FIELDS.issubset(frame.columns) or not frame.index.equals(dates)
                or not pd.DatetimeIndex(frame.outcome_date).equals(outcomes)
                or not np.array_equal(frame.actual.to_numpy(), actual)):
            raise ValueError(f"{name} needs the same forecast dates, outcome dates and outcomes.")
        p = frame[_PROBS].to_numpy(dtype=float)
        if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                or not np.allclose(p.sum(axis=1), 1., atol=1e-8, rtol=0)):
            raise ValueError(f"{name} needs valid three-class probabilities.")
        direction = frame.forecast_class.to_numpy()
        calls = frame.call.map(_CALLS)
        if (not frame.forecast_class.isin([-1, 0, 1]).all() or calls.isna().any()
                or (name == "Repeat" and not np.array_equal(direction, repeat))):
            raise ValueError(f"{name} has an invalid forecast class or call.")
        side = calls.to_numpy(dtype=int)
        use = side != 0
        count = int(use.sum())
        losses[name] = -np.log(p[np.arange(n), actual + 1].clip(min=1e-9))
        trades, hit, net, sharpe = _costs(side, origins, close, opens, horizon, 365 if crypto else 252)
        rows.append({
            "model": name, "n": n, "accuracy": float((direction == actual).mean()),
            "brier": float(np.square(p - target).sum(axis=1).mean()),
            "log_loss": float(losses[name].mean()),
            "coverage": count / n, "calls": count,
            "call_accuracy": float((side[use] == actual[use]).mean()) if count else None,
            "repeat_on_calls": float((repeat[use] == actual[use]).mean()) if count else None,
            "trades": trades, "wins": round(hit * trades) if trades else 0,
            "net_hit_rate": hit, "mean_net_return": net, "sharpe": sharpe,
        })

    # Use the dashboard's Bartlett window and minimum for overlapping labels.
    lag = max(2 * horizon - 1, int(4 * (n / 100) ** (2 / 9)))
    minimum = max(30, 10 * horizon)
    for row in rows:
        for control in _CONTROLS:
            diff = losses[row["model"]] - losses[control]
            row["p_" + control.lower()] = _hac_p(diff, lag, minimum)
        for key, value in row.items():
            if isinstance(value, float) and not np.isfinite(value):
                row[key] = None
    return rows
