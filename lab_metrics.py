"""Compare research forecasts on identical, resolved market sessions."""

import numpy as np
import pandas as pd

from evaluation import _costs, _hac_p


_CONTROLS = ("Astra", "Repeat", "Drift")
_PROBS = ["down_probability", "flat_probability", "probability"]
_CALLS = {"Higher": 1, "Lower": -1, "Abstain": 0}
_FIELDS = {"actual", "outcome_date", "forecast_class", "call", *_PROBS}
_DRAWS = 1_999
NOTIONAL_USD = 1_000.


def _paired_calls(side, repeat, actual, horizon):
    """Accuracy difference on the same calls, keeping abstentions in time.

    Resample consecutive *sessions* together, never independent hits or the
    compressed call sequence. Both members of a pair share the same draw.
    The circular moving blocks give each session equal sampling probability.
    This is exploratory inference for this model, without selection correction.
    """
    use = side != 0
    difference = ((side == actual).astype(int) - (repeat == actual).astype(int)) * use
    count = int(use.sum())
    differing = np.flatnonzero(difference)
    block = max(7, 2*horizon)
    delta = float(difference.sum() / count) if count else None
    result = dict(call_delta=delta, call_differences=len(differing), call_block=block,
                  call_ci_low=None, call_ci_high=None, p_call_repeat=None, call_test_note="")
    if count < 30:
        result["call_test_note"] = "Fewer than 30 calls"
    elif len(differing) < 10:
        result["call_test_note"] = "Fewer than 10 calls with different hit outcomes"
    elif len(np.unique(differing // block)) < 5:
        result["call_test_note"] = "Different hit outcomes in fewer than five time blocks"
    else:
        # Rolling sums avoid materializing every resampled forecast. Truncate
        # the final block to preserve the original number of market sessions.
        n = len(use)
        lengths = np.minimum(block, n - np.arange(0, n, block))
        starts = np.random.default_rng(41).integers(n, size=(_DRAWS, len(lengths)))
        values = np.column_stack((difference, use))
        circular = np.concatenate((values, values[:block-1]))
        prefix = np.vstack((np.zeros(2, dtype=int), circular.cumsum(axis=0)))
        sums, calls = (prefix[starts+lengths] - prefix[starts]).sum(axis=1).T
        valid = calls > 0
        draws = sums[valid] / calls[valid]
        if len(draws) < .95 * _DRAWS or np.ptp(draws) < 1e-12:
            result["call_test_note"] = "Too few usable draws or no variation"
        else:
            lo, hi = np.quantile(draws, [.025, .975])
            # Center on the observed gap for the null of equal accuracy.
            extreme = np.count_nonzero(np.abs(draws - delta) >= abs(delta) - 1e-12)
            result.update(call_ci_low=float(lo), call_ci_high=float(hi),
                          p_call_repeat=(extreme + 1) / (len(draws) + 1))
    return result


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
    missing_exit = origins + horizon + int(opens is None) >= len(close)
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
        # Match evaluation._calibration without fitting an unused calibration slope.
        bins = np.minimum((10*p[:, 2]).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=p[:, 2] - (actual == 1))).sum() / n
        rows.append({
            "model": name, "n": n, "accuracy": float((direction == actual).mean()),
            "brier": float(np.square(p - target).sum(axis=1).mean()),
            "log_loss": float(losses[name].mean()), "ece": float(ece),
            "coverage": count / n, "calls": count,
            "call_accuracy": float((side[use] == actual[use]).mean()) if count else None,
            "repeat_on_calls": float((repeat[use] == actual[use]).mean()) if count else None,
            **_paired_calls(side, repeat, actual, horizon),
            "trades": trades, "wins": round(hit * trades) if trades else 0,
            "excluded_calls": count - trades, "unresolved_calls": int((missing_exit & use).sum()),
            "net_pnl_usd": NOTIONAL_USD * trades * net if trades else 0.,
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
