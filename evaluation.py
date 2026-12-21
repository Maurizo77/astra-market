"""Diagnostics on resolved walk-forward predictions. No forecasts or orders are made here."""

from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from paper_engine import Rules


@dataclass(frozen=True)
class Scores:
    accuracy: float
    brier: float
    log_loss: float
    slope: float | None
    ece: float
    trades: int
    net_hit_rate: float | None
    mean_net_return: float | None
    sharpe: float | None


@dataclass(frozen=True)
class Evaluation:
    astra: Scores
    repeat: Scores
    drift: Scores
    calls: int
    coverage: float
    conditional_accuracy: float | None
    conditional_brier: float | None
    conditional_log_loss: float | None
    strong_count: int
    strong_mean: float | None
    strong_hit_rate: float | None
    p_repeat: float | None
    p_drift: float | None
    uncertainty_note: str
    cost_basis: str

    @property
    def trades(self):
        return self.astra.trades

    @property
    def net_hit_rate(self):
        return self.astra.net_hit_rate

    @property
    def mean_net_return(self):
        return self.astra.mean_net_return

    @property
    def sharpe(self):
        return self.astra.sharpe


def _calibration(up, rose):
    """Up-vs-rest calibration, with an intercept and an unpenalized logit slope."""
    bins = np.minimum((10 * up).astype(int), 9)
    ece = float(np.abs(np.bincount(bins, weights=up - rose)).sum() / len(up))
    pos, neg = up[rose], up[~rose]
    # The slope is unidentified for one class or complete/quasi separation.
    if not len(pos) or not len(neg) or min(pos) >= max(neg) or min(neg) >= max(pos):
        return None, ece
    p = np.clip(up, 1e-9, 1 - 1e-9)
    x = np.log(p / (1 - p))
    scale = x.std()
    if scale < 1e-10:
        return None, ece
    fit = LogisticRegression(C=np.inf, tol=1e-9).fit(((x - x.mean()) / scale)[:, None], rose)
    return float(fit.coef_[0, 0] / scale), ece


def _hac_p(loss_difference, lag, minimum):
    """Two-sided test of equal expected log loss using a Bartlett HAC variance."""
    n = len(loss_difference)
    if n < minimum:
        return None
    mean = loss_difference.mean()
    residual = loss_difference - mean
    variance_sum = residual @ residual
    for k in range(1, lag + 1):
        variance_sum += 2 * (1 - k / (lag + 1)) * (residual[k:] @ residual[:-k])
    if variance_sum < 1e-16:
        return None
    # Divide the long-run sum by n^2 to obtain variance of the sample mean.
    return erfc(abs(mean) * n / sqrt(2 * variance_sum))


def _costs(direction, origins, close, opens, horizon, annual):
    """Unit notional per trade. Charge each side's fee on its adverse fill.

    Mark P/L every session, including idle days, at zero cash yield. A quote
    without an open is delayed a full observation before entry. Keep the
    holding period at h, so the last such trade may be unresolved and omitted.
    Signals while a position is open are ignored irrespective of its outcome.
    """
    rules = Rules()
    slip, fee = rules.slippage, rules.fee
    daily = np.zeros(len(close))
    returns = []
    last_exit = -1
    delay = int(opens is None)
    for i, side in zip(origins, direction, strict=True):
        end = i + horizon + delay
        if not side or i < last_exit or end >= len(close):
            continue
        start = i + 1
        entry = close[start] if opens is None else opens[start]
        marks = close[start:end + 1]
        pnl = side * np.diff(marks, prepend=entry) / entry
        pnl[0] -= slip + fee * (1 + side * slip)
        pnl[-1] -= marks[-1] / entry * (slip + fee * (1 - side * slip))
        daily[start:end + 1] = pnl
        returns.append(pnl.sum())
        last_exit = end
    if not returns:
        return 0, None, None, None
    daily = daily[origins[0] + 1:origins[-1] + horizon + delay + 1]
    sharpe = None
    if len(returns) > 1 and daily.std(ddof=1) > 1e-12:
        sharpe = float(sqrt(annual) * daily.mean() / daily.std(ddof=1))
    return len(returns), float((np.array(returns) > 0).mean()), float(np.mean(returns)), sharpe


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def evaluate(predictions: pd.DataFrame, bars: pd.DataFrame, horizon: int, crypto: bool) -> Evaluation:
    """Score lower/flat/higher probabilities and separate explicit calls from abstentions.

    All probability scores use every resolved origin unless marked conditional.
    Repeat direction is the previous raw move. Its probabilistic forecasts
    use the model's past-only, smoothed class frequencies given that move.
    Drift and Astra unconditional accuracy use the most probable class.
    """
    if (not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool)
            or horizon < 1 or predictions.empty):
        raise ValueError("Use a positive integer horizon and resolved forecasts.")
    if any(index.hasnans or not index.is_unique or not index.is_monotonic_increasing
           for index in (bars.index, predictions.index)):
        raise ValueError("Forecasts and prices need unique, ascending dates.")
    origins = bars.index.get_indexer(predictions.index)
    if (origins[0] < 1 or np.any(np.diff(origins) != 1) or origins[-1] + horizon >= len(bars)
            or not bars.index[origins + horizon].equals(pd.DatetimeIndex(predictions.outcome_date))):
        raise ValueError("Forecast dates must be consecutive sessions with aligned outcome dates.")
    close = bars.close.to_numpy(dtype=float)
    opens = bars.open.to_numpy(dtype=float) if "open" in bars else None
    for prices in (close, opens):
        if prices is not None and (not np.isfinite(prices).all() or (prices <= 0).any()):
            raise ValueError("Supply finite, positive prices.")
    actual = np.sign(close[origins + horizon] - close[origins]).astype(int)
    if not np.array_equal(actual, predictions.actual.to_numpy()):
        raise ValueError("Outcomes must distinguish lower, flat and higher prices.")
    calls = predictions.call.map({"Higher": 1, "Lower": -1, "Abstain": 0})
    if calls.isna().any():
        raise ValueError("Unknown directional call.")
    calls = calls.to_numpy(dtype=int)
    use = calls != 0
    strong = predictions.probability.to_numpy() >= .55
    rose = actual == 1
    annual = 365 if crypto else 252
    n = len(actual)
    scores, losses = [], []
    for name in ("", "repeat_", "drift_"):
        columns = [name + "down", name + "flat", name + "probability"] if name else [
            "down_probability", "flat_probability", "probability"]
        p = predictions[columns].to_numpy(dtype=float)
        if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-8)):
            raise ValueError("Each three-class probability vector must sum to one.")
        direction = (np.sign(close[origins] - close[origins - 1]) if name == "repeat_"
                     else p.argmax(axis=1) - 1)
        brier = np.square(p - np.eye(3)[actual + 1]).sum(axis=1)
        loss = -np.log(p[np.arange(n), actual + 1].clip(min=1e-9))
        losses.append(loss)
        result = _costs(direction if name else calls, origins, close, opens, horizon, annual)
        scores.append(Scores(float((direction == actual).mean()), float(brier.mean()),
                             float(loss.mean()), *_calibration(p[:, 2], rose), *result))
        if not name:
            conditional = (_mean(calls[use] == actual[use]), _mean(brier[use]), _mean(loss[use]))
    # Cover at least the entire shared-target span, even at multi-session horizons.
    lag = max(2 * horizon - 1, int(4 * (n / 100) ** (2 / 9)))
    minimum = max(30, 10 * horizon)
    uncertainty = (
        f"Two-sided tests compare paired log losses with Newey-West HAC errors ({lag} lags) "
        f"to allow for overlap and serial dependence. Hidden for fewer than {minimum} rows or "
        "negligible variance. Exploratory p-values are unadjusted for multiple tests."
    )
    timing = ("Next open to target close." if opens is not None else
              f"Delayed price proxy from the next observation to {horizon} sessions later.")
    cost_basis = (
        f"{timing} Fixed-notional long/short illustration with one position at a time. "
        "Astra uses explicit calls. Benchmarks act on every non-flat direction when free. "
        f"Each side includes {Rules().fee:.2%} fees and {Rules().slippage:.2%} slippage. "
        f"Sharpe uses {annual} sessions/year including idle days, zero cash yield and no carry."
    )
    return Evaluation(
        *scores, int(use.sum()), float(use.mean()), *conditional,
        int(strong.sum()), _mean(predictions.probability.to_numpy()[strong]), _mean(rose[strong]),
        _hac_p(losses[0] - losses[1], lag, minimum), _hac_p(losses[0] - losses[2], lag, minimum),
        uncertainty, cost_basis,
    )
