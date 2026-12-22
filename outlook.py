"""Past-only return scenarios and one uncertainty filter for both daily strategies."""
import numpy as np
import pandas as pd


MIN_RELIABILITY = 10
MOVE_WINDOW = 365
MIN_GROUP = 36
PRIOR_WEIGHT = 12


def trend_features(close):
    """Trailing, volatility-scaled distance between exponential averages."""
    fast = close.ewm(span=8, adjust=False).mean()
    slow = close.ewm(span=21, adjust=False).mean()
    vol = np.log(close).diff().rolling(14).std(ddof=0).clip(lower=1e-8)
    gap = np.log(fast / slow) / vol
    return pd.DataFrame({
        "ema8": fast, "ema21": slow, "ema_gap": gap.clip(-6, 6),
        "ema_distance": (np.log(close / fast) / vol).clip(-6, 6),
        "trend_state": np.select([gap > 1, gap < -1], ["Rising", "Falling"], default="Range"),
    })


def _conditional(mask, matching):
    """Give the broader same-sign history the weight of 12 matching moves."""
    local = mask & matching
    total = mask.sum(axis=1)
    weights = local + mask * (PRIOR_WEIGHT / total.clip(min=1))[:, None]
    weights /= (local.sum(axis=1) + PRIOR_WEIGHT)[:, None]
    return weights, total


def _distribution(moves, valid, matching, probabilities):
    down, flat, up = probabilities.T
    neg, n_neg = _conditional(valid & (moves < 0), matching)
    pos, n_pos = _conditional(valid & (moves > 0), matching)
    losses = (neg * moves).sum(axis=1)
    gains = (pos * moves).sum(axis=1)
    # Use the direction model's mass for each sign, preserving exact ties.
    # No examples of a sign means no defensible size for it. Put its residual
    # mass at zero and block all signals for this one-sided history.
    zero = flat + down * (n_neg == 0) + up * (n_pos == 0)
    weights = np.column_stack([down[:, None] * neg + up[:, None] * pos, zero])
    values = np.column_stack([moves, np.zeros(len(moves))])
    order = np.argsort(values, axis=1)
    cdf = np.take_along_axis(weights, order, axis=1).cumsum(axis=1)

    def quantile(q):
        rows = np.arange(len(moves))
        return values[rows, order[rows, (cdf >= q).argmax(axis=1)]]

    return {
        "mean_gain": gains, "mean_loss": losses,
        "expected_return": up * gains + down * losses,
        "expected_move": up * gains - down * losses,
        "return_p10": quantile(.10), "return_p90": quantile(.90),
        "up_sample": n_pos, "down_sample": n_neg,
    }


def _screen(frame, probabilities, shock):
    """Only suppress a candidate call. Never reverse or invent one."""
    ranked = np.sort(probabilities, axis=1)
    gap = ranked[:, 2] - ranked[:, 1]
    chosen = probabilities.argmax(1) - 1
    conflict = (chosen != 0) & (chosen * frame.expected_return.to_numpy() <= 0)
    disagreement = (frame.agreement.to_numpy() <= .5 if "agreement" in frame
                    else np.zeros(len(frame), dtype=bool))
    score = frame.confidence.to_numpy(dtype=float)
    reason = np.select([
        shock, (gap < .10 - 1e-12) | (ranked[:, 2] < .55), disagreement,
        (frame.move_n < MIN_GROUP) | (frame.up_sample < 6) | (frame.down_sample < 6),
        frame.confidence_n < MIN_RELIABILITY, ~np.isfinite(score) | (score < .55), conflict,
    ], [
        "Short-term volatility has surged",
        "Direction unclear · need 55% and a 10-point lead",
        "No majority among active models",
        "Too few past moves to estimate both sides",
        "Fewer than 10 comparable forecasts",
        "Historical reliability below 55%",
        "Likely direction conflicts with the average price move",
    ], default="")
    high = reason != ""
    frame["probability_gap"] = gap
    frame["uncertainty"] = np.select(
        [high, (gap >= .25) & (score >= .60) & (frame.confidence_n >= 20)],
        ["High", "Lower"], default="Moderate")
    frame["uncertainty_reason"] = reason
    # Keep an earlier, more specific block such as stale data or a flat run.
    replace = high & (frame.call.ne("Abstain") | frame.reason.isin(
        ["Neither direction reached 55%", "Direction below 55%"]))
    frame.loc[replace, "reason"] = reason[replace]
    frame.loc[high, "call"] = "Abstain"


def add_outlook(close, horizon, frame):
    """Attach ex-ante return estimates to a frame indexed by forecast origins.

    For origin t, use moves starting on i <= t-h-1. Thus a move ending
    on t itself never enters the distribution. Calendar gaps do not create
    fictitious reference sessions.
    """
    origins = close.index.get_indexer(frame.index)
    if (len(origins) == 0 or (origins < horizon + 1).any() or
            (np.diff(origins) <= 0).any() or horizon not in (1, 3, 7)):
        raise ValueError("Align forecast dates with completed market sessions.")
    frame = frame.copy()
    prices = close.to_numpy(dtype=float)
    trend = trend_features(close).trend_state.to_numpy()
    r = np.log(close).diff()
    vol = r.rolling(14).std(ddof=0) / (r.rolling(60, min_periods=20).std(ddof=0) + 1e-10)
    high = vol.gt(1).to_numpy()
    starts = origins[:, None] - horizon - np.arange(1, MOVE_WINDOW + 1)
    valid = starts >= 21
    starts = starts.clip(min=0)
    moves = np.where(valid, prices[starts + horizon] / prices[starts] - 1, 0.)
    same_vol = valid & (high[starts] == high[origins, None])
    same = same_vol & (trend[starts] == trend[origins, None])
    exact = same.sum(axis=1) >= MIN_GROUP
    broad = same_vol.sum(axis=1) >= MIN_GROUP
    matching = np.where(exact[:, None], same, np.where(broad[:, None], same_vol, valid))
    frame["move_scope"] = np.select([exact, broad], ["Trend and volatility", "Volatility only"],
                                    default="All conditions")
    frame["move_n"] = matching.sum(axis=1)
    frame["trend_state"] = trend[origins]
    probabilities = frame[["down_probability", "flat_probability", "probability"]].to_numpy(float)
    for name, values in _distribution(moves, valid, matching, probabilities).items():
        frame[name] = values
    _screen(frame, probabilities, vol.to_numpy()[origins] >= 1.6)
    return frame
