"""A research challenger. It has no signal, account or order interface."""

import numpy as np
import pandas as pd
from scipy.special import expit

from forecast import EMBARGO, HORIZONS, WARMUP, _validated_close


MODELS = ("Astra", "Challenger", "Repeat", "Drift", "Majority")
WINDOW = 720


def _impulse(close, origins, horizon):
    """Symmetric autoregressive logit, fitted anew for each prediction.

    Learn whether a move persists or reverses, pooling mirror-image patterns.
    A price rise and a fall of the same size supply opposite evidence. No
    intercept in this component, to avoid learning a permanent buy/sell bias.
    """
    r = np.log(close).diff()
    scale = r.rolling(21, min_periods=10).std(ddof=0).shift().clip(lower=1e-9)
    z = (r / scale).clip(-3, 3)
    x = np.column_stack([z, z.shift(), z.shift(2), np.sign(r),
                         (r.rolling(5).sum() / (scale * np.sqrt(5))).clip(-3, 3)])
    y = np.sign(close.shift(-horizon) - close).to_numpy()
    out, majority = [], []
    for start in range(0, len(origins), 48):
        block = origins[start:start+48]
        stop = block - horizon - EMBARGO + 1
        index = stop[:, None] - np.arange(WINDOW, 0, -1)
        valid = index >= WARMUP
        idx = index.clip(min=WARMUP)
        signal = x[idx]
        labels = y[idx]
        mask = valid & (labels != 0)
        # Overlapping labels get less weight at longer horizons.
        penalty = 60. * horizon
        beta = np.zeros((len(block), x.shape[1], 1))
        xt = signal.transpose(0, 2, 1)
        for _ in range(5):
            p = expit(signal @ beta)
            residual = ((labels > 0)[..., None] - p) * mask[..., None]
            grad = xt @ residual - penalty * beta
            weight = p * (1 - p) * mask[..., None]
            fisher = xt @ (weight * signal) + penalty * np.eye(x.shape[1])
            beta += np.linalg.solve(fisher, grad)
        up = expit((x[block] * beta[:, :, 0]).sum(axis=1))
        flat = (((labels == 0) & valid).sum(1) + .5) / (valid.sum(1) + 1.5)
        out.append(np.column_stack([(1-flat)*(1-up), flat, (1-flat)*up]))
        # A separate benchmark simply picks the most common resolved outcome.
        recent = valid[:, -180:]
        counts = ((labels[:, -180:, None] == np.arange(-1, 2)) & recent[..., None]).sum(1)
        majority.append((counts+.5) / (recent.sum(1, keepdims=True)+1.5))
    return np.vstack(out), np.vstack(majority)


def comparison(bars, horizon, forecasts):
    """Return all classes and probabilities on matching dates, including today.

    Source columns contain forecasts only. Outcomes are attached afterwards
    for scoring. 'Repeat' uses the last sign for hit rate, and Astra's smoothed
    conditional frequencies for proper probability scores.
    """
    close = _validated_close(bars)
    if horizon not in HORIZONS or isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
        raise ValueError("Choose 1, 3 or 7 sessions.")
    origins = close.index.get_indexer(forecasts.index)
    if (not len(origins) or (origins < WARMUP + horizon + 1).any()
            or not (np.diff(origins) > 0).all()):
        raise ValueError("Check forecast dates and available price history.")
    probs = {}
    for model, cols in (("Astra", ["down_probability", "flat_probability", "probability"]),
                        ("Repeat", ["repeat_down", "repeat_flat", "repeat_probability"]),
                        ("Drift", ["drift_down", "drift_flat", "drift_probability"])):
        values = forecasts[cols].to_numpy(dtype=float)
        if (not np.isfinite(values).all() or (values < 0).any()
                or not np.allclose(values.sum(1), 1.)):
            raise ValueError("Expected three valid probabilities per model.")
        probs[model] = values
    impulse, probs["Majority"] = _impulse(close, origins, horizon)
    # Fixed across markets and horizons. No weight selection using test results.
    probs["Challenger"] = .70*impulse + .20*probs["Repeat"] + .10*probs["Astra"]
    result = {}
    for model in MODELS:
        result[model] = probs[model].argmax(1) - 1
        for label, col in zip(("lower", "flat", "higher"), probs[model].T, strict=True):
            result[f"{model}_{label}"] = col
    result["Repeat"] = np.sign(close.diff().iloc[origins]).astype(int)
    result["actual"] = np.sign(close.shift(-horizon)-close).iloc[origins]
    result["delayed"] = np.sign(close.shift(-horizon-1)-close.shift(-1)).iloc[origins]
    result["outcome"] = close.index.to_series().shift(-horizon).iloc[origins]
    return pd.DataFrame(result, index=forecasts.index)


def score(frame):
    """Every resolved forecast counts, including abstentions and flat outcomes."""
    data = frame.dropna(subset=["actual"])
    if data.empty:
        raise ValueError("No resolved forecasts to compare.")
    actual = data.actual.astype(int).to_numpy()
    rows = []
    for name in MODELS:
        probs = data[[name+"_lower", name+"_flat", name+"_higher"]].to_numpy()
        hit = data[name].to_numpy() == actual
        delay = data.delayed.notna().to_numpy()
        changed = (data[name] != data.Repeat).to_numpy()
        rows.append(dict(
            model=name, n=len(data), hits=int(hit.sum()), accuracy=hit.mean(),
            up_recall=hit[actual == 1].mean() if (actual == 1).any() else np.nan,
            down_recall=hit[actual == -1].mean() if (actual == -1).any() else np.nan,
            higher=int((data[name] == 1).sum()), lower=int((data[name] == -1).sum()),
            flat=int((data[name] == 0).sum()), disagreements=int(changed.sum()),
            wins=int(hit[changed].sum()), delayed_n=int(delay.sum()),
            delayed_accuracy=(data[name].to_numpy()[delay] == data.delayed.to_numpy()[delay]).mean()
            if delay.any() else np.nan,
            log_loss=-np.log(probs[np.arange(len(data)), actual+1].clip(1e-12)).mean(),
            brier=np.square(probs-np.eye(3)[actual+1]).sum(1).mean(),
        ))
    return pd.DataFrame(rows).set_index("model")


def delayed_replay(frame, bars, horizon):
    """Long or cash stress test. No leverage, short positions or account access.

    Buy at the next observed close after predicting Higher and sell h closes
    later. Start h equal sleeves on successive days to cover each possible
    phase without overlapping within a sleeve. Flat/lower holds cash.
    """
    from paper_engine import Rules
    close = _validated_close(bars)
    origins = close.index.get_indexer(frame.index)
    if (horizon not in HORIZONS or (origins < 0).any() or not (np.diff(origins) == 1).all()
            or len(origins) <= horizon):
        raise ValueError("Replay needs consecutive forecast dates and a supported horizon.")
    positions = origins[origins + horizon + 1 < len(close)]
    if len(positions) < horizon:
        raise ValueError("Too few fully resolved delayed positions.")
    prices = close.to_numpy()
    rules = Rules()
    fill_ratio = (1-rules.slippage)*(1-rules.fee) / ((1+rules.slippage)*(1+rules.fee))
    gross = prices[positions + horizon + 1] / prices[positions + 1]
    rows = []
    for name in MODELS:
        buy = frame[name].to_numpy()[:len(positions)] == 1
        ret = np.where(buy, gross*fill_ratio, 1.)
        legs = [ret[k::horizon].prod()-1 for k in range(horizon)]
        rows.append(dict(model=name, entries=int(buy.sum()), net_return=np.mean(legs),
                         worst_phase=min(legs), best_phase=max(legs)))
    return pd.DataFrame(rows).set_index("model")
